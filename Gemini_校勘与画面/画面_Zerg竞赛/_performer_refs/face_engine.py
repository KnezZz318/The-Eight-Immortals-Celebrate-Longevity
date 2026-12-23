"""
face_engine.py — Unicode-safe ONNX RetinaFace (det_10g) + ArcFace (w600k_r50) + 68pt Landmark (1k3d68) engine.
Uses E:\~Video\八仙庆寿\_models_refbank\buffalo_l ONNX models with onnxruntime (CPU or CUDA).
"""
import os
import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = os.environ.get("FACE_MODEL_DIR", r"E:\~Video\八仙庆寿\_models_refbank\buffalo_l")

# Standard ArcFace 112x112 5-point destination template
ARCFACE_DST_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

# Standard FFHQ / DMDNet / GFPGAN / CodeFormer 512x512 5-point destination template
FFHQ_DST_512 = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)


def imread_u(path: str) -> np.ndarray:
    """Unicode-safe BGR image reader on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def imwrite_u(path: str, img: np.ndarray) -> None:
    """Unicode-safe image writer on Windows."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(path)


def estimate_affine(kps: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Estimate 2x3 similarity transform from 5 source keypoints to 5 destination keypoints."""
    M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst.astype(np.float32))
    return M


def align_face(img_bgr: np.ndarray, kps: np.ndarray, out_size: int = 512):
    dst = FFHQ_DST_512 if out_size == 512 else (ARCFACE_DST_112 * (out_size / 112.0))
    M = estimate_affine(kps, dst)
    warped = cv2.warpAffine(
        img_bgr, M, (out_size, out_size),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
    )
    return warped, M


def _distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _nms(dets, thresh=0.4):
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class FaceEngine:
    def __init__(self, model_dir: str | None = None, use_cuda: bool = False):
        if model_dir is None:
            model_dir = os.environ.get("FACE_MODEL_DIR", MODEL_DIR)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        det_p = os.path.join(model_dir, "det_10g.onnx")
        if not os.path.exists(det_p):
            raise FileNotFoundError(f"Missing det_10g.onnx at {det_p} (set FACE_MODEL_DIR to buffalo_l folder)")
        self.det_sess = ort.InferenceSession(det_p, sess_options=opts, providers=providers)
        self.det_input = self.det_sess.get_inputs()[0].name
        rec_p = os.path.join(model_dir, "w600k_r50.onnx")
        lmk_p = os.path.join(model_dir, "1k3d68.onnx")
        self.rec_sess = ort.InferenceSession(rec_p, sess_options=opts, providers=providers) if os.path.exists(rec_p) else None
        self.lmk68_sess = ort.InferenceSession(lmk_p, sess_options=opts, providers=providers) if os.path.exists(lmk_p) else None
        self.rec_input = self.rec_sess.get_inputs()[0].name if self.rec_sess is not None else None
        self.lmk_input = self.lmk68_sess.get_inputs()[0].name if self.lmk68_sess is not None else None
        self._anchor_cache = {}

    def _detect_single(self, img_bgr: np.ndarray, input_size=(640, 640), score_thresh=0.30, nms_thresh=0.40):
        ih, iw = img_bgr.shape[:2]
        in_w, in_h = input_size
        im_ratio = ih / float(iw)
        model_ratio = in_h / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / ih
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det_sess.run(None, {self.det_input: blob})

        # SCRFD det_10g has 3 strides: 8, 16, 32 (fmc=3, num_anchors=2)
        strides = [8, 16, 32]
        fmc = 3
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outs[idx + fmc * 2].reshape(-1, 10) * stride
            height = in_h // stride
            width = in_w // stride
            key = (height, width, stride)
            if key in self._anchor_cache:
                anchor_centers = self._anchor_cache[key]
            else:
                ac = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                ac = (ac * stride).reshape((-1, 2))
                ac = np.stack([ac, ac], axis=1).reshape((-1, 2))
                self._anchor_cache[key] = ac
                anchor_centers = ac

            pos_inds = np.where(scores >= score_thresh)[0]
            if pos_inds.size == 0:
                continue
            bboxes = _distance2bbox(anchor_centers, bbox_preds)[pos_inds]
            kpss = _distance2kps(anchor_centers, kps_preds)[pos_inds]
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)
            kpss_list.append(kpss)

        if not scores_list:
            return []
        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list, axis=0) / det_scale
        kpss = np.concatenate(kpss_list, axis=0) / det_scale

        dets = np.hstack([bboxes, scores[:, None]])
        keep = _nms(dets, nms_thresh)
        results = []
        for k in keep:
            results.append({
                "bbox": bboxes[k].astype(np.float32),
                "score": float(scores[k]),
                "kps": kpss[k].astype(np.float32),
            })
        return results

    def detect(self, img_bgr: np.ndarray, score_thresh=0.25, multiscale=True):
        """Detect faces; multiscale=True also checks 1280x1280 to catch tiny 25-50px wide-shot faces."""
        faces = self._detect_single(img_bgr, (640, 640), score_thresh=score_thresh)
        if multiscale:
            faces_hi = self._detect_single(img_bgr, (1280, 1280), score_thresh=score_thresh)
            if faces_hi:
                all_f = faces + faces_hi
                dets = np.array([np.append(f["bbox"], f["score"]) for f in all_f], dtype=np.float32)
                keep = _nms(dets, 0.35)
                faces = [all_f[k] for k in keep]
        faces.sort(key=lambda f: f["bbox"][0])  # left-to-right
        return faces

    def get_embedding_from_aligned_112(self, face_112_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(face_112_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.rec_sess.run(None, {self.rec_input: blob})[0][0]
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb.astype(np.float32)

    def get_embedding(self, img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        f112, _ = align_face(img_bgr, kps, out_size=112)
        return self.get_embedding_from_aligned_112(f112)

    def get_landmarks_68_on_512(self, face_512_bgr: np.ndarray) -> np.ndarray:
        """Predict 68 2D iBUG landmarks on a 512x512 aligned face using InsightFace 1k3d68.onnx."""
        # Standard InsightFace landmark transform: center=(256,256), scale such that face fits 192x192
        # For FFHQ 512x512 aligned face, bbox ~ [70, 95, 442, 467] (size 372, center 256, 281)
        # Scale = 192 / (372 * 1.5) -> matches InsightFace face_align / landmark.py convention
        cx, cy = 256.0, 275.0
        scale = 192.0 / 512.0 * 1.05
        M = np.array([
            [scale, 0.0, 96.0 - cx * scale],
            [0.0, scale, 96.0 - cy * scale],
        ], dtype=np.float32)
        crop = cv2.warpAffine(face_512_bgr, M, (192, 192), borderValue=(0, 0, 0))
        blob = cv2.dnn.blobFromImage(crop, 1.0, (192, 192), (0.0, 0.0, 0.0), swapRB=True)
        pred = self.lmk68_sess.run(None, {self.lmk_input: blob})[0][0]
        # 1k3d68 outputs 3309 floats = 1103 x 3; last 68 rows are standard 68-pt iBUG landmarks in [-1, 1]
        pts = pred.reshape((-1, 3))[-68:, :2].copy()
        pts = (pts + 1.0) * 96.0  # to 192x192 coords
        IM = cv2.invertAffineTransform(M)
        ones = np.ones((68, 1), dtype=np.float32)
        pts_512 = np.hstack([pts, ones]) @ IM.T
        return pts_512.astype(np.float32)


def make_superellipse_mask(h=512, w=512, rx=185, ry=210, cx=256, cy=268, power=2.6, feather=42):
    """Smooth anatomical oval mask for seamless face paste-back (zero square seams, zero circular rings)."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dist = ((np.abs(xx - cx) / rx) ** power + (np.abs(yy - cy) / ry) ** power) ** (1.0 / power)
    mask = np.clip((1.0 - dist) * (rx / max(feather, 1.0)) + 0.5, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather * 0.35)
    return np.clip(mask, 0.0, 1.0)


def match_lowfreq_color(restored_bgr: np.ndarray, orig_bgr: np.ndarray, mask: np.ndarray, sigma: float = 28.0) -> np.ndarray:
    """Match low-frequency tone/exposure in LAB so restored face never shifts skin brightness or hue."""
    r_lab = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    o_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    w = mask > 0.35
    if w.sum() < 100:
        return restored_bgr
    for c in range(3):
        r_mean, r_std = r_lab[:, :, c][w].mean(), r_lab[:, :, c][w].std() + 1e-5
        o_mean, o_std = o_lab[:, :, c][w].mean(), o_lab[:, :, c][w].std() + 1e-5
        # Preserve restored micro-contrast (75% restored std, 25% orig std) while locking mean tone 85%
        target_std = 0.75 * r_std + 0.25 * o_std
        target_mean = 0.85 * o_mean + 0.15 * r_mean
        r_lab[:, :, c] = (r_lab[:, :, c] - r_mean) * (target_std / r_std) + target_mean
    r_lab = np.clip(r_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(r_lab, cv2.COLOR_LAB2BGR)


def paste_back_face(canvas_bgr: np.ndarray, restored_512: np.ndarray, orig_512: np.ndarray, M: np.ndarray,
                    blend_alpha: float = 0.90) -> np.ndarray:
    """Seamlessly warp and color-matched blend a 512x512 restored face back into full frame."""
    h, w = canvas_bgr.shape[:2]
    mask_512 = make_superellipse_mask() * blend_alpha
    matched_512 = match_lowfreq_color(restored_512, orig_512, mask_512)
    IM = cv2.invertAffineTransform(M)
    warped_face = cv2.warpAffine(matched_512, IM, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_TRANSPARENT)
    warped_mask = cv2.warpAffine(mask_512, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    m3 = warped_mask[:, :, None]
    out = canvas_bgr.astype(np.float32) * (1.0 - m3) + warped_face.astype(np.float32) * m3
    return np.clip(out, 0, 255).astype(np.uint8)
