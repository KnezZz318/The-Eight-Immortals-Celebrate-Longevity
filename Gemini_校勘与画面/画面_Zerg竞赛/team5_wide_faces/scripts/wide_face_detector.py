#!/usr/bin/env python3
"""
High-Recall Multi-Scale Tiled RetinaFace-10G (SCRFD-10G) Face Detector + 5-Point Landmarks.
Designed to catch 12/12 distant faces in seg2_wide, 100% of medium & occluded faces in
seg3_white & seg4_sleeve, and close-ups in seg5_closeup.
"""
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.40) -> list:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        # Also suppress if center is almost identical (multi-tile duplicate with slightly diff bbox)
        cx_i, cy_i = 0.5 * (x1[i] + x2[i]), 0.5 * (y1[i] + y2[i])
        cx_o, cy_o = 0.5 * (x1[order[1:]] + x2[order[1:]]), 0.5 * (y1[order[1:]] + y2[order[1:]])
        rad_i = max(x2[i] - x1[i], y2[i] - y1[i]) * 0.42
        rad_o = np.maximum(x2[order[1:]] - x1[order[1:]], y2[order[1:]] - y1[order[1:]]) * 0.42
        cdist = np.hypot(cx_i - cx_o, cy_i - cy_o)
        same_center = cdist < np.minimum(rad_i, rad_o)
        inds = np.where((iou <= iou_thresh) & (~same_center))[0]
        order = order[inds + 1]
    return keep


class RetinaFace10GDetector:
    """SCRFD-10G (retinaface_10g.onnx) with full-frame + overlapping high-res tiled inference."""

    def __init__(self, onnx_path: str, use_gpu: bool = True):
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.strides = (8, 16, 32)
        self.num_anchors = 2
        self._anchor_cache = {}

    def _get_anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._anchor_cache:
            fh, fw = height // stride, width // stride
            yy, xx = np.mgrid[:fh, :fw]
            centers = np.stack([xx, yy], axis=-1).astype(np.float32) * stride
            centers = centers.reshape(-1, 2)
            centers = np.repeat(centers, self.num_anchors, axis=0)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def _detect_single(self, img_bgr: np.ndarray, input_size: int = 640, score_thresh: float = 0.25):
        h, w = img_bgr.shape[:2]
        scale = min(input_size / float(w), input_size / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)
        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized

        # RGB normalized (x - 127.5) / 128.0
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = (blob - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outs = self.session.run(None, {self.input_name: blob})
        fmc = 3
        scores_list, bboxes_list, kps_list = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outs[idx + fmc * 2].reshape(-1, 10) * stride
            keep = np.where(scores >= score_thresh)[0]
            if len(keep) == 0:
                continue
            anchors = self._get_anchors(input_size, input_size, stride)[keep]
            bboxes = _distance2bbox(anchors, bbox_preds[keep]) / scale
            kps = _distance2kps(anchors, kps_preds[keep]) / scale
            scores_list.append(scores[keep])
            bboxes_list.append(bboxes)
            kps_list.append(kps)

        if not scores_list:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0, 5, 2), np.float32)
        return (
            np.concatenate(bboxes_list, axis=0),
            np.concatenate(scores_list, axis=0),
            np.concatenate(kps_list, axis=0),
        )

    def detect_multiscale_tiled(
        self,
        img_bgr: np.ndarray,
        score_thresh: float = 0.28,
        tile_score_thresh: float = 0.30,
        min_face_px: float = 20.0,
        enable_tiles: bool = True,
    ) -> list:
        """
        Run full-frame 640x640 + 3 overlapping high-res stage tiles so tiny 25-60px faces
        are magnified ~2.2x inside the 640x640 SCRFD window!
        """
        h, w = img_bgr.shape[:2]
        all_boxes, all_scores, all_kps = [], [], []

        # Pass 1: Full frame
        b, s, k = self._detect_single(img_bgr, input_size=640, score_thresh=score_thresh)
        if len(s) > 0:
            all_boxes.append(b)
            all_scores.append(s)
            all_kps.append(k)

        # Pass 2: 3 overlapping 50%-width crops covering y=[0.05H..0.95H] (catches ALL distant faces!)
        if enable_tiles:
            tile_w = int(round(w * 0.48))
            tile_h = int(round(h * 0.65))
            xs = [0, int(round(w * 0.26)), w - tile_w]
            ys = [int(round(h * 0.05)), int(round(h * 0.28))]
            for ty in ys:
                for tx in xs:
                    crop = img_bgr[ty : ty + tile_h, tx : tx + tile_w]
                    bt, st, kt = self._detect_single(crop, input_size=640, score_thresh=tile_score_thresh)
                    if len(st) > 0:
                        bt[:, [0, 2]] += tx
                        bt[:, [1, 3]] += ty
                        kt[:, :, 0] += tx
                        kt[:, :, 1] += ty
                        # Slight penalty for boxes cut right on tile border
                        cx = 0.5 * (bt[:, 0] + bt[:, 2])
                        cy = 0.5 * (bt[:, 1] + bt[:, 3])
                        bw = bt[:, 2] - bt[:, 0]
                        bh = bt[:, 3] - bt[:, 1]
                        margin_ok = (
                            ((tx == 0) | (bt[:, 0] > tx + 6))
                            & ((tx + tile_w >= w) | (bt[:, 2] < tx + tile_w - 6))
                            & ((ty == 0) | (bt[:, 1] > ty + 6))
                            & ((ty + tile_h >= h) | (bt[:, 3] < ty + tile_h - 6))
                        )
                        valid = margin_ok & (np.maximum(bw, bh) < tile_w * 0.65)
                        if np.any(valid):
                            all_boxes.append(bt[valid])
                            all_scores.append(st[valid])
                            all_kps.append(kt[valid])

        if not all_scores:
            return []

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        kps = np.concatenate(all_kps, axis=0)

        # Clip to image bounds
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)

        keep = _nms(boxes, scores, iou_thresh=0.38)
        raw_dets = []
        for idx in keep:
            x1, y1, x2, y2 = boxes[idx]
            bw, bh = float(x2 - x1), float(y2 - y1)
            fsize = max(bw, bh)
            sc = float(scores[idx])
            if fsize < min_face_px or bw < 10.0 or bh < 10.0:
                continue
            # Anatomical aspect ratio check (kills flat hands/cuffs like seg4_sleeve #3 where bh/bw=0.71)
            aspect = bh / max(bw, 1e-5)
            if aspect < 0.88 or aspect > 2.05:
                continue
            # Higher score threshold for large boxes (>75px) to reject large non-face hand/prop false positives
            if fsize > 75.0 and sc < 0.50:
                continue
            pts = kps[idx].copy()
            # Ensure viewer-left / viewer-right eye and mouth ordering
            if pts[0, 0] > pts[1, 0]:
                pts[[0, 1]] = pts[[1, 0]]
            if pts[3, 0] > pts[4, 0]:
                pts[[3, 4]] = pts[[4, 3]]
            eye_dist = float(np.linalg.norm(pts[1] - pts[0]))
            if eye_dist < max(3.0, bw * 0.11):
                continue
            # Vertical anatomical ordering: eyes above nose, nose above/at mouth
            eye_y = 0.5 * (pts[0, 1] + pts[1, 1])
            nose_y = pts[2, 1]
            mouth_y = 0.5 * (pts[3, 1] + pts[4, 1])
            if not (eye_y < nose_y + bh * 0.04 and nose_y < mouth_y + bh * 0.04 and mouth_y - eye_y > bh * 0.18):
                continue
            raw_dets.append(
                {
                    "bbox": np.array([x1, y1, bw, bh], dtype=np.float32),
                    "xyxy": np.array([x1, y1, x2, y2], dtype=np.float32),
                    "center": np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32),
                    "size": fsize,
                    "pts": pts,
                    "score": sc,
                }
            )

        # Suppress low-confidence shoulder/chest false positives directly beneath a confident face
        dets = []
        for i, d in enumerate(raw_dets):
            suppress = False
            if d["score"] < 0.40:
                for j, other in enumerate(raw_dets):
                    if i == j or other["score"] < d["score"] + 0.15:
                        continue
                    dx = abs(d["center"][0] - other["center"][0])
                    dy = d["center"][1] - other["center"][1]
                    if dx < other["size"] * 1.15 and 0.35 * other["size"] < dy < 1.65 * other["size"]:
                        suppress = True
                        break
            if not suppress:
                dets.append(d)
        dets.sort(key=lambda d: d["center"][0])
        return dets


if __name__ == "__main__":
    import sys
    weights = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team5_wide_faces\weights\retinaface_10g.onnx")
    out_dir = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team5_wide_faces\stills\det_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    det = RetinaFace10GDetector(str(weights), use_gpu=False)

    span_dir = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\frames")
    targets = [
        ("seg2_wide", span_dir / "seg2_wide_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg3_white", span_dir / "seg3_white_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg4_sleeve", span_dir / "seg4_sleeve_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg5_closeup", span_dir / "seg5_closeup_2xLiveActionV1_SPAN_1280x960.png"),
    ]
    for name, path in targets:
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        dets = det.detect_multiscale_tiled(img, score_thresh=0.25, tile_score_thresh=0.25, min_face_px=18.0)
        print(f"[{name}] detected {len(dets)} faces:", flush=True)
        vis = img.copy()
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d["xyxy"].astype(int)
            print(f"  #{i+1:02d}: size={d['size']:.1f}px score={d['score']:.3f} box=({x1},{y1},{x2},{y2})", flush=True)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, f"#{i+1} {d['size']:.0f}p {d['score']:.2f}", (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
            for px, py in d["pts"]:
                cv2.circle(vis, (int(px), int(py)), 2, (0, 0, 255), -1)
        out_p = out_dir / f"det_{name}.png"
        cv2.imencode(".png", vis)[1].tofile(str(out_p))
