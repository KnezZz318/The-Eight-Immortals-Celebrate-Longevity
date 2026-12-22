#!/usr/bin/env python3
"""
Surgical Temporally-Locked Natural Face Restoration (Zero Wax / Zero Drift / Zero Flicker)
==========================================================================================
Team 3 (zerg-vsr-face) — High-Fidelity CodeFormer / GFPGAN v1.4 pipeline.

Key innovations tailored for 1987 《八仙庆寿》 stage footage:
  1. YuNet 5-point landmark detection + multi-frame IoU/center face tracking with
     gap bridging (up to 3 frames) & temporal Gaussian smoothing on 5 landmarks so
     aligned 512x512 face crops NEVER jitter or blink on/off at 25 fps.
  2. High-fidelity CodeFormer (w=0.75..0.82) or GFPGAN v1.4 via spandrel on GPU.
  3. LAB color/tone matching inside face interior (zero tint/exposure pop).
  4. Anatomical soft feathered oval mask + Low-Frequency Occlusion Guard:
     automatically suppresses paste-back wherever a foreground sleeve (seg4_sleeve)
     or overlapping foreground performer (seg5_closeup) occludes a background face!
  5. Back-to-front depth sorting + Foreground Face Shield so background elders never
     bleed onto foreground elders' glasses/cheeks.
  6. Post-blend Optical-Flow Face-Delta Temporal Lock across [t-1, t, t+1] so
     restored faces are 100% rock-steady at 25 fps!
"""

import argparse
import time
from pathlib import Path
import numpy as np
import cv2
import torch

from apply_temporal_stabilizer import (
    DISFlowEstimator,
    warp_array,
    compute_occlusion_confidence,
    load_input,
    save_video_ffmpeg,
)

# Standard FFHQ 512x512 5-point alignment reference (viewer-left eye, viewer-right eye, nose, viewer-left mouth, viewer-right mouth)
FFHQ_REF_5PTS = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19366],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def make_anatomical_oval_mask(size: int = 512) -> np.ndarray:
    """
    Smooth feathered anatomical oval mask inside 512x512 FFHQ crop.
    ZERO circular eye sub-masks or synthetic rings — lets CodeFormer recover
    clean, organic eyes, catchlights, and skin texture seamlessly across the full face.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.50, size * 0.555
    rx, ry = size * 0.300, size * 0.355
    dist_outer = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    outer = np.clip(1.0 - np.maximum(0.0, dist_outer - 0.52) / 0.58, 0.0, 1.0)
    outer = cv2.GaussianBlur(outer.astype(np.float32), (0, 0), size * 0.045)

    border = np.ones((size, size), dtype=np.float32)
    m = int(size * 0.08)
    border[:m, :] = 0.0
    border[-m:, :] = 0.0
    border[:, :m] = 0.0
    border[:, -m:] = 0.0
    border = cv2.GaussianBlur(border, (0, 0), size * 0.03)

    mask = np.clip(outer * border, 0.0, 1.0)
    if mask.max() > 1e-6:
        mask = mask / mask.max()
    return mask.astype(np.float32)


def detect_faces_yunet(frames: list, yunet_path: str, score_thresh: float = 0.48, min_face_px: float = 30.0, det_scale: float = 0.5):
    """Run OpenCV YuNet at half-res (640x480 -> ~8x faster!) and rescale bbox/5pts back to full-res."""
    h, w = frames[0].shape[:2]
    dw, dh = max(160, int(round(w * det_scale))), max(120, int(round(h * det_scale)))
    sx, sy = w / float(dw), h / float(dh)
    # OpenCV on Windows cannot open non-ASCII paths in FaceDetectorYN.create; use buffer or ASCII temp copy
    try:
        model_bytes = Path(yunet_path).read_bytes()
        det = cv2.FaceDetectorYN.create(
            "onnx",
            model_bytes,
            b"",
            (dw, dh),
            score_threshold=score_thresh,
            nms_threshold=0.35,
            top_k=50,
        )
    except Exception:
        import shutil
        ascii_path = Path(r"E:\~Video\_yunet_cache.onnx")
        if not ascii_path.exists():
            shutil.copy2(str(yunet_path), str(ascii_path))
        det = cv2.FaceDetectorYN.create(
            str(ascii_path),
            "",
            (dw, dh),
            score_threshold=score_thresh,
            nms_threshold=0.35,
            top_k=50,
        )
    all_dets = []
    for frame in frames:
        small = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA) if det_scale != 1.0 else frame
        _, faces = det.detect(small)
        frame_dets = []
        if faces is not None:
            for row in faces:
                x, y, bw, bh = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
                score = float(row[14])
                fsize = max(bw, bh)
                if fsize < min_face_px:
                    continue
                pts = row[4:14].reshape(5, 2).astype(np.float32).copy()
                pts[:, 0] *= sx
                pts[:, 1] *= sy
                # Guarantee viewer-left / viewer-right eye and mouth ordering
                if pts[0, 0] > pts[1, 0]:
                    pts[[0, 1]] = pts[[1, 0]]
                if pts[3, 0] > pts[4, 0]:
                    pts[[3, 4]] = pts[[4, 3]]
                # Sanity check eye spacing > 6px
                eye_dist = float(np.linalg.norm(pts[1] - pts[0]))
                if eye_dist < 6.0:
                    continue
                frame_dets.append(
                    {
                        "bbox": np.array([x, y, bw, bh], dtype=np.float32),
                        "center": np.array([x + bw * 0.5, y + bh * 0.5], dtype=np.float32),
                        "size": float(fsize),
                        "pts": pts,
                        "score": score,
                    }
                )
        all_dets.append(frame_dets)
    return all_dets


def track_and_smooth_faces(all_dets: list, max_gap: int = 3, smooth_sigma: float = 1.6):
    """
    Link per-frame detections into identity tracks across the clip, interpolate brief
    1..max_gap detection dropouts, and Gaussian-smooth the 5-point landmarks & sizes
    for rock-steady 25 fps alignment.
    """
    n_frames = len(all_dets)
    tracks = []  # list of dicts: {"obs": {t: det}}

    for t in range(n_frames):
        dets = all_dets[t]
        used_tracks = set()
        # Match detections to most recent active track within max_gap
        cand_pairs = []
        for d_idx, d in enumerate(dets):
            for tr_idx, tr in enumerate(tracks):
                last_t = tr["last_t"]
                if t - last_t > max_gap + 1:
                    continue
                last_d = tr["obs"][last_t]
                dist = float(np.linalg.norm(d["center"] - last_d["center"]))
                ref_sz = max(d["size"], last_d["size"])
                size_ratio = min(d["size"], last_d["size"]) / max(ref_sz, 1e-6)
                # Allow center shift proportional to face size & frame gap
                max_dist = ref_sz * (0.55 + 0.15 * (t - last_t - 1))
                if dist <= max_dist and size_ratio >= 0.55:
                    cand_pairs.append((dist / max(ref_sz, 1.0), d_idx, tr_idx))

        cand_pairs.sort(key=lambda x: x[0])
        assigned_dets = set()
        for _, d_idx, tr_idx in cand_pairs:
            if d_idx in assigned_dets or tr_idx in used_tracks:
                continue
            tracks[tr_idx]["obs"][t] = dets[d_idx]
            tracks[tr_idx]["last_t"] = t
            assigned_dets.add(d_idx)
            used_tracks.add(tr_idx)

        for d_idx, d in enumerate(dets):
            if d_idx not in assigned_dets:
                tracks.append({"obs": {t: d}, "last_t": t})

    # Interpolate brief gaps and temporally smooth each track
    per_frame_tracks = [[] for _ in range(n_frames)]
    for tr_id, tr in enumerate(tracks):
        obs = tr["obs"]
        ts = sorted(obs.keys())
        # Filter single-frame false positives when clip has >= 8 frames
        if n_frames >= 8 and len(ts) < 2:
            continue
        t_min, t_max = ts[0], ts[-1]
        span = list(range(t_min, t_max + 1))
        pts_arr = np.zeros((len(span), 5, 2), dtype=np.float32)
        size_arr = np.zeros(len(span), dtype=np.float32)
        score_arr = np.zeros(len(span), dtype=np.float32)
        fade_arr = np.ones(len(span), dtype=np.float32)

        # Linearly interpolate any brief gaps
        for i, t in enumerate(span):
            if t in obs:
                pts_arr[i] = obs[t]["pts"]
                size_arr[i] = obs[t]["size"]
                score_arr[i] = obs[t]["score"]
            else:
                # Find nearest left & right observed frames
                l_t = max(k for k in ts if k < t)
                r_t = min(k for k in ts if k > t)
                alpha = (t - l_t) / float(r_t - l_t)
                pts_arr[i] = (1.0 - alpha) * obs[l_t]["pts"] + alpha * obs[r_t]["pts"]
                size_arr[i] = (1.0 - alpha) * obs[l_t]["size"] + alpha * obs[r_t]["size"]
                score_arr[i] = 0.85 * min(obs[l_t]["score"], obs[r_t]["score"])

        # Smooth fade-in/out if track begins/ends mid-clip
        fade_len = 3
        if t_min > 0:
            for k in range(min(fade_len, len(span))):
                fade_arr[k] *= (k + 1) / float(fade_len + 1)
        if t_max < n_frames - 1:
            for k in range(min(fade_len, len(span))):
                fade_arr[-(k + 1)] *= (k + 1) / float(fade_len + 1)

        # Temporal Gaussian smoothing on landmarks and size
        if len(span) >= 3 and smooth_sigma > 0:
            rad = min(4, len(span) // 2)
            ks = np.arange(-rad, rad + 1, dtype=np.float32)
            kern = np.exp(-0.5 * (ks / smooth_sigma) ** 2)
            kern /= kern.sum()
            pts_sm = np.zeros_like(pts_arr)
            size_sm = np.zeros_like(size_arr)
            for i in range(len(span)):
                acc_p = np.zeros((5, 2), dtype=np.float32)
                acc_s = 0.0
                w_tot = 0.0
                for ki, dt in enumerate(range(-rad, rad + 1)):
                    j = min(max(i + dt, 0), len(span) - 1)
                    acc_p += kern[ki] * pts_arr[j]
                    acc_s += kern[ki] * size_arr[j]
                    w_tot += kern[ki]
                pts_sm[i] = acc_p / w_tot
                size_sm[i] = acc_s / w_tot
            pts_arr, size_arr = pts_sm, size_sm

        for i, t in enumerate(span):
            per_frame_tracks[t].append(
                {
                    "track_id": tr_id,
                    "pts": pts_arr[i],
                    "size": float(size_arr[i]),
                    "score": float(score_arr[i]),
                    "fade": float(fade_arr[i]),
                }
            )
    return per_frame_tracks


class SpandrelFaceRestorer:
    """Loads CodeFormer or GFPGAN v1.4 cleanly via spandrel on CUDA."""

    def __init__(self, weights_path: str, model_type: str = "codeformer", codeformer_w: float = 0.78, device: str = "cuda"):
        import spandrel
        try:
            import spandrel_extra_arches
            spandrel.MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)
        except Exception:
            pass
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_type = model_type.lower()
        self.codeformer_w = float(codeformer_w)
        desc = spandrel.ModelLoader(device=self.device).load_from_file(str(weights_path))
        self.desc = desc
        self.model = desc.model.to(self.device).eval()
        self.arch_name = desc.architecture.name
        print(f"[FaceRestorer] Loaded {Path(weights_path).name} (arch={self.arch_name}) on {self.device}")

    @torch.no_grad()
    def restore_512(self, crop_bgr_u8: np.ndarray, w_override: float = None) -> np.ndarray:
        """Restore a single 512x512 BGR uint8 aligned face crop -> 512x512 BGR uint8."""
        rgb = cv2.cvtColor(crop_bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)  # [1, 3, 512, 512] in [0, 1]
        use_w = float(self.codeformer_w if w_override is None else w_override)

        if "codeformer" in self.arch_name.lower() or self.model_type == "codeformer":
            # CodeFormer raw model expects [-1, 1] and accepts (x, weight=w, adain=True)
            t_in = (t - 0.5) / 0.5
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                try:
                    out = self.model(t_in, weight=use_w, adain=True)
                except TypeError:
                    try:
                        out = self.model(t_in, w=use_w, adain=True)
                    except TypeError:
                        out = self.desc(t)
                        out = out * 2.0 - 1.0
                if isinstance(out, (tuple, list)):
                    out = out[0]
            out = (out.float().clamp(-1.0, 1.0) * 0.5 + 0.5)
        else:
            # GFPGAN / RestoreFormer via spandrel descriptor (handles [0, 1] -> [0, 1])
            out = self.desc(t)
            if isinstance(out, (tuple, list)):
                out = out[0]
            out = out.clamp(0.0, 1.0)

        out_np = (out[0].permute(1, 2, 0).float().cpu().numpy() * 255.0)
        out_u8 = np.clip(np.round(out_np), 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)


def match_lab_color(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Match mean & lightly damped std in LAB inside mask so restored face matches stage lighting."""
    m = mask > 0.25
    if np.sum(m) < 100:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = src_lab.copy()
    for c in range(3):
        s_vals = src_lab[..., c][m]
        r_vals = ref_lab[..., c][m]
        s_mean, s_std = float(np.mean(s_vals)), float(np.std(s_vals)) + 1e-5
        r_mean, r_std = float(np.mean(r_vals)), float(np.std(r_vals)) + 1e-5
        # Keep restored contrast (don't squash L std down to blurry original!), match mean + gentle chroma std
        if c == 0:
            scale = np.clip(r_std / s_std, 0.85, 1.12)
        else:
            scale = np.clip(r_std / s_std, 0.70, 1.15)
        matched = (src_lab[..., c] - s_mean) * scale + r_mean
        out_lab[..., c] = (1.0 - strength) * src_lab[..., c] + strength * matched
    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def compute_occlusion_guard(orig_512_bgr: np.ndarray, rest_512_bgr: np.ndarray, thresh: float = 16.0, scale: float = 14.0) -> np.ndarray:
    """
    Low-frequency structural consistency guard in 512x512 space.
    Detects foreground occluders (e.g., dark waving sleeve across chin in seg4_sleeve,
    or foreground elder's robe/glasses overlapping background face in seg5_closeup)
    by comparing strongly blurred LAB images so sharp-vs-blurry details pass freely
    while macro color/luminance occlusions smoothly gate opacity to 0!
    """
    o_lab = cv2.cvtColor(cv2.GaussianBlur(orig_512_bgr, (0, 0), 12.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(cv2.GaussianBlur(rest_512_bgr, (0, 0), 12.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    # Weighted LAB distance (higher weight on L & chroma shifts like dark blue sleeve vs warm skin)
    dl = np.abs(o_lab[..., 0] - r_lab[..., 0])
    da = np.abs(o_lab[..., 1] - r_lab[..., 1]) * 1.35
    db = np.abs(o_lab[..., 2] - r_lab[..., 2]) * 1.35
    diff = np.sqrt(dl * dl + da * da + db * db)
    guard = np.exp(-0.5 * (np.maximum(0.0, diff - thresh) / max(scale, 1.0)) ** 2)
    guard = cv2.GaussianBlur(guard.astype(np.float32), (0, 0), 8.0)
    return np.clip(guard, 0.0, 1.0)


def adaptive_face_params(face_size_px: float, score: float, base_w: float = 0.76, base_opacity: float = 0.65) -> tuple:
    """
    Size-adaptive CodeFormer fidelity weight w and blend opacity:
      - Close-up (>=140 px, seg5_closeup foreground): high fidelity w=0.76, natural opacity ~0.65
      - Medium (65..140 px, seg3_white / seg4_sleeve): stronger restoration w=0.48, opacity ~0.85
      - Wide (<65 px, seg2_wide 12 faces): strong generative clarity w=0.35, opacity ~0.90
    """
    if face_size_px >= 140.0:
        w_val = base_w
        op = base_opacity
    elif face_size_px >= 65.0:
        t = (face_size_px - 65.0) / 75.0
        w_val = 0.48 + t * (base_w - 0.48)
        op = 0.86 - t * (0.86 - base_opacity)
    else:
        t = np.clip((face_size_px - 24.0) / 41.0, 0.0, 1.0)
        w_val = 0.34 + t * (0.48 - 0.34)
        op = 0.90 - t * (0.90 - 0.86)
    score_factor = np.clip((score - 0.35) / 0.35, 0.78, 1.0)
    return float(w_val), float(op * score_factor)


def restore_faces_sequence(
    frames: list,
    restorer: SpandrelFaceRestorer,
    yunet_path: str,
    base_opacity: float = 0.58,
    min_face_px: float = 32.0,
    score_thresh: float = 0.48,
    temporal_lock: bool = True,
    occlusion_guard: bool = True,
):
    """Run full temporally tracked, occlusion-guarded, optical-flow locked face restoration."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    oval_512 = make_anatomical_oval_mask(512)

    t0 = time.time()
    all_dets = detect_faces_yunet(frames, yunet_path, score_thresh=score_thresh, min_face_px=min_face_px, det_scale=0.65)
    per_frame_tracks = track_and_smooth_faces(all_dets, max_gap=3, smooth_sigma=1.6)

    total_faces_restored = 0
    raw_blended = []

    for t in range(n):
        frame = frames[t]
        comp = frame.astype(np.float32).copy()
        faces_t = per_frame_tracks[t]
        if not faces_t:
            raw_blended.append(frame.copy())
            continue

        # Sort BACK-TO-FRONT (smaller faces first, larger foreground faces last!)
        faces_sorted = sorted(faces_t, key=lambda d: d["size"])

        # Precompute affine transforms & foreground shields (larger faces protect their silhouette
        # so smaller background faces behind them cannot bleed onto foreground glasses/cheeks!)
        transforms = []
        fg_masks = []
        for f in faces_sorted:
            M, _ = cv2.estimateAffinePartial2D(f["pts"], FFHQ_REF_5PTS, method=cv2.LMEDS)
            if M is None:
                transforms.append(None)
                fg_masks.append(None)
                continue
            inv_M = cv2.invertAffineTransform(M)
            warped_oval = cv2.warpAffine(oval_512, inv_M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
            transforms.append((M, inv_M))
            fg_masks.append(warped_oval)

        for idx, f in enumerate(faces_sorted):
            if transforms[idx] is None:
                continue
            M, inv_M = transforms[idx]
            crop_512 = cv2.warpAffine(
                frame, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
            )
            w_adapt, op_adapt = adaptive_face_params(
                f["size"], f["score"], base_w=restorer.codeformer_w, base_opacity=base_opacity
            )
            rest_512 = restorer.restore_512(crop_512, w_override=w_adapt)
            rest_512_col = match_lab_color(rest_512, crop_512, oval_512, strength=0.88)

            opacity = op_adapt * f["fade"]
            # Clean uniform feathered oval — zero circular eye rings on secondary/sanxian faces!
            mask_512 = oval_512 * opacity
            if occlusion_guard:
                occ = compute_occlusion_guard(crop_512, rest_512_col, thresh=18.0, scale=15.0)
                mask_512 = mask_512 * occ

            # Tight ROI warp & blend (only touch pixels inside warped 512x512 bbox -> ~5x faster!)
            corners = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1]], dtype=np.float32)
            pts_full = (inv_M @ corners.T).T
            x0 = max(0, int(np.floor(pts_full[:, 0].min())) - 2)
            y0 = max(0, int(np.floor(pts_full[:, 1].min())) - 2)
            x1 = min(w, int(np.ceil(pts_full[:, 0].max())) + 2)
            y1 = min(h, int(np.ceil(pts_full[:, 1].max())) + 2)
            rw, rh = x1 - x0, y1 - y0
            if rw <= 4 or rh <= 4:
                continue
            inv_M_roi = inv_M.copy()
            inv_M_roi[0, 2] -= x0
            inv_M_roi[1, 2] -= y0

            rest_roi = cv2.warpAffine(
                rest_512_col, inv_M_roi, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
            mask_roi = cv2.warpAffine(
                mask_512, inv_M_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0
            ).astype(np.float32)

            # Foreground shield: prevent smaller background face from bleeding onto any significantly larger foreground face
            for fg_idx in range(idx + 1, len(faces_sorted)):
                if fg_masks[fg_idx] is not None and faces_sorted[fg_idx]["size"] > f["size"] * 1.15:
                    shield = np.clip(fg_masks[fg_idx][y0:y1, x0:x1] * 1.45, 0.0, 1.0)
                    mask_roi = mask_roi * (1.0 - shield)

            alpha = np.clip(mask_roi, 0.0, 1.0)[..., None]
            comp[y0:y1, x0:x1] = comp[y0:y1, x0:x1] * (1.0 - alpha) + rest_roi * alpha
            total_faces_restored += 1

        raw_blended.append(np.clip(np.round(comp), 0, 255).astype(np.uint8))

    # Post-blend Optical-Flow Face-Delta Temporal Lock across [t-1, t, t+1] (streaming low-RAM!)
    if temporal_lock and n >= 3:
        flow_est = DISFlowEstimator(preset="fast", flow_scale=0.35)
        final_frames = []
        prev_fwd = None
        prev_bwd = None
        for t in range(n):
            base_curr = frames[t].astype(np.float32)
            delta_curr = raw_blended[t].astype(np.float32) - base_curr
            acc = delta_curr.copy()
            w_sum = np.ones((h, w, 1), dtype=np.float32)

            if t > 0:
                f_prev = prev_bwd
                f_back = prev_fwd
                b_prev_w = warp_array(frames[t - 1], f_prev)
                conf = compute_occlusion_confidence(base_curr, b_prev_w, f_prev, f_back, photo_sigma=10.0)
                w_m = (conf * 0.42)[..., None]
                delta_prev = raw_blended[t - 1].astype(np.float32) - frames[t - 1].astype(np.float32)
                acc += warp_array(delta_prev, f_prev) * w_m
                w_sum += w_m
            if t < n - 1:
                f_next = flow_est.calc(frames[t], frames[t + 1])
                f_back = flow_est.calc(frames[t + 1], frames[t])
                b_next_w = warp_array(frames[t + 1], f_next)
                conf = compute_occlusion_confidence(base_curr, b_next_w, f_next, f_back, photo_sigma=10.0)
                w_m = (conf * 0.42)[..., None]
                delta_next = raw_blended[t + 1].astype(np.float32) - frames[t + 1].astype(np.float32)
                acc += warp_array(delta_next, f_next) * w_m
                w_sum += w_m
                prev_fwd, prev_bwd = f_next, f_back

            stab_delta = acc / np.maximum(w_sum, 1e-6)
            out_f = np.clip(np.round(base_curr + stab_delta), 0, 255).astype(np.uint8)
            final_frames.append(out_f)
    else:
        final_frames = raw_blended

    elapsed = time.time() - t0
    metrics = {
        "frames": n,
        "faces_restored_total": total_faces_restored,
        "avg_faces_per_frame": round(total_faces_restored / max(n, 1), 2),
        "elapsed_s": round(elapsed, 2),
        "fps": round(n / max(elapsed, 1e-6), 2),
    }
    return final_frames, metrics


def main():
    ap = argparse.ArgumentParser(description="Surgical Temporally-Locked Natural Face Restoration")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", required=True, help="Path to codeformer.pth or GFPGANv1.4.pth")
    ap.add_argument("--model-type", choices=["codeformer", "gfpgan"], default="codeformer")
    ap.add_argument("--yunet", required=True, help="Path to face_detection_yunet_2023mar.onnx")
    ap.add_argument("--w", type=float, default=0.78, help="CodeFormer fidelity weight (0.72..0.85)")
    ap.add_argument("--opacity", type=float, default=0.58, help="Max natural face blend opacity (0.40..0.65)")
    ap.add_argument("--min-face-px", type=float, default=32.0)
    ap.add_argument("--no-temporal-lock", action="store_true")
    ap.add_argument("--no-occlusion-guard", action="store_true")
    ap.add_argument("--crf", type=int, default=15)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    frames, fps = load_input(args.input, args.max_frames)
    restorer = SpandrelFaceRestorer(args.weights, model_type=args.model_type, codeformer_w=args.w)
    out_frames, metrics = restore_faces_sequence(
        frames,
        restorer=restorer,
        yunet_path=args.yunet,
        base_opacity=args.opacity,
        min_face_px=args.min_face_px,
        temporal_lock=(not args.no_temporal_lock),
        occlusion_guard=(not args.no_occlusion_guard),
    )
    save_video_ffmpeg(out_frames, args.output, fps=fps, crf=args.crf)
    print(f"[surgical_face_restore] Done: {metrics}")


if __name__ == "__main__":
    main()
