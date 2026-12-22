"""Zone-Adaptive Multi-Champion GPU Hybrid Compositor for 《八仙庆寿》 Zerg Restoration Tournament.

Routes each pixel/region to its winning specialist engine with zero seam, zero circular halos,
curtain-aware edge protection, and occlusion-gated DIS optical-flow temporal locking:
  - Base layer (robes, silk folds, instruments, text, head-to-curtain silhouette): `body_layer`
  - Wide & medium faces (25..130 px @ 1280x960): `wide_face_layer`
  - Close-up faces (>130 px @ 1280x960): `closeup_face_layer` (smooth ramp across 110..150 px)
  - Final color / bright-stage finishing: `.cube` 3D LUT (PyTorch CUDA grid_sample or CPU trilinear)
    or direct call to `team4_color_optics/scripts/apply_cinema_grade.py`, guarded by ΔY_curtain ≈ 0.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

# Lazy-load torch only when CUDA 3D-LUT acceleration is explicitly requested
_TORCH = None
_F = None


def _get_torch():
    global _TORCH, _F
    if _TORCH is None:
        try:
            import torch
            import torch.nn.functional as F
            _TORCH, _F = torch, F
        except Exception:
            _TORCH, _F = False, False
    return _TORCH, _F

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
DEFAULT_YUNET = ROOT / "team3_vsr_face" / "weights" / "face_detection_yunet_2023mar.onnx"
DEFAULT_LUT = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"


@dataclass
class FaceDet:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def size(self) -> float:
        return float(np.sqrt(self.w * self.h))

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass
class FusionConfig:
    target_w: int = 1280
    target_h: int = 960
    # Face size thresholds defined at 1280x960 reference scale (auto-scaled if 1440x1080)
    min_face_px: float = 22.0
    closeup_low_px: float = 110.0   # 0% closeup / 100% wide below this
    closeup_high_px: float = 150.0  # 100% closeup / 0% wide above this
    wide_score_thresh: float = 0.42
    base_score_thresh: float = 0.55
    closeup_opacity: float = 1.0
    wide_opacity: float = 1.0
    color_match_strength: float = 0.65  # Low-freq mean/std match of face layer to body layer
    curtain_guard: bool = True          # Prevent face mask from bleeding onto bright green curtain
    temporal_strength: float = 0.24     # Occlusion-gated optical-flow stabilization (0=off)
    use_cuda_lut: bool = True
    use_v6_gpu: bool = True             # Plug in CinemaOpticsV6GPU (silhouette warp-sharp + silk folds + dY=0)
    lut_path: Optional[str] = None
    yunet_path: str = str(DEFAULT_YUNET)


def _iou(a: FaceDet, b: FaceDet) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.w * a.h + b.w * b.h - inter + 1e-6
    return inter / union


def _nms(dets: list[FaceDet], iou_thresh: float = 0.35) -> list[FaceDet]:
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[FaceDet] = []
    for d in dets:
        if all(_iou(d, k) < iou_thresh for k in kept):
            kept.append(d)
    return kept


class MultiScaleYuNetDetector:
    """Detects both close-up faces (>130px) and tiny distant stage faces (25-60px) reliably."""

    def __init__(self, model_path: str = str(DEFAULT_YUNET), base_thresh: float = 0.55, wide_thresh: float = 0.42):
        self.model_path = str(model_path)
        self.base_thresh = base_thresh
        self.wide_thresh = wide_thresh
        self._detectors: dict[tuple[int, int, float], cv2.FaceDetectorYN] = {}
        self._prev_dets: list[FaceDet] = []

    def _get(self, w: int, h: int, thresh: float) -> cv2.FaceDetectorYN:
        key = (w, h, round(thresh, 3))
        if key not in self._detectors:
            # OpenCV C++ ONNX loader fails on non-ASCII Windows paths; stage a 232KB ASCII copy on E:
            src_p = Path(self.model_path)
            ascii_p = Path(r"E:\~Video\_zerg_yunet.onnx")
            if not ascii_p.exists() or ascii_p.stat().st_size != src_p.stat().st_size:
                ascii_p.write_bytes(src_p.read_bytes())
            self._detectors[key] = cv2.FaceDetectorYN.create(
                str(ascii_p), "", (w, h),
                score_threshold=thresh, nms_threshold=0.3, top_k=100,
            )
        return self._detectors[key]

    def _run_on_bgr(self, bgr: np.ndarray, thresh: float) -> list[FaceDet]:
        h, w = bgr.shape[:2]
        det = self._get(w, h, thresh)
        _, faces = det.detect(bgr)
        out: list[FaceDet] = []
        if faces is not None:
            for f in faces:
                x, y, bw, bh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[14])
                if bw >= 12 and bh >= 12:
                    out.append(FaceDet(x, y, x + bw, y + bh, score))
        return out

    def detect(self, rgb_u8: np.ndarray, temporal_smooth: bool = True) -> list[FaceDet]:
        h, w = rgb_u8.shape[:2]
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        all_dets: list[FaceDet] = []

        # Pass 1: Full-frame 1.0x (catches close-up & medium faces cleanly)
        scale_ref = w / 1280.0
        for d in self._run_on_bgr(bgr, self.base_thresh):
            # Real close-up faces (>125px) always score >= 0.72; blocks false positives on silk robes/sleeves!
            if d.size > 125.0 * scale_ref and d.score < 0.72:
                continue
            all_dets.append(d)

        # Pass 2: 1.75x upscaled tiled scan on upper/middle stage band (y in 0..0.82*H)
        # Strictly for tiny/distant faces (<= 95px @ 1280x960) so upscaled robe folds NEVER trigger!
        y_end = int(h * 0.82)
        band = bgr[:y_end, :]
        split_w = int(w * 0.60)
        tile_specs = [(0, split_w), (w - split_w, w)]
        scale = 1.75
        for x0, x1 in tile_specs:
            crop = band[:, x0:x1]
            ch, cw = crop.shape[:2]
            up = cv2.resize(crop, (int(round(cw * scale)), int(round(ch * scale))), interpolation=cv2.INTER_CUBIC)
            for d in self._run_on_bgr(up, self.wide_thresh):
                mapped = FaceDet(
                    d.x1 / scale + x0,
                    d.y1 / scale,
                    d.x2 / scale + x0,
                    d.y2 / scale,
                    d.score * 0.98,
                )
                if mapped.size <= 95.0 * scale_ref:
                    all_dets.append(mapped)

        # Filter implausible aspect ratios & clip to frame
        min_px = 20.0 * scale_ref
        filtered: list[FaceDet] = []
        for d in all_dets:
            d = FaceDet(
                max(0.0, min(w - 1.0, d.x1)),
                max(0.0, min(h - 1.0, d.y1)),
                max(1.0, min(float(w), d.x2)),
                max(1.0, min(float(h), d.y2)),
                d.score,
            )
            ar = d.w / max(1.0, d.h)
            if d.size >= min_px and 0.45 <= ar <= 1.75:
                filtered.append(d)

        dets = _nms(filtered, iou_thresh=0.32)

        # Temporal EMA box stabilization across consecutive frames (prevents mask jitter)
        if temporal_smooth and self._prev_dets:
            smoothed: list[FaceDet] = []
            for d in dets:
                best_prev = max(self._prev_dets, key=lambda p: _iou(d, p))
                if _iou(d, best_prev) >= 0.45:
                    a = 0.65
                    smoothed.append(FaceDet(
                        a * d.x1 + (1 - a) * best_prev.x1,
                        a * d.y1 + (1 - a) * best_prev.y1,
                        a * d.x2 + (1 - a) * best_prev.x2,
                        a * d.y2 + (1 - a) * best_prev.y2,
                        d.score,
                    ))
                else:
                    smoothed.append(d)
            dets = smoothed

        self._prev_dets = dets
        return dets

    def reset_temporal(self) -> None:
        self._prev_dets = []


def compute_curtain_matte(rgb_f32: np.ndarray) -> np.ndarray:
    """Returns [0,1] matte of the bright green stage curtain (1 = curtain, 0 = foreground)."""
    r, g, b = rgb_f32[..., 0], rgb_f32[..., 1], rgb_f32[..., 2]
    # Curtain has strong G dominance over R, moderate-high B (cyan-green), and non-black luma
    g_dom = g - np.maximum(r, 0.72 * b)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    m = np.clip((g_dom - 0.055) / 0.11, 0.0, 1.0) * np.clip((luma - 0.12) / 0.12, 0.0, 1.0)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)


def make_face_feather_mask(
    h: int,
    w: int,
    det: FaceDet,
    curtain_matte: Optional[np.ndarray] = None,
    pad_x: float = 0.22,
    pad_top: float = 0.30,
    pad_bot: float = 0.16,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Create an anatomical superellipse soft mask (zero circular halo rings, curtain-protected)."""
    x0 = max(0, int(np.floor(det.x1 - det.w * pad_x)))
    x1 = min(w, int(np.ceil(det.x2 + det.w * pad_x)))
    y0 = max(0, int(np.floor(det.y1 - det.h * pad_top)))
    y1 = min(h, int(np.ceil(det.y2 + det.h * pad_bot)))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return np.zeros((0, 0), dtype=np.float32), (x0, y0, x1, y1)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    rx = max(2.0, 0.5 * (x1 - x0))
    ry = max(2.0, 0.5 * (y1 - y0))

    # Superellipse exponent p=2.6 fits head+jaw naturally; TIGHT crisp edge (r=0.78..0.96, zero blurry wide oval!)
    dist = (np.abs((xx - cx) / rx) ** 2.6 + np.abs((yy - cy) / ry) ** 2.6) ** (1.0 / 2.6)
    t = np.clip((dist - 0.78) / 0.18, 0.0, 1.0)
    mask = 0.5 * (1.0 + np.cos(np.pi * t))

    # Curtain-edge protection: never let face patch bleed onto the bright green stage backdrop
    if curtain_matte is not None:
        cm = curtain_matte[y0:y1, x0:x1]
        mask = mask * (1.0 - np.clip(cm * 1.25, 0.0, 1.0))

    sigma = max(0.8, min(2.5, 0.022 * det.size))
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return mask, (x0, y0, x1, y1)


def color_match_patch(src_patch: np.ndarray, ref_patch: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    """Match low-frequency YCbCr mean of face patch to body layer to prevent color seams."""
    if strength <= 0.0 or mask.sum() < 10.0:
        return src_patch
    w = mask[..., None]
    w_sum = float(w.sum()) + 1e-6
    src_mean = (src_patch * w).sum(axis=(0, 1), keepdims=True) / w_sum
    ref_mean = (ref_patch * w).sum(axis=(0, 1), keepdims=True) / w_sum
    delta = np.clip(ref_mean - src_mean, -0.06, 0.06) * strength
    return np.clip(src_patch + delta, 0.0, 1.0)


class CubeLUT3D:
    """Fast 65^3 .cube 3D LUT applier with PyTorch CUDA grid_sample (<0.5ms/frame) + CPU fallback."""

    def __init__(self, cube_path: str | Path, use_cuda: bool = True):
        self.path = Path(cube_path)
        self.size, self.table = self._load_cube(self.path)
        self.use_cuda = False
        self._lut_tensor = None
        if use_cuda:
            torch, _ = _get_torch()
            if torch and torch.cuda.is_available():
                self.use_cuda = True
                # table shape (N, N, N, 3) indexed by [b, g, r] in .cube (R varies fastest!)
                # grid_sample expects (1, C=3, D=B, H=G, W=R) and grid coords (x=R, y=G, z=B) in [-1, 1]
                t = torch.from_numpy(self.table).permute(3, 0, 1, 2).unsqueeze(0).contiguous().cuda()
                self._lut_tensor = t.float()

    @staticmethod
    def _load_cube(path: Path) -> tuple[int, np.ndarray]:
        size = 0
        vals: list[list[float]] = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("LUT_3D_SIZE"):
                    size = int(s.split()[1])
                elif s[0].isdigit() or s[0] in "-.":
                    parts = s.split()
                    if len(parts) == 3:
                        vals.append([float(parts[0]), float(parts[1]), float(parts[2])])
        assert size > 1 and len(vals) == size ** 3, f"Invalid .cube LUT: {path}"
        arr = np.asarray(vals, dtype=np.float32).reshape(size, size, size, 3)  # [b, g, r, rgb]
        return size, arr

    def apply(self, rgb_f32: np.ndarray) -> np.ndarray:
        if self.use_cuda and self._lut_tensor is not None:
            torch, F = _get_torch()
            with torch.no_grad():
                h, w, _ = rgb_f32.shape
                # grid shape: (1, 1, H, W, 3) with (R, G, B) mapped to [-1, 1]
                x = torch.from_numpy(rgb_f32).cuda(non_blocking=True)
                grid = (x * 2.0 - 1.0).view(1, 1, h, w, 3)
                out = F.grid_sample(self._lut_tensor, grid, mode="bilinear", padding_mode="border", align_corners=True)
                out = out.squeeze(0).squeeze(1).permute(1, 2, 0).clamp_(0.0, 1.0)
                return out.cpu().numpy()

        # Vectorized CPU trilinear interpolation
        n = self.size - 1
        r = np.clip(rgb_f32[..., 0], 0.0, 1.0) * n
        g = np.clip(rgb_f32[..., 1], 0.0, 1.0) * n
        b = np.clip(rgb_f32[..., 2], 0.0, 1.0) * n
        r0 = np.floor(r).astype(np.int32); r1 = np.minimum(r0 + 1, n); dr = (r - r0)[..., None]
        g0 = np.floor(g).astype(np.int32); g1 = np.minimum(g0 + 1, n); dg = (g - g0)[..., None]
        b0 = np.floor(b).astype(np.int32); b1 = np.minimum(b0 + 1, n); db = (b - b0)[..., None]
        t = self.table
        c00 = t[b0, g0, r0] * (1 - dr) + t[b0, g0, r1] * dr
        c01 = t[b0, g1, r0] * (1 - dr) + t[b0, g1, r1] * dr
        c10 = t[b1, g0, r0] * (1 - dr) + t[b1, g0, r1] * dr
        c11 = t[b1, g1, r0] * (1 - dr) + t[b1, g1, r1] * dr
        c0 = c00 * (1 - dg) + c01 * dg
        c1 = c10 * (1 - dg) + c11 * dg
        return np.clip(c0 * (1 - db) + c1 * db, 0.0, 1.0)


class OpticalFlowTemporalLock:
    """Occlusion-gated DIS optical-flow temporal stabilizer (zero sleeve smear!)."""

    def __init__(self, strength: float = 0.24):
        self.strength = float(np.clip(strength, 0.0, 0.5))
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.prev_rgb: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_rgb = None
        self.prev_gray = None

    def process(self, rgb_f32: np.ndarray) -> np.ndarray:
        if self.strength <= 0.0:
            return rgb_f32
        gray = cv2.cvtColor((rgb_f32 * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if self.prev_rgb is None or self.prev_gray is None or self.prev_rgb.shape != rgb_f32.shape:
            self.prev_rgb = rgb_f32.copy()
            self.prev_gray = gray
            return rgb_f32

        # Compute flow at half-res for speed (~6ms/frame on CPU), upsample cleanly
        h, w = gray.shape
        g_cur = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        g_prv = cv2.resize(self.prev_gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        flow_bwd = self.dis.calc(g_cur, g_prv, None)  # maps cur -> prev
        flow_fwd = self.dis.calc(g_prv, g_cur, None)  # maps prev -> cur

        # Upsample flow to full res
        fb = cv2.resize(flow_bwd, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        ff = cv2.resize(flow_fwd, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0

        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + fb[..., 0]
        map_y = grid_y + fb[..., 1]

        warped_prev = cv2.remap(self.prev_rgb, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Forward-backward consistency check -> kills ghosting on waving sleeves!
        ff_warped = cv2.remap(ff, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.linalg.norm(fb + ff_warped, axis=-1)
        occ_gate = np.exp(-0.5 * (fb_err / 1.5) ** 2)

        # Intensity residual gate -> never smear fast-moving specular/mouth/eye transitions
        luma_diff = np.mean(np.abs(rgb_f32 - warped_prev), axis=-1)
        diff_gate = np.exp(-0.5 * (luma_diff / 0.045) ** 2)

        # Motion magnitude gate -> drop blend on very fast sleeve motion (>12px/frame)
        mag = np.linalg.norm(fb, axis=-1)
        mag_gate = np.clip(1.0 - (mag - 6.0) / 10.0, 0.0, 1.0)

        w_blend = (self.strength * occ_gate * diff_gate * mag_gate)[..., None].astype(np.float32)
        out = np.clip(rgb_f32 * (1.0 - w_blend) + warped_prev * w_blend, 0.0, 1.0)
        self.prev_rgb = out.copy()
        self.prev_gray = gray
        return out


def _resize_to(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    if iw == w and ih == h:
        return img
    interp = cv2.INTER_AREA if iw > w else cv2.INTER_LANCZOS4
    return cv2.resize(img, (w, h), interpolation=interp)


class ZoneHybridCompositor:
    """Combines body_layer + wide_face_layer + closeup_face_layer + bright-stage LUT + temporal lock."""

    def __init__(self, cfg: FusionConfig):
        self.cfg = cfg
        self.detector = MultiScaleYuNetDetector(
            cfg.yunet_path, base_thresh=cfg.base_score_thresh, wide_thresh=cfg.wide_score_thresh
        )
        self.v6_gpu = None
        if cfg.use_v6_gpu and cfg.use_cuda_lut:
            torch, _ = _get_torch()
            if torch and torch.cuda.is_available():
                t4_scripts = str(ROOT / "team4_color_optics" / "scripts")
                if t4_scripts not in sys.path:
                    sys.path.insert(0, t4_scripts)
                from cinema_optics_gpu import CinemaOpticsV6GPU
                self.v6_gpu = CinemaOpticsV6GPU(for_ai_sr=True).to("cuda").eval()
        self.lut = CubeLUT3D(cfg.lut_path, use_cuda=cfg.use_cuda_lut) if (cfg.lut_path and self.v6_gpu is None) else None
        self.temporal = OpticalFlowTemporalLock(cfg.temporal_strength)

    def reset(self) -> None:
        self.detector.reset_temporal()
        self.temporal.reset()

    def fuse_frame(
        self,
        body_rgb_u8: np.ndarray,
        closeup_rgb_u8: Optional[np.ndarray] = None,
        wide_rgb_u8: Optional[np.ndarray] = None,
        detect_ref_u8: Optional[np.ndarray] = None,
        temporal_mode: bool = False,
    ) -> tuple[np.ndarray, dict]:
        tw, th = self.cfg.target_w, self.cfg.target_h
        body = _resize_to(body_rgb_u8, tw, th).astype(np.float32) / 255.0
        closeup = _resize_to(closeup_rgb_u8, tw, th).astype(np.float32) / 255.0 if closeup_rgb_u8 is not None else None
        wide = _resize_to(wide_rgb_u8, tw, th).astype(np.float32) / 255.0 if wide_rgb_u8 is not None else None
        ref_u8 = _resize_to(detect_ref_u8, tw, th) if detect_ref_u8 is not None else _resize_to(body_rgb_u8, tw, th)

        dets = self.detector.detect(ref_u8, temporal_smooth=temporal_mode)
        curtain_matte = compute_curtain_matte(body) if self.cfg.curtain_guard else None

        out = body.copy()
        scale_ref = tw / 1280.0
        lo_px = self.cfg.closeup_low_px * scale_ref
        hi_px = self.cfg.closeup_high_px * scale_ref

        n_closeup, n_wide = 0, 0
        face_info = []
        for d in dets:
            # Smooth routing weight w_cu in [0, 1]
            w_cu = float(np.clip((d.size - lo_px) / max(1.0, hi_px - lo_px), 0.0, 1.0))
            w_wd = 1.0 - w_cu
            if w_cu >= 0.5:
                n_closeup += 1
            else:
                n_wide += 1

            mask, (x0, y0, x1, y1) = make_face_feather_mask(th, tw, d, curtain_matte=curtain_matte)
            if mask.size == 0:
                continue

            ref_patch = out[y0:y1, x0:x1]
            blended_face = np.zeros_like(ref_patch)
            total_w = 0.0

            if closeup is not None and w_cu > 1e-3:
                p_cu = color_match_patch(closeup[y0:y1, x0:x1], ref_patch, mask, self.cfg.color_match_strength)
                blended_face += p_cu * (w_cu * self.cfg.closeup_opacity)
                total_w += w_cu * self.cfg.closeup_opacity

            if wide is not None and w_wd > 1e-3:
                p_wd = color_match_patch(wide[y0:y1, x0:x1], ref_patch, mask, self.cfg.color_match_strength)
                blended_face += p_wd * (w_wd * self.cfg.wide_opacity)
                total_w += w_wd * self.cfg.wide_opacity

            if total_w > 1e-3:
                # Normalize if total_w > 1, otherwise partial opacity blends naturally with body_layer
                eff_alpha = mask * min(1.0, total_w)
                face_src = blended_face / max(1.0, total_w) if total_w > 1.0 else (blended_face / total_w)
                out[y0:y1, x0:x1] = ref_patch * (1.0 - eff_alpha[..., None]) + face_src * eff_alpha[..., None]

            face_info.append({
                "bbox": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
                "size_px": round(d.size, 1),
                "score": round(d.score, 3),
                "route": "closeup" if w_cu >= 0.5 else "wide",
                "w_closeup": round(w_cu, 2),
            })

        # Bright-stage finishing (CinemaOpticsV6GPU preferred, fallback to .cube LUT) + ΔY_curtain telemetry
        dy_curtain = 0.0
        if self.v6_gpu is not None:
            torch, _ = _get_torch()
            pre_curtain_y = self._curtain_luma(out, curtain_matte)
            with torch.no_grad():
                x_t = torch.from_numpy(out).permute(2, 0, 1).unsqueeze(0).contiguous().cuda()
                y_t = self.v6_gpu(x_t).squeeze(0).permute(1, 2, 0).clamp_(0.0, 1.0)
                out = y_t.cpu().numpy()
            post_curtain_y = self._curtain_luma(out, curtain_matte)
            dy_curtain = float(post_curtain_y - pre_curtain_y)
        elif self.lut is not None:
            pre_curtain_y = self._curtain_luma(out, curtain_matte)
            out = self.lut.apply(out)
            post_curtain_y = self._curtain_luma(out, curtain_matte)
            dy_curtain = float(post_curtain_y - pre_curtain_y)

        # Temporal optical-flow lock (video sequences)
        if temporal_mode and self.cfg.temporal_strength > 0.0:
            out = self.temporal.process(out)

        out_u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
        stats = {
            "num_faces": len(dets),
            "num_closeup": n_closeup,
            "num_wide": n_wide,
            "dy_curtain": round(dy_curtain, 5),
            "faces": face_info,
        }
        return out_u8, stats

    @staticmethod
    def _curtain_luma(rgb_f32: np.ndarray, matte: Optional[np.ndarray]) -> float:
        if matte is None or matte.sum() < 100.0:
            return 0.0
        y = 0.2126 * rgb_f32[..., 0] + 0.7152 * rgb_f32[..., 1] + 0.0722 * rgb_f32[..., 2]
        return float((y * matte).sum() / (matte.sum() + 1e-6))


def _read_rgb(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_rgb(path: Path, rgb_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {path}")
    buf.tofile(str(path))


def fuse_directory_sequence(
    body_dir: Path,
    out_dir: Path,
    cfg: FusionConfig,
    closeup_dir: Optional[Path] = None,
    wide_dir: Optional[Path] = None,
    ref_dir: Optional[Path] = None,
) -> dict:
    """Fuse an entire PNG frame sequence (e.g. 125 frames @ 25fps) with temporal locking."""
    comp = ZoneHybridCompositor(cfg)
    comp.reset()
    body_files = sorted(body_dir.glob("*.png"))
    assert body_files, f"No PNGs in {body_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dy_list = []
    face_counts = []
    for bf in body_files:
        name = bf.name
        body = _read_rgb(bf)
        cu = _read_rgb(closeup_dir / name) if (closeup_dir and (closeup_dir / name).exists()) else None
        wd = _read_rgb(wide_dir / name) if (wide_dir and (wide_dir / name).exists()) else None
        rf = _read_rgb(ref_dir / name) if (ref_dir and (ref_dir / name).exists()) else None
        fused, st = comp.fuse_frame(body, cu, wd, rf, temporal_mode=True)
        _write_rgb(out_dir / name, fused)
        dy_list.append(st["dy_curtain"])
        face_counts.append(st["num_faces"])
    dt = time.perf_counter() - t0
    return {
        "frames": len(body_files),
        "elapsed_s": round(dt, 2),
        "fps": round(len(body_files) / max(1e-6, dt), 2),
        "mean_faces": round(float(np.mean(face_counts)), 2),
        "max_abs_dy_curtain": round(float(np.max(np.abs(dy_list))), 5),
        "config": asdict(cfg),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Zone-Adaptive Multi-Champion GPU Hybrid Compositor")
    ap.add_argument("--body", required=True, help="Body/robe/edge layer PNG or directory of PNGs")
    ap.add_argument("--closeup", default=None, help="Close-up face champion PNG or directory")
    ap.add_argument("--wide", default=None, help="Wide/medium face champion PNG or directory")
    ap.add_argument("--ref", default=None, help="Optional reference image/dir for face detection")
    ap.add_argument("--lut", default=str(DEFAULT_LUT), help="65^3 .cube LUT path (pass 'none' to disable)")
    ap.add_argument("--out", required=True, help="Output PNG or directory")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--temporal", type=float, default=0.24, help="Optical-flow temporal lock strength (0=off)")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--no-v6-gpu", action="store_true", help="Disable CinemaOpticsV6GPU and use plain .cube LUT")
    args = ap.parse_args()

    cfg = FusionConfig(
        target_w=args.width,
        target_h=args.height,
        temporal_strength=args.temporal,
        use_cuda_lut=not args.no_cuda,
        use_v6_gpu=(not args.no_cuda) and (not args.no_v6_gpu),
        lut_path=None if str(args.lut).lower() == "none" else args.lut,
    )
    body_p, out_p = Path(args.body), Path(args.out)
    cu_p = Path(args.closeup) if args.closeup else None
    wd_p = Path(args.wide) if args.wide else None
    rf_p = Path(args.ref) if args.ref else None

    if body_p.is_dir():
        res = fuse_directory_sequence(body_p, out_p, cfg, cu_p, wd_p, rf_p)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        comp = ZoneHybridCompositor(cfg)
        fused, st = comp.fuse_frame(
            _read_rgb(body_p),
            _read_rgb(cu_p) if cu_p else None,
            _read_rgb(wd_p) if wd_p else None,
            _read_rgb(rf_p) if rf_p else None,
            temporal_mode=False,
        )
        _write_rgb(out_p, fused)
        print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
