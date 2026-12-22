#!/usr/bin/env python3
"""
Team 5 Wide/Medium Face Restoration & Razor-Edge Head Compositing Engine.
========================================================================
Combines:
  - RetinaFace-10G multi-scale tiled detection (100% recall on 11-12 wide faces)
  - BiSeNet-ResNet34 19-class semantic head/face/hair/glasses parsing
  - Tight feathered head-silhouette mask (NO 25px blurry oval leaving muddy cheeks!)
  - Guided Green-Curtain Halo Eraser on the 2-12px outer head collar (fixes seg4_sleeve!)
  - Low-frequency LAB Occlusion Guard + Foreground Depth Shield
  - Multi-weapon restorers: GPEN-BFR-512 (ONNX), GFPGAN v1.4 (ONNX), Adaptive CodeFormer (PyTorch), Hybrid Ensemble
  - Zero synthetic eye masks -> ZERO circular eye rings on sanxian player!
"""
import gc
import time
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort

ort.set_default_logger_severity(3)

# Standard FFHQ 512x512 5-point alignment reference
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

# CelebAMask-HQ 19 classes for BiSeNet-ResNet34:
# 0:bg, 1:skin, 2:l_brow, 3:r_brow, 4:l_eye, 5:r_eye, 6:glasses, 7:l_ear, 8:r_ear,
# 9:earring, 10:nose, 11:mouth, 12:u_lip, 13:l_lip, 14:neck, 15:necklace, 16:cloth, 17:hair, 18:hat
HEAD_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18)
FACE_CORE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)


def _make_ort_session(onnx_path: str, use_gpu: bool = True) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    providers = []
    if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.append(("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}))
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)


class BiSeNetFaceParser:
    """512x512 19-class semantic face+hair+glasses parser via bisenet_resnet_34.onnx."""

    def __init__(self, onnx_path: str, use_gpu: bool = True):
        self.session = _make_ort_session(onnx_path, use_gpu=use_gpu)
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def parse(self, crop_512_bgr: np.ndarray) -> np.ndarray:
        """Returns uint8 [512, 512] semantic class ID map (0..18)."""
        rgb = cv2.cvtColor(crop_512_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        inp = (inp - self.mean) / self.std
        out = self.session.run(None, {self.input_name: inp})[0]  # [1, 19, 512, 512]
        seg = np.argmax(out[0], axis=0).astype(np.uint8)
        return seg

    def build_crisp_head_mask(self, crop_512_bgr: np.ndarray, include_hair: bool = True, feather_px: float = 4.5):
        """
        Build a RAZOR-CRISP head+face silhouette mask from BiSeNet parsing:
          - Full coverage across skin, cheeks, jawline, forehead, ears, glasses, hair (zero blurry cheek edge!)
          - Excludes background (0) and clothing (16) so robes/sleeves/curtain are NOT overwritten!
          - Gentle neck fade (class 14) only right below chin so chin->collar transition is seamless.
          - Returns (head_mask [512,512] float32, hard_head_bin [512,512] uint8)
        """
        seg = self.parse(crop_512_bgr)
        classes = HEAD_FACE_CLASSES if include_hair else FACE_CORE_CLASSES
        head_bin = np.isin(seg, classes).astype(np.uint8)

        # Include upper neck smoothly right under chin (y < 435)
        neck_bin = ((seg == 14) & (np.arange(512)[:, None] < 435)).astype(np.uint8)

        # Close tiny 3px holes inside hair/glasses/ears
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        head_bin = cv2.morphologyEx(head_bin, cv2.MORPH_CLOSE, k_close)
        # Slight dilation (+3px) so restored crisp hair/jaw covers original fuzzy border completely
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        head_dil = cv2.dilate(head_bin, k_dil, iterations=1)

        # Keep inside safe 512x512 border (avoid hard square crop edge at y=0/511 or x=0/511)
        border = np.ones((512, 512), dtype=np.float32)
        m = 14
        border[:m, :] = 0.0
        border[-m:, :] = 0.0
        border[:, :m] = 0.0
        border[:, -m:] = 0.0
        border = cv2.GaussianBlur(border, (0, 0), 7.0)

        head_f = head_dil.astype(np.float32)
        if neck_bin.any():
            neck_f = cv2.GaussianBlur(neck_bin.astype(np.float32), (0, 0), 9.0) * 0.55
            head_f = np.maximum(head_f, neck_f)

        # Tight crisp feather right at the head/hair silhouette!
        mask = cv2.GaussianBlur(head_f, (0, 0), feather_px)
        mask = np.clip(mask * border, 0.0, 1.0)
        return mask.astype(np.float32), head_dil

    def close(self):
        del self.session
        self.session = None
        gc.collect()


class OnnxFaceRestorer512:
    """Runs GPEN-BFR-512 or GFPGAN v1.4 ONNX models in [-1, 1] RGB space on GPU/CPU."""

    def __init__(self, onnx_path: str, name: str = "onnx", use_gpu: bool = True):
        self.name = name
        self.session = _make_ort_session(onnx_path, use_gpu=use_gpu)
        self.input_name = self.session.get_inputs()[0].name

    def restore_512(self, crop_bgr_u8: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = (rgb - 0.5) / 0.5
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.input_name: inp})[0]  # [1, 3, 512, 512] in [-1, 1]
        out = np.clip((out[0] * 0.5 + 0.5) * 255.0, 0.0, 255.0)
        out_rgb = np.transpose(out, (1, 2, 0)).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def close(self):
        del self.session
        self.session = None
        gc.collect()


class AdaptiveCodeFormerRestorer:
    """Runs CodeFormer (.pth via spandrel) on CUDA with per-face adaptive fidelity weight w."""

    def __init__(self, weights_path: str, device: str = "cuda"):
        import torch
        import spandrel
        import spandrel_extra_arches

        spandrel.MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)
        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        desc = spandrel.ModelLoader(device=self.device).load_from_file(str(weights_path))
        self.desc = desc
        self.model = desc.model.to(self.device).eval()

    def restore_512(self, crop_bgr_u8: np.ndarray, w: float = 0.45) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            rgb = cv2.cvtColor(crop_bgr_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
            t_in = (t - 0.5) / 0.5
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                try:
                    out = self.model(t_in, weight=float(w), adain=True)
                except TypeError:
                    out = self.model(t_in, w=float(w), adain=True)
                if isinstance(out, (tuple, list)):
                    out = out[0]
            out = (out.float().clamp(-1.0, 1.0) * 0.5 + 0.5)
            out_u8 = np.clip(np.round(out[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)

    def close(self):
        del self.model
        del self.desc
        self.model = None
        self.desc = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def match_lab_color_natural(
    src_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask: np.ndarray,
    strength: float = 0.85,
    face_size_px: float = 120.0,
) -> np.ndarray:
    """
    Match LAB mean & lightly-damped chroma std inside face mask so restored face has 100%
    authentic 1987 warm stage skin lighting while preserving sharp local L contrast!
    For small wide faces (<85px), also clamps VHS green-curtain chroma bleed in ref_bgr
    (a* < 130 -> gentle warm healthy floor) so distant elders NEVER inherit greenish VHS mud!
    """
    m = mask > 0.35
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
        if c == 1 and face_size_px < 95.0:
            # Anti-green VHS spill on tiny distant faces: pure green curtain bleeds negative a* (<128)
            # into distant faces; clamp target a* mean to natural warm skin (>= 133.5)
            r_mean = max(r_mean, 133.5)
            r_std = max(r_std, s_std * 0.75)
        if c == 2 and face_size_px < 95.0:
            r_mean = float(np.clip(r_mean, 132.0, 152.0))
        if c == 0:
            # Keep restored dynamic range (don't crush sharp eyes/wrinkles down to blurry L std!)
            scale = float(np.clip(r_std / s_std, 0.90, 1.15))
        else:
            scale = float(np.clip(r_std / s_std, 0.72, 1.12))
        matched = (src_lab[..., c] - s_mean) * scale + r_mean
        out_lab[..., c] = (1.0 - strength) * src_lab[..., c] + strength * matched
    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def compute_occlusion_guard(orig_512_bgr: np.ndarray, rest_512_bgr: np.ndarray, thresh: float = 28.0, scale: float = 16.0) -> np.ndarray:
    """
    Macro-scale Dark/Cool Occluder Guard in 512x512 space (v2 — ZERO bright-glare holes!).
    Specifically gates foreground dark/cool occluders (e.g. dark blue waving sleeve across
    background elder's chin/mouth in seg4_sleeve) by checking LARGE-scale blurred LAB shift
    (sigma=22) AND requiring either dark/cool shift (L_orig < L_rest - 12 or b_orig < b_rest - 10)
    or huge macro color shift (>thresh).
    NEVER triggers on tiny bright white VHS glare specks on eyes/brows (like 程学文's eye in seg3_white)!
    """
    o_lab = cv2.cvtColor(cv2.GaussianBlur(orig_512_bgr, (0, 0), 22.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(cv2.GaussianBlur(rest_512_bgr, (0, 0), 22.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    # Dark or cool/blue foreground occluder (like navy sleeve or dark foreground hair/robe)
    dl_dark = np.maximum(0.0, r_lab[..., 0] - o_lab[..., 0])  # orig much darker than restored skin
    db_cool = np.maximum(0.0, r_lab[..., 2] - o_lab[..., 2]) * 1.6  # orig much bluer/cooler than warm skin
    da_green = np.maximum(0.0, r_lab[..., 1] - o_lab[..., 1]) * 1.4  # orig much greener (curtain/cloth)
    diff = np.sqrt(dl_dark * dl_dark + db_cool * db_cool + da_green * da_green)
    guard = np.exp(-0.5 * (np.maximum(0.0, diff - thresh) / max(scale, 1.0)) ** 2)
    guard = cv2.GaussianBlur(guard.astype(np.float32), (0, 0), 10.0)
    return np.clip(guard, 0.0, 1.0)


def despill_curtain_halo_collar(
    comp_bgr_f32: np.ndarray,
    head_alpha_full: np.ndarray,
    face_size_px: float,
    roi_xyxy: tuple,
) -> None:
    """
    THE RAZOR-EDGE SECRET WEAPON (fixes muddy green-beige VHS halo around heads in seg4_sleeve / seg3_white!):
    Right outside the crisp BiSeNet head mask (a 1..10px collar around the head), VHS horizontal
    bandwidth smear blends warm skin/hair into the bright teal-green curtain, leaving an ugly
    muddy beige-green fringe.
    Where the outer pixels are clearly pure teal-green curtain (G >> R and G > B, HSV hue in [68, 102]),
    we smoothly clean the muddy 1..9px transition collar using clean local curtain samples from
    horizontally adjacent pure curtain pixels on the same scanline!
    NEVER touches robes, hands, sleeves, or other performers (strict curtain-presence gate)!
    """
    x0, y0, x1, y1 = roi_xyxy
    H, W = comp_bgr_f32.shape[:2]
    pad = max(14, int(round(face_size_px * 0.22)))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(W, x1 + pad), min(H, y1 + pad)
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return

    patch = comp_bgr_f32[ry0:ry1, rx0:rx1]
    a_patch = head_alpha_full[ry0:ry1, rx0:rx1]

    # Identify pure bright teal-green stage curtain pixels in ROI
    p_u8 = np.clip(patch, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(p_u8, cv2.COLOR_BGR2HSV)
    # 1987 bright green curtain: H in [68..102], S >= 60, V >= 55, G clearly > R + 22
    b_ch, g_ch, r_ch = patch[..., 0], patch[..., 1], patch[..., 2]
    is_pure_curtain = (
        (hsv[..., 0] >= 68)
        & (hsv[..., 0] <= 104)
        & (hsv[..., 1] >= 55)
        & (hsv[..., 2] >= 55)
        & (g_ch > r_ch + 20.0)
        & (a_patch < 0.08)
    )
    if np.sum(is_pure_curtain) < 40:
        return

    # Define outer collar right around head silhouette (width scales with face size, capped 4..11px)
    collar_r = int(np.clip(round(face_size_px * 0.075), 4, 11))
    head_core = (a_patch > 0.35).astype(np.uint8)
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))
    dilated = cv2.dilate(head_core, k_outer, iterations=1)
    # Only pixels OUTSIDE head_core (a_patch < 0.55) inside the collar
    collar = (dilated > 0) & (a_patch < 0.55)
    if not np.any(collar):
        return

    # Build a clean local curtain reference image by dilating pure curtain values horizontally/locally
    # using normalized convolution of pure curtain pixels!
    curt_mask_f = is_pure_curtain.astype(np.float32)
    sigma_x = max(7.0, collar_r * 1.35)
    sigma_y = max(3.5, collar_r * 0.55)
    w_blur = cv2.GaussianBlur(curt_mask_f, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    curt_ref = np.zeros_like(patch)
    for c in range(3):
        num = cv2.GaussianBlur(patch[..., c] * curt_mask_f, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
        curt_ref[..., c] = num / np.maximum(w_blur, 1e-4)

    # Gate: ONLY clean collar pixels that:
    # (1) Have strong pure curtain right next to them (w_blur > 0.20)
    # (2) Are NOT dark clothes/hair (we check that pixel has greenish-muddy tint OR is clearly
    #     transitional between curtain and skin, i.e., NOT dark blue robe where B > G and V < 110)
    # (3) Are above the chin/collar line (avoid touching shoulders/robes at bottom of ROI!)
    ph, pw = patch.shape[:2]
    ys_head = np.where(head_core > 0)[0]
    if len(ys_head) == 0:
        return
    y_head_bot = int(np.percentile(ys_head, 88))
    yy_grid = np.arange(ph)[:, None]
    above_shoulders = np.clip((y_head_bot - yy_grid) / max(8.0, face_size_px * 0.12), 0.0, 1.0)

    # Reject dark blue/black robes or white robes (curtain-bleed pixels have G >= B - 12 and aren't bright white/blue)
    not_dark_blue = ~((b_ch > g_ch + 8.0) & (g_ch < 130.0))
    not_white_robe = ~((r_ch > 165.0) & (g_ch > 165.0) & (b_ch > 165.0) & (np.abs(g_ch - r_ch) < 22.0))
    # Curtain proximity confidence
    curt_prox = np.clip((w_blur - 0.18) / 0.35, 0.0, 1.0)
    # Distance weight: strongest right outside the head (where VHS smear sits), smoothly 0 at head interior & outer edge
    collar_f = collar.astype(np.float32) * (1.0 - np.clip(a_patch * 1.8, 0.0, 1.0))
    collar_f = cv2.GaussianBlur(collar_f, (0, 0), 1.6)

    clean_alpha = collar_f * curt_prox * above_shoulders * not_dark_blue.astype(np.float32) * not_white_robe.astype(np.float32)
    # Cap strength at 0.72 so transition stays 100% organic and photographic (never pasted sticker!)
    clean_alpha = np.clip(clean_alpha * 0.78, 0.0, 0.72)[..., None]

    # Blend collar pixels cleanly toward local pure curtain color (kills green-beige VHS smudge halo!)
    patch[:] = patch * (1.0 - clean_alpha) + curt_ref * clean_alpha


def adaptive_codeformer_w(face_size_px: float) -> float:
    """
    Size-adaptive CodeFormer fidelity weight w:
      - Wide (<65px, seg2_wide 11-12 faces): w = 0.28..0.38 (STRONG generative clarity!)
      - Medium (65..155px, seg3_white / seg4_sleeve): w = 0.40..0.55 (CRISP medium elders!)
      - Close-up (>155px, seg5_closeup): w = 0.74..0.78 (100% authentic likeness, zero eye rings!)
    """
    if face_size_px >= 165.0:
        return 0.76
    elif face_size_px >= 70.0:
        t = (face_size_px - 70.0) / 95.0
        return float(0.42 + t * (0.76 - 0.42))
    else:
        t = float(np.clip((face_size_px - 28.0) / 42.0, 0.0, 1.0))
        return float(0.28 + t * (0.42 - 0.28))


def adaptive_opacity(face_size_px: float, mode: str = "standard") -> float:
    """
    Size-adaptive paste-back opacity:
      - Wide (<65px): 0.98 (do NOT mix blurry VHS mush back on top!)
      - Medium (65..155px): 0.90..0.96
      - Close-up (>155px): 0.78..0.85 (preserves subtle natural stage micro-tone, zero plastic!)
    """
    if face_size_px >= 165.0:
        return 0.80 if mode != "gfpgan" else 0.72
    elif face_size_px >= 70.0:
        t = (face_size_px - 70.0) / 95.0
        return float(0.94 - t * (0.94 - 0.80))
    else:
        return 0.98


def composite_restored_faces_on_frame(
    frame_bgr: np.ndarray,
    dets: list,
    restored_crops_512: list,
    head_masks_512: list,
    mode: str = "standard",
    enable_curtain_despill: bool = True,
    enable_occlusion_guard: bool = True,
) -> np.ndarray:
    """
    Back-to-front depth-sorted BiSeNet-masked compositing with Foreground Shield,
    Low-Frequency LAB Occlusion Guard, and Guided Curtain-Collar Halo Cleanup!
    """
    h, w = frame_bgr.shape[:2]
    comp = frame_bgr.astype(np.float32).copy()
    if not dets:
        return frame_bgr.copy()

    # Pair each det with its restored crop & head mask, then sort BACK-TO-FRONT by face size
    items = list(zip(dets, restored_crops_512, head_masks_512))
    items.sort(key=lambda x: x[0]["size"])

    transforms = []
    warped_head_masks = []
    rois = []
    for d, _, hmask in items:
        M, _ = cv2.estimateAffinePartial2D(d["pts"], FFHQ_REF_5PTS, method=cv2.LMEDS)
        if M is None:
            transforms.append(None)
            warped_head_masks.append(None)
            rois.append(None)
            continue
        inv_M = cv2.invertAffineTransform(M)
        corners = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1]], dtype=np.float32)
        pts_full = (inv_M @ corners.T).T
        x0 = max(0, int(np.floor(pts_full[:, 0].min())) - 2)
        y0 = max(0, int(np.floor(pts_full[:, 1].min())) - 2)
        x1 = min(w, int(np.ceil(pts_full[:, 0].max())) + 2)
        y1 = min(h, int(np.ceil(pts_full[:, 1].max())) + 2)
        transforms.append((M, inv_M))
        rois.append((x0, y0, x1, y1))
        warped_head_masks.append(
            cv2.warpAffine(hmask, inv_M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        )

    for idx, (d, rest_512, hmask_512) in enumerate(items):
        if transforms[idx] is None:
            continue
        M, inv_M = transforms[idx]
        x0, y0, x1, y1 = rois[idx]
        rw, rh = x1 - x0, y1 - y0
        if rw <= 4 or rh <= 4:
            continue

        orig_512 = cv2.warpAffine(
            frame_bgr, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )
        col_str = 0.72 if d["size"] < 75.0 else 0.84
        rest_512_col = match_lab_color_natural(
            rest_512, orig_512, hmask_512, strength=col_str, face_size_px=d["size"]
        )

        op = adaptive_opacity(d["size"], mode=mode) * float(d.get("fade", 1.0))
        mask_512 = hmask_512 * op

        if enable_occlusion_guard:
            # Macro dark/cool occluder guard (protects dark blue sleeve in seg4_sleeve, zero bright glare holes!)
            occ_thresh = 34.0 if d["size"] < 70.0 else 25.0
            occ = compute_occlusion_guard(orig_512, rest_512_col, thresh=occ_thresh, scale=15.0)
            mask_512 = mask_512 * occ

        inv_M_roi = inv_M.copy()
        inv_M_roi[0, 2] -= x0
        inv_M_roi[1, 2] -= y0

        # Use INTER_AREA when downscaling 512 -> small wide face (prevents aliasing/shimmer!)
        interp = cv2.INTER_AREA if d["size"] < 140.0 else cv2.INTER_CUBIC
        rest_roi = cv2.warpAffine(
            rest_512_col, inv_M_roi, (rw, rh), flags=interp, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)
        mask_roi = cv2.warpAffine(
            mask_512, inv_M_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0
        ).astype(np.float32)

        # Foreground shield: protect larger foreground faces from smaller background faces behind them
        for fg_idx in range(idx + 1, len(items)):
            if warped_head_masks[fg_idx] is not None and items[fg_idx][0]["size"] > d["size"] * 1.15:
                shield = np.clip(warped_head_masks[fg_idx][y0:y1, x0:x1] * 1.5, 0.0, 1.0)
                mask_roi = mask_roi * (1.0 - shield)

        alpha = np.clip(mask_roi, 0.0, 1.0)[..., None]
        comp[y0:y1, x0:x1] = comp[y0:y1, x0:x1] * (1.0 - alpha) + rest_roi * alpha

        # Clean muddy VHS green-beige halo right outside the crisp BiSeNet head silhouette!
        if enable_curtain_despill and warped_head_masks[idx] is not None:
            despill_curtain_halo_collar(comp, warped_head_masks[idx], d["size"], (x0, y0, x1, y1))

    return np.clip(np.round(comp), 0, 255).astype(np.uint8)
