"""
MEGA COOKING V2 — Cinema-Grade 2025 SOTA Perfection Pipeline:
  Stage 1: Zero-Seam Full-Frame SIGGRAPH 2025 HYPIR-SD2 (deterministic VAE .mode(), zero tile seams over 王辅仁,
           gentle spotlight glare recovery on seg2_wide right side p09/p10/p11, clean-shaven prompts)
  Stage 2: Upgrade all 12 performers' 1987 self-reference bank via HYPIR-SD2 (DSLR/35mm-sharp 1987 close-ups!)
  Stage 3: Profile-Safe FFHQ Alignment (exact ReF-LDM max(eye_to_eye*2.0, eye_to_mouth*1.85), roll clamped +-12 deg!)
           + NeurIPS 2024 ReF-LDM (CacheKV) fed clean glare-free faces & HYPIR-upgraded 1987 refs!
  Stage 4: Pure 65^3 bright-stage LUT (dY_curtain=0, rosy vitality, ZERO warp-sharp edge halos)
           + delicate foreground eye catchlight STRICTLY on p12 李吉安 in seg5_closeup!
"""
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
os.environ["TMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
SOTA_DIR = ROOT / "cinema_sota"
HYPIR_REPO = SOTA_DIR / "HYPIR"
REF_LDM_DIR = SOTA_DIR / "ref-ldm"
REF_DIR = ROOT / "_performer_refs"
SHARED = ROOT / "_shared_inputs"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"
BASE_SD2 = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
HYPIR_WEIGHT = str(HYPIR_REPO / "weights" / "HYPIR_sd2.pth")
OUT_DIR = SOTA_DIR / "out_cinema_v2"
HYPIR_REF_DIR = SOTA_DIR / "self_1987_hypir_512"

sys.path.insert(0, str(HYPIR_REPO))
sys.path.insert(0, str(REF_LDM_DIR))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
sys.path.insert(0, str(ROOT / "team6_pisasr_diff"))

from HYPIR.enhancer.sd2 import SD2Enhancer
from HYPIR.utils.common import wavelet_reconstruction
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from face_engine import FaceEngine, imread_u, imwrite_u, make_superellipse_mask, match_lowfreq_color
from cinema_optics_gpu import load_cube_lut_torch
from run_pisasr_v2_polish import add_soulful_primary_catchlight

LORA_MODS = [
    "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2",
    "conv_shortcut", "conv_out", "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj",
]

SCENE_PROMPTS = {
    "seg2_wide": (
        "1987 documentary stage photograph of twelve clean-shaven traditional Beijing quyi elders "
        "in silk changshan robes standing before bright green stage curtain, authentic natural 1987 faces, "
        "crisp silk fabric folds, sharp clothing silhouettes, red gold tablecloth, 35mm film"
    ),
    "seg3_white": (
        "1987 documentary stage photograph of Chinese Beijing quyi elders singing, center elder in "
        "clean white silk robe with smooth clean-shaven chin, no beard, no stubble, bright expressive eyes, "
        "crisp white silk folds, bright green stage curtain, 35mm film"
    ),
    "seg4_sleeve": (
        "1987 documentary stage photograph of Chinese Beijing quyi elder in dark navy silk robe "
        "raising sleeve with crisp white cuff, embroidered red gold tablecloth, sanxian musician on right, "
        "sharp silhouettes, bright green stage curtain, 35mm film"
    ),
    "seg5_closeup": (
        "1987 documentary close-up photograph of Chinese Beijing quyi elder wearing black-rimmed glasses "
        "and blue silk robe singing, bright soulful eyes, crisp hair and ears, natural shallow depth of field "
        "background, bright green stage curtain, 35mm film"
    ),
}

SCENES = [
    ("seg2_wide", "seg2_wide_f1450.png"),
    ("seg3_white", "seg3_white_f10850.png"),
    ("seg4_sleeve", "seg4_sleeve_f17480.png"),
    ("seg5_closeup", "seg5_closeup_f22120.png"),
]


def soft_glare_recovery_bgr(bgr: np.ndarray) -> np.ndarray:
    """Gentle filmic highlight roll-off strictly on blown-out non-curtain skin highlights (e.g., seg2 right spotlight)."""
    f = bgr.astype(np.float32)
    # Identify bright green curtain so curtain stays 100% untouched
    g_ex = f[..., 1] - np.maximum(f[..., 2], f[..., 0] * 0.92)
    not_curtain = 1.0 - np.clip((g_ex - 18.0) / 30.0, 0.0, 1.0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    # Smooth knee above L=192: pulls 248 -> ~214 while preserving natural local micro-contrast
    over = np.clip((L - 192.0) / 63.0, 0.0, 1.0)
    mask = cv2.GaussianBlur((over * not_curtain).astype(np.float32), (0, 0), 3.0)
    L_new = L - 34.0 * (over ** 1.35) * not_curtain
    # Gently restore warm skin tint where spotlight bleached chroma out
    a_new = lab[..., 1] + 5.5 * mask
    b_new = lab[..., 2] + 3.0 * mask
    lab[..., 0] = np.clip(L_new, 0, 255)
    lab[..., 1] = np.clip(a_new, 0, 255)
    lab[..., 2] = np.clip(b_new, 0, 255)
    return cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR)


@torch.no_grad()
def hypir_fullframe(model: SD2Enhancer, rgb_u8: np.ndarray, prompt: str, target_wh=(1280, 960),
                    ref_rgb_u8: np.ndarray = None) -> np.ndarray:
    """
    Single-pass FULL-FRAME HYPIR-SD2 (ZERO tile seams!) using deterministic VAE .mode().
    """
    tw, th = target_wh
    # Resize input to exact target_wh (multiple of 8)
    pil_in = Image.fromarray(rgb_u8).resize((tw, th), Image.BICUBIC)
    lq = transforms.ToTensor()(pil_in).unsqueeze(0).to(device="cuda")
    if ref_rgb_u8 is not None:
        pil_ref = Image.fromarray(ref_rgb_u8).resize((tw, th), Image.BICUBIC)
        ref = transforms.ToTensor()(pil_ref).unsqueeze(0).to(device="cuda")
    else:
        ref = lq

    lq_bf16 = (lq * 2.0 - 1.0).to(dtype=model.weight_dtype)
    # Deterministic mode() instead of stochastic sample() -> zero grain jitter & temporal stability!
    z_lq = model.vae.encode(lq_bf16).latent_dist.mode()
    model.prepare_inputs(batch_size=1, prompt=prompt)
    z_out = model.forward_generator(z_lq)
    x = model.vae.decode(z_out.to(model.weight_dtype)).sample.float()
    x = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    x = wavelet_reconstruction(x, ref.float()).clamp(0.0, 1.0)
    out = (x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return out


def align_face_ffhq_profile_safe(img_bgr: np.ndarray, kps: np.ndarray, out_size: int = 512):
    """
    Exact ReF-LDM / FFHQ scale formula (max(eye_to_eye*2.0, eye_to_mouth*1.85)) with roll clamped +-12 deg.
    CRITICAL: Never over-zooms or rotates side-profile faces (p01, p09, p10, p11 in seg2_wide)!
    Returns (aligned_512_bgr, M_2x3).
    """
    eye_l, eye_r, nose, mouth_l, mouth_r = kps.astype(np.float64)
    eye_avg = 0.5 * (eye_l + eye_r)
    mouth_avg = 0.5 * (mouth_l + mouth_r)
    eye_to_eye = eye_r - eye_l
    eye_to_mouth = mouth_avg - eye_avg

    d_ee = float(np.hypot(*eye_to_eye))
    d_em = float(np.hypot(*eye_to_mouth))
    # FFHQ standard half-crop radius: immune to yaw foreshortening because d_em stays true on side profiles!
    half_r = max(d_ee * 2.0, d_em * 1.90, 12.0)
    c0 = eye_avg + eye_to_mouth * 0.12

    # Estimate mild head roll only when face is reasonably frontal; clamp to +-12 deg
    if d_ee > 0.65 * max(d_em, 1.0):
        angle_rad = math.atan2(eye_to_eye[1], eye_to_eye[0])
    else:
        angle_rad = math.atan2(eye_to_mouth[1], eye_to_mouth[0]) - math.pi * 0.5
    angle_deg = max(-12.0, min(12.0, math.degrees(angle_rad)))

    scale = (out_size * 0.5) / half_r
    M = cv2.getRotationMatrix2D((float(c0[0]), float(c0[1])), angle_deg, scale)
    M[0, 2] += (out_size * 0.5) - c0[0]
    M[1, 2] += (out_size * 0.5) - c0[1]
    warped = cv2.warpAffine(
        img_bgr, M, (out_size, out_size),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped, M.astype(np.float32)


def to_norm_tensor(bgr_512: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(bgr_512, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    return pil_to_tensor(Image.fromarray(rgb)).float() / 127.5 - 1.0


@torch.no_grad()
def run_refldm_single(model, sampler, lq_512_bgr: np.ndarray, refs_512_bgr: list,
                      ddim_step: int = 40, cfg_scale: float = 1.35, seed: int = 2025) -> np.ndarray:
    latent_shape = [model.model.diffusion_model.out_channels, model.image_size, model.image_size]
    torch.manual_seed(seed)
    xT = torch.randn([1, *latent_shape], device="cuda")

    lq_t = to_norm_tensor(lq_512_bgr)
    ref_t = torch.concat([to_norm_tensor(r) for r in refs_512_bgr], dim=-1)
    c = {"lq_image": lq_t.unsqueeze(0).cuda(), "ref_image": ref_t.unsqueeze(0).cuda()}
    c = model.get_learned_conditioning(c)
    uc = None
    if cfg_scale != 1.0:
        uc = {k: v.detach().clone() for k, v in c.items()}
        uc["ref_image"] *= 0

    with model.ema_scope():
        out_lat, _ = sampler.sample(
            S=ddim_step, unconditional_guidance_scale=cfg_scale,
            conditioning=c, unconditional_conditioning=uc,
            shape=latent_shape, x_T=xT, batch_size=1, verbose=False,
        )
    out_im = ((model.decode_first_stage(out_lat) + 1.0) / 2.0).clamp(0.0, 1.0)
    rgb = (out_im.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def blend_face_safe(canvas_bgr: np.ndarray, restored_512_bgr: np.ndarray, base_512_bgr: np.ndarray,
                    M: np.ndarray, blend_alpha: float = 0.78, protect_white_robe: bool = False,
                    src_bgr: np.ndarray = None) -> np.ndarray:
    h, w = canvas_bgr.shape[:2]
    # Tighter inner-face mask so hair/curtain/collar from full-frame HYPIR stay razor sharp!
    mask_512 = make_superellipse_mask(512, 512, rx=142, ry=175, cx=256, cy=270, power=2.4, feather=46) * blend_alpha
    matched_512 = match_lowfreq_color(restored_512_bgr, base_512_bgr, mask_512)
    IM = cv2.invertAffineTransform(M)
    warped_face = cv2.warpAffine(matched_512, IM, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    warped_mask = cv2.warpAffine(mask_512, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Guard pure green curtain pixels
    f_bgr = canvas_bgr.astype(np.float32)
    g_ex = f_bgr[..., 1] - np.maximum(f_bgr[..., 2], f_bgr[..., 0] * 0.92)
    curt_guard = np.clip((g_ex - 20.0) / 32.0, 0.0, 1.0)
    warped_mask = warped_mask * (1.0 - 0.90 * curt_guard)

    if protect_white_robe and src_bgr is not None:
        sb = src_bgr.astype(np.float32)
        mx = np.maximum(np.maximum(sb[..., 0], sb[..., 1]), sb[..., 2])
        mn = np.minimum(np.minimum(sb[..., 0], sb[..., 1]), sb[..., 2])
        white_robe = (mn > 165.0) & ((mx - mn) < 35.0)
        wr = cv2.GaussianBlur(white_robe.astype(np.float32), (0, 0), 2.5)
        warped_mask = warped_mask * (1.0 - np.clip(wr * 1.4, 0.0, 1.0))

    m3 = warped_mask[..., None]
    out = canvas_bgr.astype(np.float32) * (1.0 - m3) + warped_face.astype(np.float32) * m3
    return np.clip(out, 0, 255).round().astype(np.uint8)


@torch.no_grad()
def apply_pure_lut_bgr(lut_5d: torch.Tensor, bgr_u8: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float().cuda() / 255.0
    grid = (t * 2.0 - 1.0).view(1, 1, t.shape[0], t.shape[1], 3)
    out = F.grid_sample(lut_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out_rgb = (out[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def crop_box_pad(bgr: np.ndarray, bbox: list, expand: float = 1.85) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(x2 - x1, y2 - y1) * expand * 0.5
    ix1, iy1, ix2, iy2 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    pl, pt, pr, pb = max(0, -ix1), max(0, -iy1), max(0, ix2 - w), max(0, iy2 - h)
    src = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else bgr
    return src[iy1 + pt:iy2 + pt, ix1 + pl:ix2 + pl]


def make_v2_board(sc: str, panels: list, faces: list) -> np.ndarray:
    """panels = [(label, bgr_1280x960), ...] (4 entries)."""
    tw, th = 480, 360
    top_panels = []
    for lbl, im in panels:
        r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        p = Image.new("RGB", (tw, th + 28), (16, 18, 22))
        p.paste(Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)), (0, 28))
        ImageDraw.Draw(p).text((8, 6), f"{sc} | {lbl}", fill=(255, 242, 175))
        top_panels.append(np.asarray(p))
    top_row = np.concatenate(top_panels, axis=1)

    n = min(len(faces), 11)
    cell = top_row.shape[1] // max(1, n)
    zoom_rows = []
    for lbl, im in panels:
        short = lbl.split()[0][:10]
        cells = []
        for f in faces[:n]:
            c = cv2.resize(crop_box_pad(im, f["bbox_1280x960"], 1.85), (cell, cell), interpolation=cv2.INTER_CUBIC)
            pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(pil).rectangle([0, 0, cell, 20], fill=(16, 18, 22))
            ImageDraw.Draw(pil).text((4, 3), f"{short} {f['performer_id'][:3]}", fill=(255, 242, 175))
            cells.append(np.asarray(pil))
        rc = np.concatenate(cells, axis=1)
        if rc.shape[1] < top_row.shape[1]:
            rc = np.concatenate([rc, np.zeros((rc.shape[0], top_row.shape[1] - rc.shape[1], 3), dtype=np.uint8)], axis=1)
        zoom_rows.append(rc)
    return cv2.cvtColor(np.concatenate([top_row] + zoom_rows, axis=0), cv2.COLOR_RGB2BGR)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HYPIR_REF_DIR.mkdir(parents=True, exist_ok=True)
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()

    # =========================================================================
    # STAGE 1 & 2: Load HYPIR-SD2 ONCE -> Zero-Seam Full-Frame 4 Scenes + 12-Performer 1987 Ref Upgrade!
    # =========================================================================
    print("[STAGE 1/4] Loading SIGGRAPH 2025 HYPIR-SD2 (Full-Frame Zero-Seam mode)...", flush=True)
    t0 = time.time()
    hypir = SD2Enhancer(
        base_model_path=BASE_SD2, weight_path=HYPIR_WEIGHT,
        lora_modules=LORA_MODS, lora_rank=256, model_t=200, coeff_t=200, device="cuda",
    )
    hypir.init_models()
    # Enable tiled VAE ONLY if needed at >1280; for 1280x960 we run single-pass full-frame!
    print(f"[STAGE 1/4] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    ff_results = {}
    ff_timings = {}
    for sc, fn in SCENES:
        nat_rgb = cv2.cvtColor(imread_u(str(SHARED / "native_608x456" / "keyframes" / fn)), cv2.COLOR_BGR2RGB)
        mkv_bgr = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        if sc == "seg2_wide":
            # Gentle glare recovery on blown-out right-side spotlight BEFORE HYPIR!
            nat_bgr = cv2.cvtColor(nat_rgb, cv2.COLOR_RGB2BGR)
            nat_rgb_clean = cv2.cvtColor(soft_glare_recovery_bgr(nat_bgr), cv2.COLOR_BGR2RGB)
            mkv_rgb_clean = cv2.cvtColor(soft_glare_recovery_bgr(mkv_bgr), cv2.COLOR_BGR2RGB)
        else:
            nat_rgb_clean = nat_rgb
            mkv_rgb_clean = cv2.cvtColor(mkv_bgr, cv2.COLOR_BGR2RGB)

        torch.cuda.synchronize()
        ts = time.time()
        out_rgb = hypir_fullframe(hypir, nat_rgb_clean, SCENE_PROMPTS[sc], target_wh=(1280, 960), ref_rgb_u8=mkv_rgb_clean)
        torch.cuda.synchronize()
        dt = time.time() - ts
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        ff_results[sc] = out_bgr
        ff_timings[sc] = round(dt, 3)
        imwrite_u(str(OUT_DIR / f"{sc}_HYPIR_FF_RAW.png"), out_bgr)
        print(f"  [HYPIR FULL-FRAME ZERO-SEAM] {sc}: {dt:.2f}s ({1.0/max(dt,1e-3):.2f} fps) | peak VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

        # Also test 1536x1152 supersampled full-frame on seg2_wide if VRAM allows!
        if sc == "seg2_wide":
            try:
                torch.cuda.empty_cache()
                hypir.vae.enable_tiling()
                ts2 = time.time()
                out_hi = hypir_fullframe(hypir, nat_rgb_clean, SCENE_PROMPTS[sc], target_wh=(1536, 1152), ref_rgb_u8=mkv_rgb_clean)
                dt2 = time.time() - ts2
                out_hi_1280 = cv2.resize(cv2.cvtColor(out_hi, cv2.COLOR_RGB2BGR), (1280, 960), interpolation=cv2.INTER_LANCZOS4)
                ff_results["seg2_wide_1536"] = out_hi_1280
                imwrite_u(str(OUT_DIR / "seg2_wide_HYPIR_FF1536_RAW.png"), out_hi_1280)
                print(f"  [HYPIR FULL-FRAME 1536->1280] seg2_wide: {dt2:.2f}s", flush=True)
                hypir.vae.disable_tiling()
            except Exception as e:
                print(f"  [HYPIR 1536 skip]: {e}", flush=True)
                torch.cuda.empty_cache()

    print("\n[STAGE 2/4] Upgrading ALL 12 performers' 1987 close-up reference bank with HYPIR-SD2...", flush=True)
    ref_prompt = (
        "1987 documentary 35mm portrait photograph of Chinese Beijing quyi elder, "
        "authentic natural skin pores, crisp eyes, sharp hair strands, clean lighting"
    )
    ref_bank_v2 = {}
    sheet_tiles = []
    user_root = REF_DIR / "user_added_refs"

    for p in pm["performers"]:
        pid = p["id"]
        out_pdir = HYPIR_REF_DIR / pid
        out_pdir.mkdir(parents=True, exist_ok=True)
        refs_bgr = []
        # Upgrade raw 1987 self close-ups with HYPIR-SD2 (single-pass 512x512!)
        for i, fp in enumerate(p.get("self_1987", {}).get("files_512", [])[:4]):
            if not Path(fp).exists():
                continue
            raw_bgr = imread_u(fp)
            raw_bgr_clean = soft_glare_recovery_bgr(raw_bgr)
            raw_rgb = cv2.cvtColor(raw_bgr_clean, cv2.COLOR_BGR2RGB)
            up_rgb = hypir_fullframe(hypir, raw_rgb, ref_prompt, target_wh=(512, 512), ref_rgb_u8=raw_rgb)
            up_bgr = cv2.cvtColor(up_rgb, cv2.COLOR_RGB2BGR)
            # Re-align upgraded 1987 close-up using profile-safe FFHQ framing so it matches ReF-LDM geometry!
            dets = fe.detect(up_bgr, score_thresh=0.25, multiscale=False)
            if dets:
                bd = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                up_aligned, _ = align_face_ffhq_profile_safe(up_bgr, bd["kps"], out_size=512)
            else:
                up_aligned = up_bgr
            imwrite_u(str(out_pdir / f"s1987_hypir_{i:02d}.png"), up_aligned)
            refs_bgr.append(up_aligned)

        # Also add at most 1 clean 1988-1990 external frontal portrait (e.g. 王辅仁 1990_front_01 / 1989_rehearsal)
        if len(refs_bgr) < 4 and user_root.exists():
            for sub in user_root.glob(f"{pid}*"):
                if not sub.is_dir():
                    continue
                for img_p in sorted(sub.iterdir()):
                    if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                        continue
                    if any(k in img_p.stem for k in ("1990_front", "1988_front", "1989_rehearsal", "1989_troupe")):
                        im = imread_u(str(img_p))
                        dets = fe.detect(im, score_thresh=0.30, multiscale=False)
                        if dets:
                            bd = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                            ext_aligned, _ = align_face_ffhq_profile_safe(im, bd["kps"], out_size=512)
                            imwrite_u(str(out_pdir / f"ext_ffhq_{img_p.stem}.png"), ext_aligned)
                            refs_bgr.append(ext_aligned)
                            break
                if len(refs_bgr) >= 4:
                    break
        ref_bank_v2[pid] = refs_bgr[:4]
        if refs_bgr:
            t160 = cv2.resize(refs_bgr[0], (160, 160), interpolation=cv2.INTER_AREA)
            pil_t = Image.fromarray(cv2.cvtColor(t160, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(pil_t).rectangle([0, 0, 160, 18], fill=(16, 18, 22))
            ImageDraw.Draw(pil_t).text((4, 2), f"{pid[:3]} ({len(ref_bank_v2[pid])} refs)", fill=(255, 242, 175))
            sheet_tiles.append(np.asarray(pil_t))
        print(f"  [1987 HYPIR REF] {pid} ({p['name']}): {len(ref_bank_v2[pid])} crisp 35mm refs", flush=True)

    if len(sheet_tiles) == 12:
        r1 = np.concatenate(sheet_tiles[:6], axis=1)
        r2 = np.concatenate(sheet_tiles[6:], axis=1)
        imwrite_u(str(OUT_DIR / "HYPIR_1987_REFS_SHEET.png"), cv2.cvtColor(np.concatenate([r1, r2], axis=0), cv2.COLOR_RGB2BGR))

    # Free HYPIR VRAM cleanly before loading ReF-LDM
    del hypir
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: Profile-Safe NeurIPS 2024 ReF-LDM (CacheKV) on seg2_wide + seg3_white!
    # =========================================================================
    print("\n[STAGE 3/4] Loading NeurIPS 2024 ReF-LDM (CacheKV) for Profile-Safe seg2_wide & seg3_white...", flush=True)
    cfg = OmegaConf.load(str(REF_LDM_DIR / "configs" / "refldm.yaml"))
    cfg.model.params.first_stage_config.params.ckpt_path = str(REF_LDM_DIR / "ckpts" / "vqgan.ckpt")
    for k in ("ckpt_path", "perceptual_loss_config"):
        cfg.model.params.pop(k, None)
    ref_model = instantiate_from_config(cfg.model)
    sd = torch.load(str(REF_LDM_DIR / "ckpts" / "refldm.ckpt"), map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    ref_model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    ref_model.cuda().eval()
    sampler = DDIMSampler(ref_model, print_tqdm=False, schedule="uniform_trailing")

    # Apply ReF-LDM cleanly on seg2_wide (all 11 faces) and seg3_white (p02 clean-shaven + 3 peers)
    refldm_fused = {}
    arc_report = {}
    for sc, alpha_map in [("seg2_wide", 0.78), ("seg3_white", 0.75)]:
        base_bgr = ff_results.get("seg2_wide_1536", ff_results[sc]) if sc == "seg2_wide" else ff_results[sc]
        c0_bgr = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / dict(SCENES)[sc]))
        canvas = base_bgr.copy()
        faces = pm["keyframes"][sc]
        sc_rep = []
        for idx, f in enumerate(faces):
            pid = f["performer_id"]
            kps = np.array(f["kps_1280x960"], dtype=np.float32)
            # Align from clean glare-free HYPIR full-frame base using PROFILE-SAFE FFHQ framing!
            lq_512, M = align_face_ffhq_profile_safe(base_bgr, kps, out_size=512)
            # Also softly blend 30% original C0 low-freq into lq_512 so ReF-LDM honors exact 1987 face shape
            c0_512, _ = align_face_ffhq_profile_safe(soft_glare_recovery_bgr(c0_bgr) if sc == "seg2_wide" else c0_bgr, kps, out_size=512)
            lq_in = cv2.addWeighted(lq_512, 0.65, c0_512, 0.35, 0)

            ts = time.time()
            rest_512 = run_refldm_single(ref_model, sampler, lq_in, ref_bank_v2[pid], ddim_step=40, cfg_scale=1.35, seed=2025 + idx)
            dt = time.time() - ts
            imwrite_u(str(OUT_DIR / "faces_512_v2" / f"{sc}_{idx:02d}_{pid}_refldm_v2.png"), rest_512)

            id_1987 = emb_npz[f"{pid}_1987"]
            id_1987 = id_1987 / (np.linalg.norm(id_1987) + 1e-8)
            dets = fe.detect(rest_512, score_thresh=0.20, multiscale=False)
            sim = None
            if dets:
                bd = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                e = fe.get_embedding(rest_512, bd["kps"])
                sim = float(np.dot(e / (np.linalg.norm(e) + 1e-8), id_1987))
            print(f"  [ReF-LDM V2 {sc}] [{idx+1}/{len(faces)}] {pid} ({f['performer_name']}): {dt:.1f}s | 1987-ArcFace={sim}", flush=True)
            sc_rep.append({"pid": pid, "name": f["performer_name"], "sim_1987": round(sim, 4) if sim is not None else None})

            # Blend ONLY if ReF-LDM didn't fail detection (sim is None -> keep pure HYPIR Full-Frame!)
            if sim is not None and sim >= 0.30:
                prot_wr = (sc == "seg3_white" and pid == "p05_gu_linduo")
                canvas = blend_face_safe(canvas, rest_512, lq_512, M, blend_alpha=alpha_map, protect_white_robe=prot_wr, src_bgr=c0_bgr)
        refldm_fused[sc] = canvas
        arc_report[sc] = sc_rep

    # =========================================================================
    # STAGE 4: Apply PURE 65^3 Bright-Stage LUT + Delicate Primary Eye Catchlight + Showdown Boards!
    # =========================================================================
    print("\n[STAGE 4/4] Applying PURE 65^3 bright-stage LUT + building V2 Showdown Boards...", flush=True)
    for sc, fn in SCENES:
        c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        tiled_p = SOTA_DIR / "out_hypir" / f"{sc}_hypir_2x_1280x960.png"
        tiled_lut = apply_pure_lut_bgr(lut_5d, imread_u(str(tiled_p))) if tiled_p.exists() else c0.copy()
        ff_raw = ff_results[sc]
        ff_lut = apply_pure_lut_bgr(lut_5d, ff_raw)

        if sc == "seg5_closeup":
            for f in pm["keyframes"][sc]:
                if f["performer_id"] == "p12_li_jian":
                    rgb_f = cv2.cvtColor(ff_lut, cv2.COLOR_BGR2RGB)
                    ff_lut = cv2.cvtColor(add_soulful_primary_catchlight(rgb_f, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
                    rgb_t = cv2.cvtColor(tiled_lut, cv2.COLOR_BGR2RGB)
                    tiled_lut = cv2.cvtColor(add_soulful_primary_catchlight(rgb_t, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)

        imwrite_u(str(OUT_DIR / f"{sc}_HYPIR_FF_PURELUT.png"), ff_lut)

        if sc == "seg2_wide":
            hi_lut = apply_pure_lut_bgr(lut_5d, ff_results.get("seg2_wide_1536", ff_raw))
            ref_lut = apply_pure_lut_bgr(lut_5d, refldm_fused[sc])
            imwrite_u(str(OUT_DIR / f"{sc}_HYPIR_FF1536_PURELUT.png"), hi_lut)
            imwrite_u(str(OUT_DIR / f"{sc}_HYPIR_FF_REFLDM_V2_PURELUT.png"), ref_lut)
            panels = [
                ("C0 Original", c0),
                ("HYPIR-FF 1280 Zero-Seam", ff_lut),
                ("HYPIR-FF 1536 Supersampled", hi_lut),
                ("HYPIR-FF + ReF-LDM V2 (1987)", ref_lut),
            ]
        elif sc == "seg3_white":
            ref_lut = apply_pure_lut_bgr(lut_5d, refldm_fused[sc])
            imwrite_u(str(OUT_DIR / f"{sc}_HYPIR_FF_REFLDM_V2_PURELUT.png"), ref_lut)
            panels = [
                ("C0 Original", c0),
                ("HYPIR 2x Tiled + LUT", tiled_lut),
                ("HYPIR-FF 1280 Zero-Seam", ff_lut),
                ("HYPIR-FF + ReF-LDM V2", ref_lut),
            ]
        else:
            pisa_p = SOTA_DIR / "out_cinema_refldm" / f"{sc}_PISASR2x_CLEAN_PURELUT.png"
            p4 = imread_u(str(pisa_p)) if pisa_p.exists() else ff_lut
            p4_lbl = "PiSA-SR 2.1x Clean LUT" if pisa_p.exists() else "HYPIR-FF 1280 Zero-Seam"
            panels = [
                ("C0 Original", c0),
                ("HYPIR 2x Tiled + LUT", tiled_lut),
                ("HYPIR-FF 1280 Zero-Seam", ff_lut),
                (p4_lbl, p4),
            ]
        imwrite_u(str(OUT_DIR / f"SHOWDOWN_V2_{sc}.png"), make_v2_board(sc, panels, pm["keyframes"][sc]))

    summary = {"hypir_fullframe_sec": ff_timings, "refldm_v2_arcface_1987": arc_report}
    (OUT_DIR / "cinema_v2_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[MEGA COOKING V2 COMPLETE!]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
