"""
NeurIPS 2024 ReF-LDM (CacheKV Multi-Reference Face Restoration Transformer) + Cinema Fusion Showdown!
  - ZERO 2022 SD1.5 text-to-image stranger re-painting!
  - Purpose-built multi-reference LQ->HQ restoration Transformer trained with ArcFace identity loss on 1x-32x blur!
  - STRICTLY prioritizes THIS VIDEO'S OWN 1987 close-up aligned faces (self_1987_hd_512) as primary CacheKV refs,
    plus at most 1 clean 1987-1990 external portrait!
  - Fuses onto BOTH SeedVR2-3B FP8 and HYPIR-SD2 4x cinema bases + PURE 65^3 bright-stage LUT (ZERO warp-sharp edge halos!).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import pil_to_tensor

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
SOTA_DIR = ROOT / "cinema_sota"
REF_LDM_DIR = SOTA_DIR / "ref-ldm"
REF_DIR = ROOT / "_performer_refs"
SHARED = ROOT / "_shared_inputs"
SEEDVR2_DIR = Path(r"E:\~Video\_zerg_t2_io\out_seedvr2")
HYPIR_DIR = SOTA_DIR / "out_hypir"
PISA_V1 = ROOT / "team6_pisasr_diff" / "keyframes"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"
OUT_DIR = SOTA_DIR / "out_cinema_refldm"

sys.path.insert(0, str(REF_LDM_DIR))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
sys.path.insert(0, str(ROOT / "team6_pisasr_diff"))

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from face_engine import (
    FaceEngine, align_face, imread_u, imwrite_u,
    make_superellipse_mask, match_lowfreq_color,
)
from cinema_optics_gpu import load_cube_lut_torch
from run_pisasr_v2_polish import add_soulful_primary_catchlight


def to_norm_tensor(bgr_512: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(bgr_512, (512, 512), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    t = pil_to_tensor(Image.fromarray(rgb)).float() / 127.5 - 1.0
    return t


def recover_glare_bgr(bgr_512: np.ndarray) -> np.ndarray:
    f = bgr_512.astype(np.float32) / 255.0
    hi = np.clip((f - 0.65) / 0.35, 0.0, 1.0)
    f = np.power(np.clip(f - 0.22 * (hi ** 1.4), 0.0, 1.0), 1.15)
    lab = cv2.cvtColor((f * 255.0).round().astype(np.uint8), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gather_ref_paths_1987_first(pm: dict, fe: FaceEngine) -> dict:
    """
    Build up to 4 clean FFHQ-512 aligned references per performer:
      - Slots 0..3: THIS VIDEO'S OWN 1987 HD self-references (self_1987_hd_512) — exact 1987 age/lighting/hair!
      - Plus at most 1 clean 1987-1990 external portrait (aligned 512x512) if performer has <= 3 self-refs!
    """
    user_root = REF_DIR / "user_added_refs"
    out = {}
    for p in pm["performers"]:
        pid = p["id"]
        refs_bgr = []
        # 1) Primary: ALL 1987 HD self-refs from THIS video (up to 4!)
        for fp in p.get("self_1987", {}).get("files_hd_512", [])[:4]:
            if Path(fp).exists():
                refs_bgr.append(imread_u(fp))
        if not refs_bgr:
            for fp in p.get("self_1987", {}).get("files_512", [])[:4]:
                if Path(fp).exists():
                    refs_bgr.append(imread_u(fp))

        # 2) Optional secondary (at most 1 clean 1987-1991 high-res external aligned portrait!)
        if len(refs_bgr) < 4 and user_root.exists():
            best_ext = None
            for sub in user_root.glob(f"{pid}*"):
                if not sub.is_dir():
                    continue
                for img_p in sorted(sub.iterdir()):
                    if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                        continue
                    if any(k in img_p.stem for k in ("1988_front", "1990_front", "1989_rehearsal", "1989_troupe")):
                        im = imread_u(str(img_p))
                        if im.shape[0] == 512 and im.shape[1] == 512:
                            best_ext = im
                            break
                        faces = fe.detect(im, score_thresh=0.35, multiscale=False)
                        if faces:
                            bf = max(faces, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                            best_ext, _ = align_face(im, bf["kps"], out_size=512)
                            break
            if best_ext is not None:
                refs_bgr.append(best_ext)
        out[pid] = refs_bgr[:4]
        print(f"  [REF-LDM BANK] {pid} ({p['name']}): {len(out[pid])} aligned 512x512 refs (1987-first)", flush=True)
    return out


@torch.no_grad()
def run_refldm_single(model, sampler, lq_512_bgr: np.ndarray, refs_512_bgr: list,
                      ddim_step: int = 50, cfg_scale: float = 1.5, seed: int = 2024) -> np.ndarray:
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


def blend_refldm_face(canvas_bgr: np.ndarray, restored_512_bgr: np.ndarray, orig_512_bgr: np.ndarray,
                      M: np.ndarray, blend_alpha: float = 0.88, protect_sleeve: bool = False,
                      protect_white_robe: bool = False,
                      src_bgr: np.ndarray = None, bbox: list = None) -> np.ndarray:
    """Seamless color-locked, edge-clean superellipse fusion back onto cinema base (zero cutout seams!)."""
    h, w = canvas_bgr.shape[:2]
    mask_512 = make_superellipse_mask(512, 512, rx=185, ry=212, cx=256, cy=266, power=2.6, feather=44) * blend_alpha
    matched_512 = match_lowfreq_color(restored_512_bgr, orig_512_bgr, mask_512)
    IM = cv2.invertAffineTransform(M)
    warped_face = cv2.warpAffine(matched_512, IM, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    warped_mask = cv2.warpAffine(mask_512, IM, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Guard pure green curtain pixels outside face so curtain luminance never shifts
    f_bgr = canvas_bgr.astype(np.float32)
    g_ex = f_bgr[..., 1] - np.maximum(f_bgr[..., 2], f_bgr[..., 0] * 0.92)
    curt_guard = np.clip((g_ex - 24.0) / 36.0, 0.0, 1.0)
    warped_mask = warped_mask * (1.0 - 0.80 * curt_guard)

    # Protect waving dark navy sleeve over 谷麟铎's lower face in seg4_sleeve
    if protect_sleeve and src_bgr is not None and bbox is not None:
        sb = src_bgr.astype(np.float32)
        fcy = 0.5 * (bbox[1] + bbox[3])
        yy = np.arange(h, dtype=np.float32)[:, None]
        dark_navy = (sb[..., 0] > sb[..., 2] + 5.0) & (sb[..., 2] < 115.0) & (yy > fcy + (bbox[3] - bbox[1]) * 0.02)
        slv = cv2.GaussianBlur(dark_navy.astype(np.float32), (0, 0), 3.0)
        warped_mask = warped_mask * (1.0 - np.clip(slv * 1.4, 0.0, 1.0))

    # Protect foreground bright white silk robe over 谷麟铎's left cheek/chin in seg3_white
    if protect_white_robe and src_bgr is not None and bbox is not None:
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


def crop_box_pad(bgr: np.ndarray, bbox: list, expand: float = 1.75) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(x2 - x1, y2 - y1) * expand * 0.5
    ix1, iy1, ix2, iy2 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    pl, pt, pr, pb = max(0, -ix1), max(0, -iy1), max(0, ix2 - w), max(0, iy2 - h)
    src = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else bgr
    return src[iy1 + pt:iy2 + pt, ix1 + pl:ix2 + pl]


def make_4way_board(sc: str, c0: np.ndarray, seedvr2: np.ndarray, hypir: np.ndarray, fused: np.ndarray, faces: list) -> np.ndarray:
    tw, th = 480, 360
    top_panels = []
    for lbl, im in [("C0 Original", c0), ("SeedVR2-3B FP8", seedvr2), ("HYPIR-SD2 2x + LUT", hypir), ("HYPIR2x + ReF-LDM + LUT", fused)]:
        r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        p = Image.new("RGB", (tw, th + 28), (16, 18, 22))
        p.paste(Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)), (0, 28))
        ImageDraw.Draw(p).text((8, 6), f"{sc} | {lbl}", fill=(255, 242, 175))
        top_panels.append(np.asarray(p))
    top_row = np.concatenate(top_panels, axis=1)

    n = min(len(faces), 11)
    cell = top_row.shape[1] // max(1, n)
    zoom_rows = []
    for rlbl, im in [("C0", c0), ("SeedVR2", seedvr2), ("HYPIR", hypir), ("ReF-LDM", fused)]:
        cells = []
        for f in faces[:n]:
            c = cv2.resize(crop_box_pad(im, f["bbox_1280x960"], 1.75), (cell, cell), interpolation=cv2.INTER_CUBIC)
            pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            ImageDraw.Draw(pil).rectangle([0, 0, cell, 20], fill=(16, 18, 22))
            ImageDraw.Draw(pil).text((4, 3), f"{rlbl} {f['performer_id'][:3]}", fill=(255, 242, 175))
            cells.append(np.asarray(pil))
        rc = np.concatenate(cells, axis=1)
        if rc.shape[1] < top_row.shape[1]:
            rc = np.concatenate([rc, np.zeros((rc.shape[0], top_row.shape[1] - rc.shape[1], 3), dtype=np.uint8)], axis=1)
        zoom_rows.append(rc)
    return cv2.cvtColor(np.concatenate([top_row] + zoom_rows, axis=0), cv2.COLOR_RGB2BGR)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    ref_bank = gather_ref_paths_1987_first(pm, fe)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()

    print("\n[1/3] Loading NeurIPS 2024 ReF-LDM (CacheKV Multi-Reference Face Restoration Transformer)...", flush=True)
    t0 = time.time()
    cfg = OmegaConf.load(str(REF_LDM_DIR / "configs" / "refldm.yaml"))
    cfg.model.params.first_stage_config.params.ckpt_path = str(REF_LDM_DIR / "ckpts" / "vqgan.ckpt")
    for k in ("ckpt_path", "perceptual_loss_config"):
        cfg.model.params.pop(k, None)
    model = instantiate_from_config(cfg.model)
    sd = torch.load(str(REF_LDM_DIR / "ckpts" / "refldm.ckpt"), map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    del sd
    gc.collect()
    model.cuda().eval()
    sampler = DDIMSampler(model, print_tqdm=False, schedule="uniform_trailing")
    print(f"[READY] ReF-LDM loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    scene_defs = [
        ("seg2_wide", "seg2_wide_f1450.png", 0.90),
        ("seg3_white", "seg3_white_f10850.png", 0.88),
        ("seg4_sleeve", "seg4_sleeve_f17480.png", 0.86),
        ("seg5_closeup", "seg5_closeup_f22120.png", 0.72),
    ]

    report = {}
    for sc, fn, alpha in scene_defs:
        print(f"\n=== [2/3] ReF-LDM + Cinema Fusion: {sc} ===", flush=True)
        c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        sv2_p = SEEDVR2_DIR / fn
        hyp4_p = HYPIR_DIR / f"{sc}_hypir_4x_1280x960.png"
        hyp2_p = HYPIR_DIR / f"{sc}_hypir_2x_1280x960.png"
        pisa_p = PISA_V1 / f"{sc}_pisasr_2x_1280_s10_1280x960.png"

        sv2 = imread_u(str(sv2_p)) if sv2_p.exists() else c0.copy()
        # Use HYPIR-SD2 2x (far cleaner global semantics & zero 4x tile hallucinations, 3.6s/f!) as cinema base
        hyp = imread_u(str(hyp2_p)) if hyp2_p.exists() else (imread_u(str(hyp4_p)) if hyp4_p.exists() else sv2.copy())
        hyp_pure_lut = apply_pure_lut_bgr(lut_5d, hyp)
        fused_hyp = hyp.copy()
        fused_sv2 = sv2.copy()

        faces = pm["keyframes"][sc]
        sc_rep = []
        for idx, f in enumerate(faces):
            pid = f["performer_id"]
            # In seg5_closeup, p08_pang_guisheng is an occluded out-of-focus bokeh background head behind 李吉安's ear;
            # keep authentic shallow depth-of-field bokeh (no unnatural sharp pasting over foreground ear!).
            if sc == "seg5_closeup" and pid == "p08_pang_guisheng":
                print(f"  [{idx+1}/{len(faces)}] {pid} ({f['performer_name']}): SKIPPED (bokeh background behind foreground elder)", flush=True)
                continue
            kps = np.array(f["kps_1280x960"], dtype=np.float32)
            bbox = f["bbox_1280x960"]
            # Align cleanly from true 1987 source (NOT corrupted AI hallucinations!)
            lq_512, M = align_face(c0, kps, out_size=512)
            core_luma = float(lq_512[140:380, 140:380].mean())
            lq_in = recover_glare_bgr(lq_512) if (pid in ("p10_gao_yin", "p11_gao_jialan") or core_luma > 185.0) else lq_512

            ts = time.time()
            rest_512 = run_refldm_single(model, sampler, lq_in, ref_bank[pid], ddim_step=50, cfg_scale=1.5, seed=2024 + idx)
            dt = time.time() - ts
            imwrite_u(str(OUT_DIR / "faces_512" / f"{sc}_{idx:02d}_{pid}_refldm.png"), rest_512)

            # Verify 1987-Video ArcFace identity fidelity!
            id_1987 = emb_npz[f"{pid}_1987"]
            id_1987 = id_1987 / (np.linalg.norm(id_1987) + 1e-8)
            dets = fe.detect(rest_512, score_thresh=0.20, multiscale=False)
            sim = None
            if dets:
                bd = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                e = fe.get_embedding(rest_512, bd["kps"])
                sim = float(np.dot(e / (np.linalg.norm(e) + 1e-8), id_1987))
            print(f"  [{idx+1}/{len(faces)}] {pid} ({f['performer_name']}): {dt:.1f}s | 1987-ArcFace={sim}", flush=True)
            sc_rep.append({"pid": pid, "name": f["performer_name"], "sim_1987": round(sim, 4) if sim is not None else None})

            prot = (sc == "seg4_sleeve" and pid == "p05_gu_linduo")
            prot_wr = (sc == "seg3_white" and pid == "p05_gu_linduo")
            face_alpha = 0.65 if (sc == "seg5_closeup" and pid == "p07_liu_baoguang") else alpha
            fused_hyp = blend_refldm_face(fused_hyp, rest_512, lq_512, M, blend_alpha=face_alpha, protect_sleeve=prot, protect_white_robe=prot_wr, src_bgr=c0, bbox=bbox)
            fused_sv2 = blend_refldm_face(fused_sv2, rest_512, lq_512, M, blend_alpha=face_alpha, protect_sleeve=prot, protect_white_robe=prot_wr, src_bgr=c0, bbox=bbox)

        # Delicate foreground eye glint STRICTLY on primary foreground elder p12_li_jian ONLY (never sanxian player!)
        if sc == "seg5_closeup":
            for f in faces:
                if f["performer_id"] != "p12_li_jian":
                    continue
                rgb_h = cv2.cvtColor(fused_hyp, cv2.COLOR_BGR2RGB)
                fused_hyp = cv2.cvtColor(add_soulful_primary_catchlight(rgb_h, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
                rgb_s = cv2.cvtColor(fused_sv2, cv2.COLOR_BGR2RGB)
                fused_sv2 = cv2.cvtColor(add_soulful_primary_catchlight(rgb_s, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
                rgb_hl = cv2.cvtColor(hyp_pure_lut, cv2.COLOR_BGR2RGB)
                hyp_pure_lut = cv2.cvtColor(add_soulful_primary_catchlight(rgb_hl, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
                if pisa_p.exists():
                    pisa_clean = imread_u(str(pisa_p))
                    rgb_p = cv2.cvtColor(pisa_clean, cv2.COLOR_BGR2RGB)
                    pisa_clean = cv2.cvtColor(add_soulful_primary_catchlight(rgb_p, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
                    imwrite_u(str(OUT_DIR / f"{sc}_PISASR2x_CLEAN_PURELUT.png"), apply_pure_lut_bgr(lut_5d, pisa_clean))

        # Apply PURE 65^3 bright-stage LUT ONLY (dY=0, rosy vitality, ZERO warp-sharp edge halos!)
        fused_hyp_lut = apply_pure_lut_bgr(lut_5d, fused_hyp)
        fused_sv2_lut = apply_pure_lut_bgr(lut_5d, fused_sv2)
        imwrite_u(str(OUT_DIR / f"{sc}_HYPIR2x_PURELUT.png"), hyp_pure_lut)
        imwrite_u(str(OUT_DIR / f"{sc}_HYPIR2x_REFLDM_PURELUT.png"), fused_hyp_lut)
        imwrite_u(str(OUT_DIR / f"{sc}_SEEDVR2_REFLDM_PURELUT.png"), fused_sv2_lut)
        imwrite_u(str(OUT_DIR / f"SHOWDOWN_4WAY_{sc}.png"), make_4way_board(sc, c0, sv2, hyp_pure_lut, fused_hyp_lut, faces))
        report[sc] = sc_rep

    (OUT_DIR / "refldm_arcface_1987_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[3/3] ALL 2025 CINEMA SOTA (SeedVR2-3B + HYPIR-SD2 + ReF-LDM CacheKV) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
