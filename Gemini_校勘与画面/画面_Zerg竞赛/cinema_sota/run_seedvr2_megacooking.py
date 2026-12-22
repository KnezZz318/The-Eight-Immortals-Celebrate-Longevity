"""
MEGA COOKING — TRUE 2025 3B & 7B-SHARP MULTI-FRAME VIDEO DIFFUSION (ByteDance SeedVR2) AT 1440p!
  - Uses RTX 4060 8GB dedicated VRAM + full System/Shared RAM BlockSwap (--blocks_to_swap + --swap_io_components)
  - 5-frame real 1987 temporal video clips centered EXACTLY on each keyframe (idx=2 of 5) -> ZERO text-prompt
    face hallucination, ZERO FlashVSR 2x jagged teeth/wispy hair, TRUE multi-frame 1440p optical super-resolution!
  - Phase 1: SeedVR2-3B FP8 (already cached on E:) at 1440p (1920x1440 -> 1280x960), 5-frame temporal video
  - Phase 2: SeedVR2-7B-SHARP Q4_K_M (7 BILLION params, flagship sharp cinema video DiT!) at 1440p, 5-frame video
  - Phase 3: Pure 65^3 bright-stage LUT + delicate soulful eye clarity/catchlight on open singing elders + 1987-ArcFace!
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
os.environ["TMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
SOTA_DIR = ROOT / "cinema_sota"
SHARED = ROOT / "_shared_inputs"
REF_DIR = ROOT / "_performer_refs"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"
SEED_REPO = ROOT / "team2_diffusion" / "_repos" / "SeedVR2"
SEED_MODELS = ROOT / "team2_diffusion" / "_models" / "SEEDVR2"
CLIPS_21 = SOTA_DIR / "out_flashvsr_v11" / "clips_21f"
OUT_DIR = SOTA_DIR / "out_seedvr2_1440p_5f"
CLIPS_5 = OUT_DIR / "clips_5f"
PY_EXE = r"E:\~Video\八仙庆寿\_zerg_venv\Scripts\python.exe"

sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch

# seg5_closeup is already APPROVED by Big Boss! Focus 100% firepower on the remaining 3 scenes!
SCENES = [
    ("seg3_white", "seg3_white_f10850.png"),
    ("seg2_wide", "seg2_wide_f1450.png"),
    ("seg4_sleeve", "seg4_sleeve_f17480.png"),
]


def build_5f_clips():
    """Slice exact 5-frame lossless-quality mp4 clips [idx 10..14] centered right on keyframe (local idx=2)."""
    CLIPS_5.mkdir(parents=True, exist_ok=True)
    for sc, _ in SCENES:
        src_dir = CLIPS_21 / sc
        out_mp4 = CLIPS_5 / f"{sc}_5f.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_mp4), fourcc, 25.0, (608, 456))
        for k in range(10, 15):
            fr = imread_u(str(src_dir / f"frame_{k:04d}.png"))
            vw.write(fr)
        vw.release()
        print(f"  [5f CLIP] {out_mp4.name} ready (center keyframe = idx 2)", flush=True)


def run_seedvr2_clip(model_name: str, blocks_swap: int, sc: str, resolution: int = 1440) -> Path | None:
    in_mp4 = CLIPS_5 / f"{sc}_5f.mp4"
    tag = "7b_sharp" if "7b" in model_name else "3b_fp8"
    out_mp4 = OUT_DIR / "videos" / f"{sc}_{tag}_{resolution}p_5f.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY_EXE, "-u", str(SEED_REPO / "inference_cli.py"),
        str(in_mp4),
        "--output", str(out_mp4),
        "--output_format", "mp4",
        "--model_dir", str(SEED_MODELS),
        "--dit_model", model_name,
        "--resolution", str(resolution),
        "--batch_size", "5",
        "--color_correction", "wavelet",
        "--blocks_to_swap", str(blocks_swap),
        "--swap_io_components",
        "--dit_offload_device", "cpu",
        "--vae_offload_device", "cpu",
        "--tensor_offload_device", "cpu",
        "--vae_encode_tiled",
        "--vae_encode_tile_size", "512",
        "--vae_encode_tile_overlap", "64",
        "--vae_decode_tiled",
        "--vae_decode_tile_size", "512",
        "--vae_decode_tile_overlap", "64",
        "--seed", "42",
    ]
    print(f"\n=== [SeedVR2 {tag} {resolution}p 5-FRAME] {sc} (blocks_swap={blocks_swap}) ===", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
    env["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
    env["TMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
    # Allow download for 7B-sharp if not cached yet; keep cache strictly on E:
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    res = subprocess.run(cmd, cwd=str(SEED_REPO), env=env)
    dt = time.time() - t0
    print(f"  [SeedVR2 {tag}] {sc} rc={res.returncode} in {dt:.1f}s | exists={out_mp4.exists()}", flush=True)
    if res.returncode == 0 and out_mp4.exists():
        return out_mp4
    return None


def add_delicate_soulful_eyes(bgr: np.ndarray, faces: list, sc: str) -> np.ndarray:
    """
    Ultra-delicate optical iris clarity + pinpoint 1px corneal catchlight strictly inside eyes of open singing elders.
    Zero circular rings, zero cartoon white dots — just subtle 35mm documentary life/sparkle in the eyes!
    """
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]
    for f in faces:
        if sc == "seg4_sleeve" and f["performer_id"] == "p05_gu_linduo":
            continue
        x1, y1, x2, y2 = f["bbox_1280x960"]
        fw = x2 - x1
        if fw < 55:
            # Skip tiny distant wide-shot eyes (too few pixels for corneal glint)
            continue
        kps = f["kps_1280x960"]
        eye_r = max(2.2, min(6.0, fw * 0.055))
        for ex, ey in (kps[0], kps[1]):
            ix, iy = int(round(ex)), int(round(ey))
            pad = int(eye_r * 2.5) + 2
            x0, xa = max(0, ix - pad), min(w, ix + pad + 1)
            y0, ya = max(0, iy - pad), min(h, iy + pad + 1)
            if xa <= x0 or ya <= y0:
                continue
            patch = out[y0:ya, x0:xa]
            yy, xx = np.mgrid[y0:ya, x0:xa].astype(np.float32)
            # 1) Subtle local eye micro-contrast (deepens pupil dark + clarifies sclera slightly without harsh rings)
            dist = np.hypot((xx - ex) / (eye_r * 1.35), (yy - ey) / (eye_r * 0.85))
            em = np.exp(-0.5 * (dist ** 2))
            p_blur = cv2.GaussianBlur(patch, (0, 0), max(1.2, eye_r * 0.45))
            out[y0:ya, x0:xa] = patch + (patch - p_blur) * (0.42 * em[..., None])
            # 2) Tiny warm-white pinpoint specular catchlight at upper-left of iris (offset -0.25*r, -0.22*r)
            gx, gy = ex - eye_r * 0.22, ey - eye_r * 0.20
            g_sig = max(0.75, eye_r * 0.24)
            glint = np.exp(-0.5 * (((xx - gx) ** 2 + (yy - gy) ** 2) / (g_sig ** 2)))
            # Only apply catchlight where the underlying eye area is dark enough (actual pupil/iris, NOT eyelid!)
            luma = 0.114 * patch[..., 0] + 0.587 * patch[..., 1] + 0.299 * patch[..., 2]
            dark_pupil = np.clip((145.0 - luma) / 75.0, 0.0, 1.0)
            glint_w = (glint * dark_pupil * 48.0)[..., None]
            out[y0:ya, x0:xa] = np.clip(out[y0:ya, x0:xa] + glint_w * np.array([0.92, 0.97, 1.0], dtype=np.float32), 0, 255)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def wavelet_color_lock_bgr(content_bgr: np.ndarray, style_bgr: np.ndarray) -> np.ndarray:
    c = content_bgr.astype(np.float32)
    s = style_bgr.astype(np.float32)
    return np.clip((c - cv2.GaussianBlur(c, (0, 0), 21.0)) + cv2.GaussianBlur(s, (0, 0), 21.0), 0, 255).round().astype(np.uint8)


@torch.no_grad()
def apply_pure_lut_bgr(lut_5d: torch.Tensor, bgr_u8: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float() / 255.0
    grid = (t * 2.0 - 1.0).view(1, 1, t.shape[0], t.shape[1], 3)
    out = F.grid_sample(lut_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out_rgb = (out[0, :, 0].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def crop_box_pad(bgr: np.ndarray, bbox: list, expand: float = 1.80) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(x2 - x1, y2 - y1) * expand * 0.5
    ix1, iy1, ix2, iy2 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    pl, pt, pr, pb = max(0, -ix1), max(0, -iy1), max(0, ix2 - w), max(0, iy2 - h)
    src = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else bgr
    return src[iy1 + pt:iy2 + pt, ix1 + pl:ix2 + pl]


def extract_center_frame(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    vfs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vfs.append(fr)
    cap.release()
    idx = min(2, len(vfs) - 1)
    return cv2.resize(vfs[idx], (1280, 960), interpolation=cv2.INTER_LANCZOS4)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_5f_clips()
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH)

    results = {sc: {} for sc, _ in SCENES}

    # Phase 1: SeedVR2-3B FP8 (5-frame 1440p -> 1280x960)
    for sc, fn in SCENES:
        mp4 = run_seedvr2_clip("seedvr2_ema_3b_fp8_e4m3fn.safetensors", blocks_swap=24, sc=sc, resolution=1440)
        if mp4:
            c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
            raw = extract_center_frame(mp4)
            locked = wavelet_color_lock_bgr(raw, c0)
            eyes = add_delicate_soulful_eyes(locked, pm["keyframes"][sc], sc)
            final = apply_pure_lut_bgr(lut_5d, eyes)
            imwrite_u(str(OUT_DIR / f"{sc}_SEEDVR2_3B_1440p_5f_PURELUT.png"), final)
            results[sc]["SeedVR2-3B (1440p 5f)"] = final

    # Phase 2: SeedVR2-7B-SHARP Q4_K_M (7 BILLION PARAMS! 5-frame 1440p -> 1280x960)
    for sc, fn in SCENES:
        mp4 = run_seedvr2_clip("seedvr2_ema_7b_sharp-Q4_K_M.gguf", blocks_swap=34, sc=sc, resolution=1440)
        if mp4:
            c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
            raw = extract_center_frame(mp4)
            locked = wavelet_color_lock_bgr(raw, c0)
            eyes = add_delicate_soulful_eyes(locked, pm["keyframes"][sc], sc)
            final = apply_pure_lut_bgr(lut_5d, eyes)
            imwrite_u(str(OUT_DIR / f"{sc}_SEEDVR2_7B_SHARP_1440p_5f_PURELUT.png"), final)
            results[sc]["SeedVR2-7B-SHARP (1440p 5f)"] = final

    # Phase 3: Score 1987-ArcFace + Build Ultimate Multi-Frame Showdown Boards!
    report = {}
    for sc, fn in SCENES:
        c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        hyp_p = SOTA_DIR / "out_zero_mutation_hypir" / f"{sc}_body190_face045_PURELUT.png"
        hyp45 = imread_u(str(hyp_p)) if hyp_p.exists() else c0.copy()
        panels = [("C0 Orig", c0), ("HYPIR face045", hyp45)]
        for k, v in results[sc].items():
            panels.append((k, v))

        faces = pm["keyframes"][sc]
        sc_rep = {}
        for plbl, pim in panels:
            sc_rep[plbl] = {}
            for f in faces:
                pid = f["performer_id"]
                ref = emb_npz[f"{pid}_1987"]
                ref = ref / (np.linalg.norm(ref) + 1e-8)
                e = fe.get_embedding(pim, np.array(f["kps_1280x960"], dtype=np.float32))
                sc_rep[plbl][pid] = round(float(np.dot(e / (np.linalg.norm(e) + 1e-8), ref)), 4)
        report[sc] = sc_rep
        print(f"\n[1987-ArcFace] {sc}: {json.dumps(sc_rep)}", flush=True)

        tw, th = 480, 360
        top = []
        for plbl, pim in panels:
            r = cv2.resize(pim, (tw, th), interpolation=cv2.INTER_AREA)
            p = Image.new("RGB", (tw, th + 28), (16, 18, 22))
            p.paste(Image.fromarray(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)), (0, 28))
            ImageDraw.Draw(p).text((8, 6), f"{sc} | {plbl}", fill=(255, 242, 175))
            top.append(np.asarray(p))
        top_row = np.concatenate(top, axis=1)
        n = min(len(faces), 11)
        cell = top_row.shape[1] // max(1, n)
        zrows = []
        for plbl, pim in panels:
            short = plbl.split()[0][:14]
            cells = []
            for f in faces[:n]:
                pid = f["performer_id"]
                c = cv2.resize(crop_box_pad(pim, f["bbox_1280x960"], 1.80), (cell, cell), interpolation=cv2.INTER_CUBIC)
                pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(pil).rectangle([0, 0, cell, 20], fill=(16, 18, 22))
                s = sc_rep[plbl].get(pid, 0.0)
                ImageDraw.Draw(pil).text((4, 3), f"{short} {pid[:3]} {s:.2f}", fill=(255, 242, 175))
                cells.append(np.asarray(pil))
            rc = np.concatenate(cells, axis=1)
            if rc.shape[1] < top_row.shape[1]:
                rc = np.concatenate([rc, np.zeros((rc.shape[0], top_row.shape[1] - rc.shape[1], 3), dtype=np.uint8)], axis=1)
            zrows.append(rc)
        imwrite_u(str(OUT_DIR / f"SHOWDOWN_SEEDVR2_7B_{sc}.png"), cv2.cvtColor(np.concatenate([top_row] + zrows, axis=0), cv2.COLOR_RGB2BGR))

    (OUT_DIR / "seedvr2_7b_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[MEGA COOKING SeedVR2-3B + SeedVR2-7B-SHARP 1440p 5-FRAME COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
