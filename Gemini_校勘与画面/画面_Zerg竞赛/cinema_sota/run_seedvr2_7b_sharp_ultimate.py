"""
ULTIMATE 7-BILLION-PARAMETER CINEMA RESTORATION: ByteDance SeedVR2-7B-SHARP (Q4_K_M) 5-FRAME 1440p!
  - Uses RTX 4060 8GB dedicated VRAM + 11.9GB shared/system RAM via BlockSwap (32/36 blocks + I/O offload)
  - Tests BOTH pure fidelity (noise=0.0) and crisp-film wake-up (in=0.05, lat=0.14) across 5 consecutive 1987 frames
  - Compares head-to-head against FlashVSR-v1.1 Native 4x (2432x1824) and Latent-Adaptive HYPIR (body185/face045)
  - Adds ultra-delicate soulful iris clarity & 1px corneal catchlight (眼神灵气) + PURE 65^3 bright-stage LUT!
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
CLIPS_5 = SOTA_DIR / "out_seedvr2_1440p_5f" / "clips_5f"
OUT_DIR = SOTA_DIR / "out_seedvr2_7b_sharp_ultimate"
PY_EXE = r"E:\~Video\八仙庆寿\_zerg_venv\Scripts\python.exe"

sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch

SCENES = [
    ("seg3_white", "seg3_white_f10850.png"),
    ("seg2_wide", "seg2_wide_f1450.png"),
    ("seg4_sleeve", "seg4_sleeve_f17480.png"),
]


def run_7b_clip(sc: str, in_noise: float, lat_noise: float, tag: str, resolution: int = 1440) -> Path | None:
    in_mp4 = CLIPS_5 / f"{sc}_5f.mp4"
    out_mp4 = OUT_DIR / "videos" / f"{sc}_7b_sharp_{tag}_{resolution}p_5f.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY_EXE, "-u", str(SEED_REPO / "inference_cli.py"),
        str(in_mp4),
        "--output", str(out_mp4),
        "--output_format", "mp4",
        "--model_dir", str(SEED_MODELS),
        "--dit_model", "seedvr2_ema_7b_sharp-Q4_K_M.gguf",
        "--resolution", str(resolution),
        "--batch_size", "5",
        "--color_correction", "wavelet",
        "--input_noise_scale", str(in_noise),
        "--latent_noise_scale", str(lat_noise),
        "--blocks_to_swap", "32",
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
    print(f"\n=== [SeedVR2-7B-SHARP {tag} (in={in_noise}, lat={lat_noise}) {resolution}p 5f] {sc} ===", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(SEED_REPO))
    dt = time.time() - t0
    print(f"  [7B-SHARP {tag}] {sc}: rc={res.returncode} in {dt:.1f}s | exists={out_mp4.exists()}", flush=True)
    return out_mp4 if (res.returncode == 0 and out_mp4.exists()) else None


def wavelet_color_lock_bgr(content_bgr: np.ndarray, style_bgr: np.ndarray) -> np.ndarray:
    c = content_bgr.astype(np.float32)
    s = style_bgr.astype(np.float32)
    return np.clip((c - cv2.GaussianBlur(c, (0, 0), 21.0)) + cv2.GaussianBlur(s, (0, 0), 21.0), 0, 255).round().astype(np.uint8)


def add_delicate_soulful_eyes(bgr: np.ndarray, faces: list, sc: str) -> np.ndarray:
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]
    for f in faces:
        if sc == "seg4_sleeve" and f["performer_id"] == "p05_gu_linduo":
            continue
        x1, y1, x2, y2 = f["bbox_1280x960"]
        fw = x2 - x1
        if fw < 55:
            continue
        kps = f["kps_1280x960"]
        eye_r = max(2.2, min(5.5, fw * 0.052))
        for ex, ey in (kps[0], kps[1]):
            ix, iy = int(round(ex)), int(round(ey))
            pad = int(eye_r * 2.5) + 2
            x0, xa = max(0, ix - pad), min(w, ix + pad + 1)
            y0, ya = max(0, iy - pad), min(h, iy + pad + 1)
            if xa <= x0 or ya <= y0:
                continue
            patch = out[y0:ya, x0:xa]
            yy, xx = np.mgrid[y0:ya, x0:xa].astype(np.float32)
            dist = np.hypot((xx - ex) / (eye_r * 1.35), (yy - ey) / (eye_r * 0.85))
            em = np.exp(-0.5 * (dist ** 2))
            p_blur = cv2.GaussianBlur(patch, (0, 0), max(1.2, eye_r * 0.45))
            out[y0:ya, x0:xa] = patch + (patch - p_blur) * (0.40 * em[..., None])
            gx, gy = ex - eye_r * 0.22, ey - eye_r * 0.20
            g_sig = max(0.75, eye_r * 0.23)
            glint = np.exp(-0.5 * (((xx - gx) ** 2 + (yy - gy) ** 2) / (g_sig ** 2)))
            luma = 0.114 * patch[..., 0] + 0.587 * patch[..., 1] + 0.299 * patch[..., 2]
            dark_pupil = np.clip((145.0 - luma) / 75.0, 0.0, 1.0)
            glint_w = (glint * dark_pupil * 45.0)[..., None]
            out[y0:ya, x0:xa] = np.clip(out[y0:ya, x0:xa] + glint_w * np.array([0.92, 0.97, 1.0], dtype=np.float32), 0, 255)
    return np.clip(out, 0, 255).round().astype(np.uint8)


@torch.no_grad()
def apply_pure_lut_bgr(lut_5d: torch.Tensor, bgr_u8: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float() / 255.0
    grid = (t * 2.0 - 1.0).view(1, 1, t.shape[0], t.shape[1], 3)
    out = F.grid_sample(lut_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out_rgb = (out[0, :, 0].permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def extract_frame(mp4_path: Path, idx: int = 2) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    vfs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vfs.append(fr)
    cap.release()
    return cv2.resize(vfs[min(idx, len(vfs) - 1)], (1280, 960), interpolation=cv2.INTER_LANCZOS4)


def crop_box_pad(bgr: np.ndarray, bbox: list, expand: float = 1.80) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = max(x2 - x1, y2 - y1) * expand * 0.5
    ix1, iy1, ix2, iy2 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    pl, pt, pr, pb = max(0, -ix1), max(0, -iy1), max(0, ix2 - w), max(0, iy2 - h)
    src = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else bgr
    return src[iy1 + pt:iy2 + pt, ix1 + pl:ix2 + pl]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wpath = SEED_MODELS / "seedvr2_ema_7b_sharp-Q4_K_M.gguf"
    assert wpath.exists() and wpath.stat().st_size > 4_400_000_000, f"Missing 7B-SHARP weight: {wpath}"
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH)

    report = {}
    for sc, fn in SCENES:
        c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        faces = pm["keyframes"][sc]
        panels = [("C0 Orig", c0)]

        # Also include FlashVSR-v1.1 Native 4x if completed for seg3_white!
        f4_mp4 = SOTA_DIR / "out_flashvsr_v11" / "videos_4x" / f"FlashVSR_tiny-long_{sc}_0.mp4"
        if f4_mp4.exists():
            f4_raw = extract_frame(f4_mp4, idx=12)
            f4_lut = apply_pure_lut_bgr(lut_5d, add_delicate_soulful_eyes(wavelet_color_lock_bgr(f4_raw, c0), faces, sc))
            imwrite_u(str(OUT_DIR / f"{sc}_FLASHVSR11_NATIVE4x_PURELUT.png"), f4_lut)
            panels.append(("FlashVSR-v1.1 Native 4x", f4_lut))

        # Run 7B-SHARP at pure (0.0, 0.0) AND crisp-wake (0.05, 0.14)
        for in_n, lat_n, tag in [(0.0, 0.0, "pure"), (0.05, 0.14, "crisp")]:
            mp4 = run_7b_clip(sc, in_n, lat_n, tag, resolution=1440)
            if mp4:
                raw = extract_frame(mp4, idx=2)
                locked = wavelet_color_lock_bgr(raw, c0)
                eyes = add_delicate_soulful_eyes(locked, faces, sc)
                final = apply_pure_lut_bgr(lut_5d, eyes)
                imwrite_u(str(OUT_DIR / f"{sc}_SEEDVR2_7B_SHARP_{tag}_1440p_5f_PURELUT.png"), final)
                panels.append((f"SeedVR2-7B-SHARP ({tag})", final))

        # Score 1987-ArcFace + Build Showdown Board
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
        print(f"\n[7B-SHARP 1987-ArcFace] {sc}: {json.dumps(sc_rep)}", flush=True)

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
            short = plbl[:14]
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
        imwrite_u(str(OUT_DIR / f"ULTIMATE_7B_SHARP_{sc}.png"), cv2.cvtColor(np.concatenate([top_row] + zrows, axis=0), cv2.COLOR_RGB2BGR))

    (OUT_DIR / "ultimate_7b_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[ULTIMATE SeedVR2-7B-SHARP COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
