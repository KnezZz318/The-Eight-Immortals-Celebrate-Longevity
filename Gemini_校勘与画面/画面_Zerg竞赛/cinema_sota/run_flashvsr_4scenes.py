"""
Extract 21-frame native 608x456 clips centered EXACTLY on each keyframe (seg2_wide, seg3_white, seg4_sleeve, seg5_closeup),
then run 2025 Multi-Frame Streaming Video DiT FlashVSR-v1.1 (Tiny-Long, scale=2 -> 1216x912, bf16, block attn, color-fix)
on all 4 clips, extract the exact center restored keyframe, apply PURE 65^3 bright-stage LUT, and compare vs
Latent-Adaptive HYPIR (face_t=45/75) and C0 Original with 1987-ArcFace!
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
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
FLASH_REPO = ROOT / "team2_diffusion" / "_repos" / "FlashVSR_plus"
HYPIR_ZM = SOTA_DIR / "out_zero_mutation_hypir"
OUT_DIR = SOTA_DIR / "out_flashvsr_v11"
CLIPS_21 = OUT_DIR / "clips_21f"
PY_EXE = r"E:\~Video\八仙庆寿\_zerg_venv\Scripts\python.exe"

sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
sys.path.insert(0, str(ROOT / "team6_pisasr_diff"))
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch
from run_pisasr_v2_polish import add_soulful_primary_catchlight

SCENES = [
    ("seg3_white", "seg3_white_f10850.png"),
    ("seg2_wide", "seg2_wide_f1450.png"),
    ("seg4_sleeve", "seg4_sleeve_f17480.png"),
    ("seg5_closeup", "seg5_closeup_f22120.png"),
]


def find_exact_keyframe_index(clip_path: Path, kf_bgr: np.ndarray) -> tuple[int, list]:
    cap = cv2.VideoCapture(str(clip_path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    kf_f = kf_bgr.astype(np.float32)
    best_i, best_mae = 0, 1e9
    for i, fr in enumerate(frames):
        mae = float(np.abs(fr.astype(np.float32) - kf_f).mean())
        if mae < best_mae:
            best_mae, best_i = mae, i
    print(f"  [MATCH] {clip_path.name}: {len(frames)} frames | exact keyframe at idx={best_i} (MAE={best_mae:.3f})", flush=True)
    return best_i, frames


def write_png_seq(frames: list, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, fr in enumerate(frames):
        imwrite_u(str(out_dir / f"frame_{i:04d}.png"), fr)


@torch.no_grad()
def apply_pure_lut_bgr(lut_5d: torch.Tensor, bgr_u8: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float().cuda() / 255.0
    grid = (t * 2.0 - 1.0).view(1, 1, t.shape[0], t.shape[1], 3)
    out = F.grid_sample(lut_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)
    out_rgb = (out[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def wavelet_color_lock_bgr(content_bgr: np.ndarray, style_bgr: np.ndarray) -> np.ndarray:
    c = content_bgr.astype(np.float32)
    s = style_bgr.astype(np.float32)
    return np.clip((c - cv2.GaussianBlur(c, (0, 0), 21.0)) + cv2.GaussianBlur(s, (0, 0), 21.0), 0, 255).round().astype(np.uint8)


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
    CLIPS_21.mkdir(parents=True, exist_ok=True)
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()

    # Verify posi_prompt.pth exists
    pp = FLASH_REPO / "models" / "posi_prompt.pth"
    print(f"[CHECK] FlashVSR posi_prompt.pth exists={pp.exists()} ({pp})", flush=True)

    # 1) Slice 21-frame lossless PNG sequences centered on each keyframe (exact 8n+5=21 -> zero wasted padding!)
    center_offsets = {}
    for sc, fn in SCENES:
        clip_p = SHARED / "native_608x456" / "clips" / f"{sc}.mp4"
        kf_nat = imread_u(str(SHARED / "native_608x456" / "keyframes" / fn))
        kf_idx, frames = find_exact_keyframe_index(clip_p, kf_nat)
        # Take 21 frames [s .. s+21), keeping kf_idx right around index 10-12 (well past causal warm-up!)
        s = max(0, min(len(frames) - 21, kf_idx - 12))
        seq = frames[s:s + 21]
        center_offsets[sc] = kf_idx - s
        seq_dir = CLIPS_21 / sc
        write_png_seq(seq, seq_dir)
        print(f"  [SLICE 21f] {sc}: frames [{s}..{s+20}], keyframe at local idx={center_offsets[sc]}", flush=True)

    # 2) Run FlashVSR-v1.1 Tiny-Long (scale=2 -> 1216x912, bf16, block attn, color-fix, tiled-vae) on each 21-frame sequence!
    report = {}
    for sc, fn in SCENES:
        seq_dir = CLIPS_21 / sc
        out_vid_dir = OUT_DIR / "videos"
        out_vid_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [FlashVSR-v1.1 Multi-Frame 21f] Running {sc} (scale=2, tiny-long, tiled-dit 320, unload-dit, bf16, block attn) ===", flush=True)
        cmd = [
            PY_EXE, "-u", str(FLASH_REPO / "run.py"),
            "-i", str(seq_dir),
            "-s", "2",
            "-v", "11",
            "-m", "tiny-long",
            "--tiled-dit",
            "--tile-size", "320",
            "--overlap", "32",
            "--unload-dit",
            "--tiled-vae",
            "--color-fix",
            "-t", "bf16",
            "-a", "block",
            "-f", "25",
            "-q", "9",
            str(out_vid_dir),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, cwd=str(FLASH_REPO))
        dt = time.time() - t0
        if res.returncode != 0:
            print(f"[FlashVSR-v1.1 ERR rc={res.returncode}] {sc} ({dt:.1f}s)", flush=True)
            continue

        out_mp4 = out_vid_dir / f"FlashVSR_tiny-long_{sc}_0.mp4"
        print(f"  [FlashVSR-v1.1 OK] {sc} in {dt:.1f}s -> {out_mp4} (exists={out_mp4.exists()})", flush=True)
        if not out_mp4.exists():
            cands = sorted(out_vid_dir.glob(f"*{sc}*.mp4"))
            if not cands:
                continue
            out_mp4 = cands[-1]

        # Extract exact keyframe at center_offsets[sc]
        cap = cv2.VideoCapture(str(out_mp4))
        vframes = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            vframes.append(fr)
        cap.release()
        idx = min(center_offsets[sc], len(vframes) - 1)
        fvsr_bgr = cv2.resize(vframes[idx], (1280, 960), interpolation=cv2.INTER_LANCZOS4)
        c0 = imread_u(str(SHARED / "mkv_1280x960" / "keyframes" / fn))
        fvsr_locked = wavelet_color_lock_bgr(fvsr_bgr, c0)
        fvsr_lut = apply_pure_lut_bgr(lut_5d, fvsr_locked)
        if sc == "seg5_closeup":
            for f in pm["keyframes"][sc]:
                if f["performer_id"] == "p12_li_jian":
                    rgb_f = cv2.cvtColor(fvsr_lut, cv2.COLOR_BGR2RGB)
                    fvsr_lut = cv2.cvtColor(add_soulful_primary_catchlight(rgb_f, f["kps_1280x960"], f["bbox_1280x960"]), cv2.COLOR_RGB2BGR)
        imwrite_u(str(OUT_DIR / f"{sc}_FLASHVSR11_PURELUT.png"), fvsr_lut)

        # Also create Hybrid Fusion: FlashVSR-v1.1 Multi-Frame REAL FACE + HYPIR-body185 crisp ears/robes/edges!
        hyp_p = HYPIR_ZM / f"{sc}_body190_face045_PURELUT.png"
        hyp_45 = imread_u(str(hyp_p)) if hyp_p.exists() else fvsr_lut.copy()
        hyp_75_p = HYPIR_ZM / f"{sc}_body190_face075_PURELUT.png"
        hyp_75 = imread_u(str(hyp_75_p)) if hyp_75_p.exists() else hyp_45.copy()

        # Blend 50/50 high-fidelity face between FlashVSR-v1.1 and HYPIR face045 inside facial ovals
        faces = pm["keyframes"][sc]
        hybrid = hyp_45.copy().astype(np.float32)
        yy, xx = np.mgrid[:960, :1280].astype(np.float32)
        fmask = np.zeros((960, 1280), dtype=np.float32)
        for f in faces:
            if sc == "seg5_closeup" and f["performer_id"] == "p08_pang_guisheng":
                continue
            x1, y1, x2, y2 = f["bbox_1280x960"]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) + 0.04 * (y2 - y1)
            rx, ry = max((x2 - x1) * 0.44, 12.0), max((y2 - y1) * 0.50, 15.0)
            dist = ((np.abs(xx - cx) / rx) ** 2.4 + (np.abs(yy - cy) / ry) ** 2.4) ** (1.0 / 2.4)
            m = cv2.GaussianBlur(np.clip(1.35 - dist, 0.0, 1.0), (0, 0), max(4.0, rx * 0.25))
            fmask = np.maximum(fmask, m)
        m3 = (fmask * 0.75)[..., None]
        hybrid_u8 = np.clip(hybrid * (1.0 - m3) + fvsr_lut.astype(np.float32) * m3, 0, 255).round().astype(np.uint8)
        imwrite_u(str(OUT_DIR / f"{sc}_HYBRID_FLASHVSR_FACE_HYPIR_BODY.png"), hybrid_u8)

        # Measure 1987-ArcFace across C0 / FlashVSR-v1.1 / HYPIR face45 / Hybrid!
        panels = [
            ("C0 Orig", c0),
            ("FlashVSR-v1.1 (21f Video)", fvsr_lut),
            ("HYPIR (body+face045)", hyp_45),
            ("Hybrid (FlashVSR+HYPIR)", hybrid_u8),
        ]
        sc_rep = {}
        for plbl, pim in panels:
            sc_rep[plbl] = {}
            for f in faces:
                pid = f["performer_id"]
                id_1987 = emb_npz[f"{pid}_1987"]
                id_1987 = id_1987 / (np.linalg.norm(id_1987) + 1e-8)
                e = fe.get_embedding(pim, np.array(f["kps_1280x960"], dtype=np.float32))
                sc_rep[plbl][pid] = round(float(np.dot(e / (np.linalg.norm(e) + 1e-8), id_1987)), 4)
        print(f"  [1987-ArcFace] {sc}:", json.dumps(sc_rep), flush=True)
        report[sc] = {"time_s": round(dt, 1), "frames_out": len(vframes), "arcface": sc_rep}

        # Build crisp 4-way full+zoom showdown board!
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
            short = plbl.split()[0][:9]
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
        imwrite_u(str(OUT_DIR / f"SHOWDOWN_FLASHVSR_{sc}.png"), cv2.cvtColor(np.concatenate([top_row] + zrows, axis=0), cv2.COLOR_RGB2BGR))

    (OUT_DIR / "flashvsr_v11_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[FlashVSR-v1.1 ALL 4 SCENES COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
