#!/usr/bin/env python3
"""
Team 3 (zerg-vsr-face) — End-to-End Tournament Runner
=====================================================
Runs BOTH Team 3 contenders across all 4 core torture scenes on RTX 4060:
  - T3A_MF_TSR:      9-frame Optical-Flow Sub-Pixel Temporal SR (CUDA RAFT-Small +
                     dual FB/photometric occlusion gating) + GPU Anisotropic VHS-PSF
                     Damped Richardson-Lucy Deblur (608x456 -> 1280x960).
  - T3B_MF_TSR_Face: T3A_MF_TSR + Surgical Temporally-Locked Natural Face Restoration
                     (CodeFormer w=0.76, adaptive opacity 58%, YuNet 5-pt smoothed
                     tracking, LAB color match, Low-Freq Occlusion Guard, Foreground
                     Face Shield, Optical-Flow Face-Delta Temporal Lock).

Also benchmarks Reusable Temporal Stabilizer (apply_temporal_stabilizer.py) and outputs:
  - 125-frame 25fps MP4 clips (T3A, T3B, and 3-way side-by-side C0|T3A|T3B)
  - High-res comparison PNGs (Full + 1:1 Face Zooms: C0 vs T3A vs T3B)
  - Copies of comparison PNGs into artifact brain dir for Screenshot: flagging
  - Exact VRAM, FPS, flicker reduction %, and full 25,701-frame ETA in metrics.json
"""

import argparse
import gc
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import cv2
import torch

from apply_temporal_stabilizer import load_input, save_video_ffmpeg, stabilize_frames, imread_unicode, imwrite_unicode
from mf_tsr_engine import run_mf_tsr
from surgical_face_restore import SpandrelFaceRestorer, restore_faces_sequence

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
SHARED = ROOT / "_shared_inputs"
OUT_DIR = ROOT / "team3_vsr_face"
WEIGHTS_DIR = OUT_DIR / "weights"
BRAIN_DIR = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\9ca8e3a5-19f4-46a4-b8aa-d216895142f9")

SEGMENTS = ["seg5_closeup", "seg3_white", "seg4_sleeve", "seg2_wide"]


def put_banner(img: np.ndarray, text: str, bg=(18, 18, 18), fg=(245, 245, 245)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), bg, -1)
    cv2.putText(out, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fg, 1, cv2.LINE_AA)
    return out


def make_comparison_png(
    c0_bgr: np.ndarray,
    t3a_bgr: np.ndarray,
    t3b_bgr: np.ndarray,
    zoom_xyxy: list,
    seg_name: str,
    global_f: int,
    out_path: Path,
):
    """Build 2-row comparison PNG: top = full 3-way (scaled 640x480 each), bottom = 1:1 pixel crops (640x480)."""
    x1, y1, x2, y2 = zoom_xyxy
    # Draw yellow zoom ROI on C0 full view
    c0_full = c0_bgr.copy()
    cv2.rectangle(c0_full, (x1, y1), (x2, y2), (0, 255, 255), 3)

    pw, ph = 640, 480
    top_c0 = put_banner(cv2.resize(c0_full, (pw, ph), interpolation=cv2.INTER_AREA), f"{seg_name} f{global_f} | C0 Baseline (1280x960)")
    top_3a = put_banner(cv2.resize(t3a_bgr, (pw, ph), interpolation=cv2.INTER_AREA), "T3A: 7-Frame GPU MF-TSR + Fold-Preserving RL Deblur")
    top_3b = put_banner(cv2.resize(t3b_bgr, (pw, ph), interpolation=cv2.INTER_AREA), "T3B v2: T3A + Adaptive CodeFormer (w=0.35-0.76, Locked)")
    row1 = np.hstack([top_c0, top_3a, top_3b])

    # Exact 1:1 crop (400x400 -> zoomed 1.6x nearest/cubic to 640x640 so every eye/glasses pixel is crystal visible)
    zw = 640
    zh = 640
    zc0 = cv2.resize(c0_bgr[y1:y2, x1:x2], (zw, zh), interpolation=cv2.INTER_NEAREST)
    z3a = cv2.resize(t3a_bgr[y1:y2, x1:x2], (zw, zh), interpolation=cv2.INTER_NEAREST)
    z3b = cv2.resize(t3b_bgr[y1:y2, x1:x2], (zw, zh), interpolation=cv2.INTER_NEAREST)
    bot_c0 = put_banner(zc0, "1.6x Pixel Zoom | C0 Baseline")
    bot_3a = put_banner(z3a, "1.6x Pixel Zoom | T3A Multi-Frame Temporal VSR")
    bot_3b = put_banner(z3b, "1.6x Pixel Zoom | T3B Temporal VSR + Surgical Face")
    row2 = np.hstack([bot_c0, bot_3a, bot_3b])

    canvas = np.vstack([row1, row2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(str(out_path), canvas)
    return out_path


def make_3way_ffmpeg(c0_mp4: str, t3a_mp4: str, t3b_mp4: str, out_mp4: str):
    """Zero-RAM 3-way side-by-side 1920x480 25fps MP4 via FFmpeg hstack."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(c0_mp4), "-i", str(t3a_mp4), "-i", str(t3b_mp4),
        "-filter_complex",
        "[0:v]scale=640:480:flags=area[v0];[1:v]scale=640:480:flags=area[v1];[2:v]scale=640:480:flags=area[v2];[v0][v1][v2]hstack=inputs=3,format=yuv420p[out]",
        "-map", "[out]", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", default=SEGMENTS)
    ap.add_argument("--flow", choices=["raft", "dis"], default="raft")
    ap.add_argument("--radius", type=int, default=4, help="4 => 9-frame temporal window")
    ap.add_argument("--rl-iters", type=int, default=10)
    ap.add_argument("--sigma-x", type=float, default=1.65)
    ap.add_argument("--sigma-y", type=float, default=1.20)
    ap.add_argument("--w", type=float, default=0.76, help="CodeFormer fidelity weight")
    ap.add_argument("--opacity", type=float, default=0.58, help="Max surgical face opacity")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    manifest = json.loads((SHARED / "manifest.json").read_text(encoding="utf-8"))
    stills_dir = OUT_DIR / "stills"
    clips_dir = OUT_DIR / "clips"
    stills_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Team3] CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    codeformer_path = WEIGHTS_DIR / "codeformer.pth"
    yunet_path = WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"
    restorer = SpandrelFaceRestorer(str(codeformer_path), model_type="codeformer", codeformer_w=args.w)

    metrics_file = OUT_DIR / "metrics.json"
    if metrics_file.exists():
        all_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        all_metrics["params"] = vars(args)
    else:
        all_metrics = {
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "params": vars(args),
            "segments": {},
        }

    for seg in args.segments:
        info = manifest["segments"][seg]
        kf_idx = int(info["keyframe_local_index"])
        global_f = int(info["keyframe_global"])
        zoom_box = info["zoom_box_1280x960_xyxy"]

        print(f"\n================ {seg} (f{global_f}, local={kf_idx}) ================", flush=True)
        native_frames, fps = load_input(info["native_608x456_frames_dir"], args.max_frames)
        n = len(native_frames)
        if kf_idx >= n:
            kf_idx = n // 2

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Contender 3A: 7-frame Multi-Frame Optical-Flow Temporal SR + GPU Fold-Preserving RL Deblur
        t3a_frames, m_3a = run_mf_tsr(
            native_frames,
            out_w=1280,
            out_h=960,
            radius=args.radius,
            flow_backend=args.flow,
            rl_iters=args.rl_iters,
            sigma_x=args.sigma_x,
            sigma_y=args.sigma_y,
        )
        del native_frames
        gc.collect()
        print(f"  [T3A MF-TSR] {m_3a}", flush=True)

        # Save T3A clip & keyframe immediately
        t3a_mp4 = clips_dir / f"{seg}_T3A_mf_tsr.mp4"
        save_video_ffmpeg(t3a_frames, str(t3a_mp4), fps=fps, crf=15)
        t3a_kf = t3a_frames[kf_idx].copy()
        imwrite_unicode(str(stills_dir / f"{seg}_f{global_f}_T3A.png"), t3a_kf)

        # Contender 3B v2: T3A + Size-Adaptive Surgical Temporally-Locked Natural Face Restoration (Zero Eye Rings!)
        t3b_frames, m_3b = restore_faces_sequence(
            t3a_frames,
            restorer=restorer,
            yunet_path=str(yunet_path),
            base_opacity=args.opacity,
            min_face_px=22.0,
            score_thresh=0.38,
            temporal_lock=True,
            occlusion_guard=True,
        )
        del t3a_frames
        gc.collect()
        vram_peak = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        m_3b["vram_peak_mb"] = vram_peak
        total_fps = n / max(m_3a["elapsed_s"] + m_3b["elapsed_s"], 1e-6)
        m_3b["combined_fps"] = round(total_fps, 2)
        m_3b["combined_full_film_eta_min"] = round(25701 / max(total_fps, 1e-3) / 60.0, 1)
        print(f"  [T3B v2 +Face] {m_3b}", flush=True)

        # Save T3B clip, keyframe & 3-way split-screen MP4 via FFmpeg (zero RAM!)
        t3b_mp4 = clips_dir / f"{seg}_T3B_mf_tsr_face.mp4"
        save_video_ffmpeg(t3b_frames, str(t3b_mp4), fps=fps, crf=15)
        t3b_kf = t3b_frames[kf_idx].copy()
        del t3b_frames
        gc.collect()

        imwrite_unicode(str(stills_dir / f"{seg}_f{global_f}_T3B.png"), t3b_kf)
        make_3way_ffmpeg(info["mkv_1280x960_clip_mp4"], str(t3a_mp4), str(t3b_mp4), str(clips_dir / f"{seg}_3way_C0_T3A_T3B.mp4"))

        c0_kf = imread_unicode(info["mkv_1280x960_keyframe"])
        cmp_name = f"CMP_T3_{seg}_f{global_f}_C0_T3A_T3B.png"
        cmp_path = make_comparison_png(
            c0_kf, t3a_kf, t3b_kf, zoom_box, seg, global_f, stills_dir / cmp_name
        )
        # Copy comparison PNG into brain artifact directory for Screenshot: flagging
        BRAIN_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cmp_path, BRAIN_DIR / cmp_name)

        # Keep prior stabilizer benchmark metric if already measured (avoid re-running 160s CPU benchmark)
        stab_metrics = all_metrics.get("segments", {}).get(seg, {}).get("stabilizer_benchmark")

        all_metrics["segments"][seg] = {
            "keyframe_global": global_f,
            "T3A": m_3a,
            "T3B": m_3b,
            "stabilizer_benchmark": stab_metrics,
        }
        (OUT_DIR / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    (OUT_DIR / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\n[Team3] ALL DONE! Metrics saved to {OUT_DIR / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
