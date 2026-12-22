"""
Team 6 (zerg-pisasr-diff): PiSA-SR 25-fps Video Clip Runner with Occlusion-Aware Optical Flow Temporal Stabilization.
Renders 25-frame or 125-frame clips from native_608x456 -> 1280x960 (or 1440x1080) with real RTX 4060 FPS & ETA telemetry.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\~Video\八仙庆寿\_hf_cache")
os.environ.setdefault("TEMP", r"E:\~Video\八仙庆寿\_uv_tmp")
os.environ.setdefault("PIP_CACHE_DIR", r"E:\~Video\八仙庆寿\_uv_tmp\pip_cache")

import cv2
import numpy as np
from PIL import Image
import torch

from run_pisasr_bench import (
    OUT_DIR,
    SHARED_DIR,
    PiSASREngine,
    wait_for_vram,
)


def warp_frame(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def temporal_stabilize_frames(
    frames_rgb: list[np.ndarray],
    src_frames_rgb: list[np.ndarray],
    strength: float = 0.35,
    flow_scale: float = 0.5,
) -> list[np.ndarray]:
    """
    Bidirectional occlusion-aware DIS optical-flow temporal filter on PiSA-SR frames.
    Computes flow on clean downscaled source frames (noise-free motion) and warps neighboring restored frames
    only where forward-backward consistency & photometric agreement hold (zero sleeve ghosting!).
    """
    n = len(frames_rgb)
    if n < 3 or strength <= 0:
        return frames_rgb

    h, w = frames_rgb[0].shape[:2]
    fh, fw = int(h * flow_scale), int(w * flow_scale)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in src_frames_rgb]

    def calc_flow(g_dst, g_src):
        fl = dis.calc(g_dst, g_src, None)
        fl = cv2.resize(fl, (w, h), interpolation=cv2.INTER_LINEAR)
        fl[..., 0] *= (w / float(fw))
        fl[..., 1] *= (h / float(fh))
        return fl

    out = []
    for i in range(n):
        cur = frames_rgb[i].astype(np.float32)
        acc = cur.copy()
        wsum = np.ones((h, w, 1), dtype=np.float32)

        for nb in (i - 1, i + 1):
            if nb < 0 or nb >= n:
                continue
            f_cur_to_nb = calc_flow(grays[i], grays[nb])
            f_nb_to_cur = calc_flow(grays[nb], grays[i])
            # Forward-backward consistency check
            back_warped = warp_frame(f_nb_to_cur, f_cur_to_nb)
            fb_err = np.linalg.norm(f_cur_to_nb + back_warped, axis=2)
            occ_mask = np.exp(-(fb_err ** 2) / (2.0 * (1.8 ** 2)))  # strict 1.8px tolerance

            warped_nb = warp_frame(frames_rgb[nb].astype(np.float32), f_cur_to_nb)
            # Photometric residual guard against fast sleeve/hand motion ghosting
            diff = np.mean(np.abs(warped_nb - cur), axis=2)
            photo_mask = np.exp(-(diff ** 2) / (2.0 * (14.0 ** 2)))

            w_nb = (strength * 0.5 * occ_mask * photo_mask)[..., None]
            acc += warped_nb * w_nb
            wsum += w_nb

        blended = np.clip(acc / wsum, 0.0, 255.0).astype(np.uint8)
        out.append(blended)
    return out


def calc_temporal_stability(frames_rgb: list[np.ndarray]) -> float:
    """Mean absolute frame-to-frame difference (lower = steadier; check alongside sharpness)."""
    diffs = []
    for i in range(1, len(frames_rgb)):
        d = np.mean(np.abs(frames_rgb[i].astype(np.float32) - frames_rgb[i - 1].astype(np.float32)))
        diffs.append(float(d))
    return float(np.mean(diffs)) if diffs else 0.0


def encode_mp4_bt709(frames_dir: Path, out_mp4: Path, fps: int = 25):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(frames_dir / "%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment", required=True, choices=["seg2_wide", "seg3_white", "seg4_sleeve", "seg5_closeup"])
    ap.add_argument("--start_idx", type=int, default=38)
    ap.add_argument("--num_frames", type=int, default=25)
    ap.add_argument("--scale_w", type=int, default=2432)
    ap.add_argument("--scale_h", type=int, default=1824)
    ap.add_argument("--out_w", type=int, default=1280)
    ap.add_argument("--out_h", type=int, default=960)
    ap.add_argument("--lambda_pix", type=float, default=1.0)
    ap.add_argument("--lambda_sem", type=float, default=1.0)
    ap.add_argument("--color_fix", type=str, default="wavelet5")
    ap.add_argument("--tile_size", type=int, default=96)
    ap.add_argument("--tile_overlap", type=int, default=32)
    ap.add_argument("--stab_strength", type=float, default=0.35)
    ap.add_argument("--tag", type=str, default="best")
    args = ap.parse_args()

    need_pix = not (abs(args.lambda_pix - 1.0) < 1e-6 and abs(args.lambda_sem - 1.0) < 1e-6)
    wait_for_vram(3800)
    engine = PiSASREngine(load_pix=need_pix)

    src_dir = SHARED_DIR / "native_608x456" / "frames" / args.segment
    mkv_dir = SHARED_DIR / "mkv_1280x960" / "frames" / args.segment
    raw_dir = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_raw_frames"
    stab_dir = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_stab_frames"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stab_dir.mkdir(parents=True, exist_ok=True)

    raw_frames = []
    src_frames = []
    t_total_0 = time.time()
    # Warmup GPU on first frame excluded from steady-state FPS
    frame_times = []

    for k in range(args.num_frames):
        idx = args.start_idx + k
        p_nat = src_dir / f"{idx:05d}.png"
        p_mkv = mkv_dir / f"{idx:05d}.png"
        im_nat = Image.open(p_nat).convert("RGB")
        im_mkv = Image.open(p_mkv).convert("RGB").resize((args.out_w, args.out_h), Image.LANCZOS)
        src_frames.append(np.asarray(im_mkv))

        tf0 = time.time()
        z, x01, _ = engine.encode_image(im_nat, args.scale_w, args.scale_h, deterministic=True)
        pred_sem, pred_pix = engine.predict_branches(
            z, prompt="", tile_size=args.tile_size, overlap=args.tile_overlap, need_pix=need_pix
        )
        out_pil = engine.decode_with_lambdas(
            z, x01, pred_sem, pred_pix,
            lambda_pix=args.lambda_pix, lambda_sem=args.lambda_sem,
            color_fix=args.color_fix, out_size=(args.out_w, args.out_h),
        )
        torch.cuda.synchronize()
        dt = time.time() - tf0
        frame_times.append(dt)
        raw_frames.append(np.asarray(out_pil))
        out_pil.save(raw_dir / f"{k:05d}.png")
        del z, x01, pred_sem, pred_pix
        if (k + 1) % 5 == 0 or k == 0:
            print(f"[{args.segment}] frame {k+1}/{args.num_frames} (idx={idx}) {dt:.3f}s ({1.0/dt:.2f} fps)", flush=True)

    t_gpu = time.time() - t_total_0
    steady_s = float(np.mean(frame_times[1:])) if len(frame_times) > 1 else frame_times[0]
    steady_fps = 1.0 / steady_s

    t_stab0 = time.time()
    stab_frames = temporal_stabilize_frames(raw_frames, src_frames, strength=args.stab_strength)
    t_stab = time.time() - t_stab0
    for k, arr in enumerate(stab_frames):
        Image.fromarray(arr).save(stab_dir / f"{k:05d}.png")

    raw_mp4 = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_raw.mp4"
    stab_mp4 = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_stab.mp4"
    encode_mp4_bt709(raw_dir, raw_mp4, fps=25)
    encode_mp4_bt709(stab_dir, stab_mp4, fps=25)

    # Side-by-side comparison clip (Source MKV left | PiSA-SR Stabilized right)
    sbs_dir = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_sbs_frames"
    sbs_dir.mkdir(parents=True, exist_ok=True)
    for k in range(args.num_frames):
        sbs = np.concatenate([src_frames[k], stab_frames[k]], axis=1)
        Image.fromarray(sbs).save(sbs_dir / f"{k:05d}.png")
    sbs_mp4 = OUT_DIR / "clips" / f"{args.segment}_{args.tag}_sbs.mp4"
    encode_mp4_bt709(sbs_dir, sbs_mp4, fps=25)

    mad_src = calc_temporal_stability(src_frames)
    mad_raw = calc_temporal_stability(raw_frames)
    mad_stab = calc_temporal_stability(stab_frames)
    eta_hours = (25701 * steady_s) / 3600.0

    summary = {
        "segment": args.segment,
        "tag": args.tag,
        "num_frames": args.num_frames,
        "scale_in": [args.scale_w, args.scale_h],
        "out_size": [args.out_w, args.out_h],
        "lambda_pix": args.lambda_pix,
        "lambda_sem": args.lambda_sem,
        "color_fix": args.color_fix,
        "steady_s_per_frame": round(steady_s, 3),
        "steady_fps": round(steady_fps, 3),
        "stab_s_per_frame": round(t_stab / args.num_frames, 3),
        "full_film_25701f_eta_hours": round(eta_hours, 2),
        "temporal_mad_src": round(mad_src, 3),
        "temporal_mad_raw": round(mad_raw, 3),
        "temporal_mad_stab": round(mad_stab, 3),
        "raw_mp4": str(raw_mp4),
        "stab_mp4": str(stab_mp4),
        "sbs_mp4": str(sbs_mp4),
    }
    with open(OUT_DIR / "clips" / f"{args.segment}_{args.tag}_telemetry.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
