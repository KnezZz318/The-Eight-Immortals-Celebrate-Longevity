"""
Phase 2 Fusion Tool (`zerg-color-optics`):
Applies Bright-Stage Faithful Finishing (v4, ΔY_curtain = 0.0000, --for-ai-sr)
directly onto winning AI-SR champions from Teams 1-3 (`zerg-openmodel`, `zerg-diffusion`, `zerg-vsr-face`),
producing side-by-side `C0 Original | Raw AI-SR | AI-SR + Bright-Stage Finish` visual proof PNGs
and real-time 25 fps split-screen MP4s for `@visual-director`!
"""
from __future__ import annotations

import argparse
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from apply_cinema_grade import (
    apply_bright_optical_frame,
    apply_ffmpeg_lut_video,
    apply_optical_video,
    build_lut_table,
    build_preset,
    export_cube_lut,
    rgb_to_hsv,
)

TEAM4_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics")
SHARED_1280 = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs\mkv_1280x960")
BRAIN_DIR = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\125d2bb7-272d-4d18-80ab-76070912b631")
LUT_BRIGHT = TEAM4_DIR / "luts" / "baxian_T4_bright_faithful.cube"

ZOOM_BOXES_1280 = {
    "seg2_wide":    (420, 320, 820, 720),
    "seg3_white":   (460, 180, 860, 580),
    "seg4_sleeve":  (480, 220, 880, 620),
    "seg5_closeup": (540, 100, 940, 500),
}
KEYFRAME_MAP = {
    "seg2_wide":    "seg2_wide_f1450.png",
    "seg3_white":   "seg3_white_f10850.png",
    "seg4_sleeve":  "seg4_sleeve_f17480.png",
    "seg5_closeup": "seg5_closeup_f22120.png",
}


def to_u8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def measure_curtain_dy(ref_rgb: np.ndarray, out_rgb: np.ndarray) -> float:
    h0, s0, _ = rgb_to_hsv(ref_rgb)
    y0 = 0.2126 * ref_rgb[..., 0] + 0.7152 * ref_rgb[..., 1] + 0.0722 * ref_rgb[..., 2]
    y1 = 0.2126 * out_rgb[..., 0] + 0.7152 * out_rgb[..., 1] + 0.0722 * out_rgb[..., 2]
    m = (h0 >= 145) & (h0 <= 178) & (s0 >= 0.50) & (y0 >= 0.20)
    if m.sum() == 0:
        return 0.0
    return float(np.median(y1[m]) - np.median(y0[m]))


def make_fusion_sheet(
    c0_u8: np.ndarray,
    ai_raw_u8: np.ndarray,
    ai_fin_u8: np.ndarray,
    scene: str,
    tag: str,
    out_path: Path,
):
    """3-panel comparison: C0 Original | Raw AI-SR | AI-SR + T4 Bright-Stage Finish (+ matched pixel zooms)."""
    h, w, _ = ai_raw_u8.shape
    if c0_u8.shape[:2] != (h, w):
        c0_u8 = np.asarray(Image.fromarray(c0_u8).resize((w, h), Image.Resampling.LANCZOS))

    tw, th = 640, 480
    # Scale reference 1280x960 zoom box proportionally to AI output resolution (e.g. 1280x960 or 1440x1080)
    sx_b, sy_b = w / 1280.0, h / 960.0
    x0, y0, x1, y1 = ZOOM_BOXES_1280.get(scene, (440, 180, 840, 580))
    cx, cy = int(round((x0 + x1) * 0.5 * sx_b)), int(round((y0 + y1) * 0.5 * sy_b))
    cw, ch = int(round(440 * sx_b)), int(round(330 * sy_b))
    zx0 = max(0, min(w - cw, cx - cw // 2))
    zy0 = max(0, min(h - ch, cy - ch // 2))
    zx1, zy1 = zx0 + cw, zy0 + ch

    canvas = Image.new("RGB", (tw * 3, th + 480), (14, 14, 16))
    draw = ImageDraw.Draw(canvas)
    panels = [
        (c0_u8,     f"{scene} | C0 Original ({w}x{h} ref)"),
        (ai_raw_u8, f"{tag} Raw AI-SR (Pre-Finish)"),
        (ai_fin_u8, f"{tag} + T4 Bright-Stage Finish (dY_curt=0)"),
    ]
    for i, (arr, label) in enumerate(panels):
        im_full = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im_full, (i * tw, 0))
        if i == 0:
            sx, sy = tw / w, th / h
            draw.rectangle([zx0 * sx, zy0 * sy, zx1 * sx, zy1 * sy], outline=(255, 240, 60), width=2)
        draw.rectangle([i * tw, 0, i * tw + 500, 26], fill=(0, 0, 0))
        draw.text((i * tw + 8, 6), label, fill=(255, 255, 255))

        crop = Image.fromarray(arr[zy0:zy1, zx0:zx1]).resize((tw, 480), Image.Resampling.NEAREST)
        canvas.paste(crop, (i * tw, th))
        draw.rectangle([i * tw, th, i * tw + 380, th + 24], fill=(0, 0, 0))
        draw.text((i * tw + 8, th + 5), f"Zoom ({cw}x{ch}) - {['C0','AI Raw','AI + T4 Bright'][i]}", fill=(255, 230, 120))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def make_fusion_split_mp4(c0_mp4: Path, ai_raw_mp4: Path, ai_fin_mp4: Path, out_mp4: Path, scene: str, tag: str):
    ff = "fontfile='C\\:/Windows/Fonts/arial.ttf'"
    fc = (
        f"[0:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=280:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='{scene} C0 Original':x=8:y=6:fontsize=16:fontcolor=white[v0];"
        f"[1:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=340:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='{tag} Raw AI-SR':x=8:y=6:fontsize=16:fontcolor=0x87CEFA[v1];"
        f"[2:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=390:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='{tag} + T4 Bright Finish':x=8:y=6:fontsize=16:fontcolor=0x90EE90[v2];"
        "[v0][v1][v2]hstack=inputs=3[out]"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(c0_mp4), "-i", str(ai_raw_mp4), "-i", str(ai_fin_mp4),
        "-filter_complex", fc, "-map", "[out]", "-an", "-sn",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    sp.run(cmd, check=True)


def fuse_still(ai_png: Path, scene: str, tag: str, mode: str = "optical", grain: float = 0.0, copy_brain: bool = True):
    params = build_preset("bright_faithful", for_ai_sr=True, grain=grain)
    lut_tbl = build_lut_table(params, size=65)
    ai_rgb = np.asarray(Image.open(ai_png).convert("RGB"), dtype=np.float32) / 255.0
    fin_rgb = apply_bright_optical_frame(ai_rgb, params, frame_seed=0, enable_spatial=(mode == "optical"), lut_cache=lut_tbl)
    dy = measure_curtain_dy(ai_rgb, fin_rgb)

    out_dir = TEAM4_DIR / "phase2_fusion" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    fin_png = out_dir / f"{tag}_{scene}_T4bright_{mode}.png"
    Image.fromarray(to_u8(fin_rgb)).save(fin_png)

    c0_path = SHARED_1280 / "keyframes" / KEYFRAME_MAP[scene]
    c0_u8 = np.asarray(Image.open(c0_path).convert("RGB"))
    cmp_png = out_dir / f"FUSE_{tag}_{scene}_C0_AIRaw_AIFinish.png"
    make_fusion_sheet(c0_u8, to_u8(ai_rgb), to_u8(fin_rgb), scene, tag, cmp_png)
    if copy_brain:
        shutil.copy2(cmp_png, BRAIN_DIR / cmp_png.name)
    print(f"[FUSE STILL {tag}/{scene} ({mode})] dY_curtain={dy:+.5f} -> {cmp_png}")
    return fin_png, cmp_png, dy


def fuse_video(ai_mp4: Path, scene: str, tag: str, mode: str = "lut", grain: float = 0.0):
    params = build_preset("bright_faithful", for_ai_sr=True, grain=grain)
    if not LUT_BRIGHT.exists():
        export_cube_lut(LUT_BRIGHT, params)
    out_dir = TEAM4_DIR / "phase2_fusion" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    fin_mp4 = out_dir / f"{tag}_{scene}_T4bright_{mode}.mp4"
    split_mp4 = out_dir / f"FUSE_{tag}_{scene}_3way_C0_AIRaw_AIFinish.mp4"

    if mode == "lut":
        dt = apply_ffmpeg_lut_video(ai_mp4, fin_mp4, LUT_BRIGHT, cas_strength=0.06, cq=16)
        print(f"[FUSE CLIP {tag}/{scene} (lut)] {dt:.2f}s -> {fin_mp4}")
    else:
        n, dt = apply_optical_video(ai_mp4, fin_mp4, params, cq=16, workers=12)
        print(f"[FUSE CLIP {tag}/{scene} (optical)] {n}f in {dt:.2f}s ({n/max(dt,1e-6):.1f} fps) -> {fin_mp4}")

    c0_mp4 = SHARED_1280 / "clips" / f"{scene}.mp4"
    if c0_mp4.exists():
        make_fusion_split_mp4(c0_mp4, ai_mp4, fin_mp4, split_mp4, scene, tag)
        print(f"[FUSE 3-WAY MP4] -> {split_mp4}")
    return fin_mp4, split_mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--scene", required=True, choices=list(KEYFRAME_MAP.keys()))
    ap.add_argument("--tag", required=True, help="e.g. T1_OpenModel, T2_Diffusion, T3_VSRFace")
    ap.add_argument("--mode", choices=["lut", "optical"], default="optical")
    ap.add_argument("--grain", type=float, default=0.0)
    args = ap.parse_args()
    p = Path(args.input)
    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        fuse_still(p, args.scene, args.tag, mode=args.mode, grain=args.grain)
    else:
        fuse_video(p, args.scene, args.tag, mode=args.mode, grain=args.grain)


if __name__ == "__main__":
    main()
