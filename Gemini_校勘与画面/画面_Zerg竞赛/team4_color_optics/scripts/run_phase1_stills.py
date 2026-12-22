"""Run Phase 1 stills audit on the 4 core tournament scenes: C0 vs T4A (Fast LUT) vs T4B (Full Optical + 35mm)."""
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from apply_cinema_grade import (
    apply_optical_cinema_frame,
    build_preset,
    export_cube_lut,
)

OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics")
STILLS = OUT_DIR / "stills"
LUTS = OUT_DIR / "luts"

SCENES = [
    ("seg2_wide",    1450,  (420, 320, 820, 720)),
    ("seg3_white",   10850, (460, 180, 860, 580)),
    ("seg4_sleeve",  17480, (480, 220, 880, 620)),
    ("seg5_closeup", 22120, (540, 100, 940, 500)),
]

def to_u8(arr):
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)

def make_3way_sheet(c0_u8, t4a_u8, t4b_u8, zoom_box, title_prefix, out_path: Path):
    h, w, _ = c0_u8.shape
    # Top row: 3 full frames scaled to 640x480 each => 1920x480
    tw, th = 640, 480
    # Bottom row: 3 1:1 zooms (400x400 -> scaled cleanly to 640x640? No, 1:1 native 400x400 centered or 640x480 crop!)
    # Use 640x480 native 1:1 crop centered on zoom_box center so ZERO scaling blur in bottom zoom row!
    x0, y0, x1, y1 = zoom_box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cw, ch = 480, 420
    zx0 = max(0, min(w - cw, cx - cw // 2))
    zy0 = max(0, min(h - ch, cy - ch // 2))
    zx1, zy1 = zx0 + cw, zy0 + ch

    canvas = Image.new("RGB", (tw * 3, th + 480), (14, 14, 16))
    draw = ImageDraw.Draw(canvas)

    panels = [
        (c0_u8,  f"{title_prefix} | C0 Baseline (Original)"),
        (t4a_u8, "T4A Fast Cinema 3D-LUT (<45s full film)"),
        (t4b_u8, "T4B Full Optical Despill + Guided De-Bleed + 35mm"),
    ]

    for i, (arr, label) in enumerate(panels):
        im_full = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im_full, (i * tw, 0))
        if i == 0:
            # Yellow zoom box on C0
            sx, sy = tw / w, th / h
            draw.rectangle([zx0 * sx, zy0 * sy, zx1 * sx, zy1 * sy], outline=(255, 240, 60), width=2)
        draw.rectangle([i * tw, 0, i * tw + 460, 26], fill=(0, 0, 0))
        draw.text((i * tw + 8, 6), label, fill=(255, 255, 255))

        # Bottom row: 1:1 pixel zoom (upscaled 1.33x nearest-free or clean 640x480? Better: exact 640x480 crop at 1:1 pixels!)
        # Actually exact 1:1 crop of 640x480 centered on (cx, cy)! Let's do true 1:1 pixels (or 1.5x zoom for closeup inspection)!
        # Let's do crisp 1.33x bicubic on 480x360 -> 640x480 so details are HUGE and unmistakably readable!
        crop = Image.fromarray(arr[zy0:zy1, zx0:zx1]).resize((tw, 480), Image.Resampling.NEAREST)
        canvas.paste(crop, (i * tw, th))
        draw.rectangle([i * tw, th, i * tw + 300, th + 24], fill=(0, 0, 0))
        draw.text((i * tw + 8, th + 5), f"Zoom ({cw}x{ch} native pixels) - {['C0','T4A','T4B'][i]}", fill=(255, 230, 120))

    canvas.save(out_path, optimize=True)

def main():
    p_a = build_preset("cinema_balanced", for_ai_sr=False, grain=0.0)
    p_b = build_preset("cinema_dramatic", for_ai_sr=False, grain=0.013)

    t0 = time.perf_counter()
    lut_a = export_cube_lut(LUTS / "baxian_T4A_cinema_balanced.cube", p_a, size=65, title="Baxian_T4A_Cinema_Balanced")
    lut_b = export_cube_lut(LUTS / "baxian_T4B_cinema_dramatic.cube", p_b, size=65, title="Baxian_T4B_Cinema_Dramatic")
    print(f"Exported 65^3 LUTs in {time.perf_counter()-t0:.2f}s: {lut_a.name}, {lut_b.name}")

    for name, fidx, zbox in SCENES:
        raw_p = STILLS / f"raw_{name}_f{fidx}.png"
        rgb = np.asarray(Image.open(raw_p).convert("RGB"), dtype=np.float32) / 255.0

        t1 = time.perf_counter()
        out_a = apply_optical_cinema_frame(rgb, p_a, frame_seed=fidx, enable_spatial=False)
        dt_a = time.perf_counter() - t1

        t2 = time.perf_counter()
        out_b = apply_optical_cinema_frame(rgb, p_b, frame_seed=fidx, enable_spatial=True)
        dt_b = time.perf_counter() - t2

        c0_u8, a_u8, b_u8 = to_u8(rgb), to_u8(out_a), to_u8(out_b)
        Image.fromarray(a_u8).save(STILLS / f"T4A_{name}_f{fidx}.png")
        Image.fromarray(b_u8).save(STILLS / f"T4B_{name}_f{fidx}.png")

        sheet_p = STILLS / f"CMP_v1_{name}_f{fidx}_C0_T4A_T4B.png"
        make_3way_sheet(c0_u8, a_u8, b_u8, zbox, f"{name} f{fidx}", sheet_p)
        print(f"[{name} f{fidx}] T4A pointwise={dt_a*1000:.0f}ms | T4B optical={dt_b*1000:.0f}ms -> {sheet_p.name}")

if __name__ == "__main__":
    main()
