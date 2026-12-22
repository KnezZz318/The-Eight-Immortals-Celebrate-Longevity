"""Render Bright-Stage Faithful (v4) 65^3 LUT, 4 comparison sheets, and verify ΔY_curtain ≈ 0.000!"""
from pathlib import Path
import json
import shutil
import sys
import time
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from apply_cinema_grade import (
    apply_bright_optical_frame,
    build_lut_table,
    build_preset,
    export_cube_lut,
    rgb_to_hsv,
)

OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics")
BRAIN_DIR = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\125d2bb7-272d-4d18-80ab-76070912b631")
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

def make_3way_sheet(c0_u8, lut_u8, opt_u8, zoom_box, title_prefix, out_path: Path):
    h, w, _ = c0_u8.shape
    tw, th = 640, 480
    x0, y0, x1, y1 = zoom_box
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cw, ch = 480, 360
    zx0 = max(0, min(w - cw, cx - cw // 2))
    zy0 = max(0, min(h - ch, cy - ch // 2))
    zx1, zy1 = zx0 + cw, zy0 + ch

    canvas = Image.new("RGB", (tw * 3, th + 480), (14, 14, 16))
    draw = ImageDraw.Draw(canvas)
    panels = [
        (c0_u8,  f"{title_prefix} | C0 Original Bright Stage"),
        (lut_u8, "T4_Bright LUT (dY_curt=0, FG edge despill + hi-protect)"),
        (opt_u8, "T4_Bright Optical (+ Guided De-Bleed + Clean Clarity)"),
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
        draw.rectangle([i * tw, th, i * tw + 340, th + 24], fill=(0, 0, 0))
        draw.text((i * tw + 8, th + 5), f"1.33x Zoom ({cw}x{ch}) - {['C0','Bright-LUT','Bright-Optical'][i]}", fill=(255, 230, 120))

    canvas.save(out_path, optimize=True)

def main():
    p = build_preset("bright_faithful", for_ai_sr=False, grain=0.0)
    lut_path = LUTS / "baxian_T4_bright_faithful.cube"
    t0 = time.perf_counter()
    export_cube_lut(lut_path, p, size=65, title="Baxian_T4_BrightStage_Faithful_v4")
    lut_tbl = build_lut_table(p, size=65)
    print(f"Exported Bright-Stage 65^3 LUT in {time.perf_counter()-t0:.2f}s -> {lut_path.name}")

    checks = {}
    for name, fidx, zbox in SCENES:
        rgb = np.asarray(Image.open(STILLS / f"raw_{name}_f{fidx}.png").convert("RGB"), dtype=np.float32) / 255.0
        out_lut = apply_bright_optical_frame(rgb, p, frame_seed=fidx, enable_spatial=False, lut_cache=lut_tbl)
        out_opt = apply_bright_optical_frame(rgb, p, frame_seed=fidx, enable_spatial=True, lut_cache=lut_tbl)

        # Measure ΔY_curtain quantitatively!
        h0, s0, _ = rgb_to_hsv(rgb)
        y0 = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        y_lut = 0.2126 * out_lut[..., 0] + 0.7152 * out_lut[..., 1] + 0.0722 * out_lut[..., 2]
        y_opt = 0.2126 * out_opt[..., 0] + 0.7152 * out_opt[..., 1] + 0.0722 * out_opt[..., 2]
        curt_m = (h0 >= 145) & (h0 <= 178) & (s0 >= 0.55) & (y0 >= 0.20)
        dy_lut = float(np.median(y_lut[curt_m]) - np.median(y0[curt_m]))
        dy_opt = float(np.median(y_opt[curt_m]) - np.median(y0[curt_m]))
        checks[name] = {
            "curtain_Y_C0": round(float(np.median(y0[curt_m])), 4),
            "curtain_Y_LUT": round(float(np.median(y_lut[curt_m])), 4),
            "curtain_Y_OPT": round(float(np.median(y_opt[curt_m])), 4),
            "dY_curtain_LUT": round(dy_lut, 5),
            "dY_curtain_OPT": round(dy_opt, 5),
        }

        c0_u8, lut_u8, opt_u8 = to_u8(rgb), to_u8(out_lut), to_u8(out_opt)
        Image.fromarray(lut_u8).save(STILLS / f"T4_bright_lut_{name}_f{fidx}.png")
        Image.fromarray(opt_u8).save(STILLS / f"T4_bright_opt_{name}_f{fidx}.png")

        sheet_p = STILLS / f"CMP_v4_bright_{name}_f{fidx}.png"
        make_3way_sheet(c0_u8, lut_u8, opt_u8, zbox, f"{name} f{fidx}", sheet_p)
        shutil.copy2(sheet_p, BRAIN_DIR / sheet_p.name)
        print(f"[{name} f{fidx}] Curtain Y: C0={checks[name]['curtain_Y_C0']:.4f} | "
              f"LUT={checks[name]['curtain_Y_LUT']:.4f} (dY={dy_lut:+.5f}) | "
              f"OPT={checks[name]['curtain_Y_OPT']:.4f} (dY={dy_opt:+.5f})")

    (OUT_DIR / "bright_stage_verify.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
