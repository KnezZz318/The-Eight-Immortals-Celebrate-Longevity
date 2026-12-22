"""Phase 1 v2 Runner: Export 65^3 LUTs, render 4 comparison sheets (v2), and render 5s 25fps clips + benchmarks."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess as sp
import time
import sys
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from apply_cinema_grade import (
    apply_ffmpeg_lut_video,
    apply_optical_cinema_frame,
    apply_optical_video,
    build_lut_table,
    build_preset,
    export_cube_lut,
)

OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics")
C0_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面\对比样片")
BRAIN_DIR = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\125d2bb7-272d-4d18-80ab-76070912b631")
STILLS = OUT_DIR / "stills"
CLIPS = OUT_DIR / "clips"
LUTS = OUT_DIR / "luts"

# (name, c0_mp4, rep_global_f, rep_local_f, clip5s_local_start, clip5s_num_frames, zoom_box)
SCENES = [
    ("seg2_wide",    C0_DIR / "seg2_wide_C0_baseline.mp4",    1450,  175, 125, 125, (420, 320, 820, 720)),
    ("seg3_white",   C0_DIR / "seg3_white_C0_baseline.mp4",   10850, 250, 200, 125, (460, 180, 860, 580)),
    ("seg4_sleeve",  C0_DIR / "seg4_sleeve_C0_baseline.mp4",  17480, 105,  50, 125, (480, 220, 880, 620)),
    ("seg5_closeup", C0_DIR / "seg5_closeup_C0_baseline.mp4", 22120, 120,  75, 125, (540, 100, 940, 500)),
]

def to_u8(arr):
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)

def make_3way_sheet(c0_u8, t4a_u8, t4b_u8, zoom_box, title_prefix, out_path: Path):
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
        (c0_u8,  f"{title_prefix} | C0 Baseline (Original VHS/Spline)"),
        (t4a_u8, "T4A Fast Cinema 65^3 LUT (<45s full film)"),
        (t4b_u8, "T4B Full Optical Despill + Guided De-Bleed + 35mm"),
    ]
    for i, (arr, label) in enumerate(panels):
        im_full = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im_full, (i * tw, 0))
        if i == 0:
            sx, sy = tw / w, th / h
            draw.rectangle([zx0 * sx, zy0 * sy, zx1 * sx, zy1 * sy], outline=(255, 240, 60), width=2)
        draw.rectangle([i * tw, 0, i * tw + 470, 26], fill=(0, 0, 0))
        draw.text((i * tw + 8, 6), label, fill=(255, 255, 255))

        crop = Image.fromarray(arr[zy0:zy1, zx0:zx1]).resize((tw, 480), Image.Resampling.NEAREST)
        canvas.paste(crop, (i * tw, th))
        draw.rectangle([i * tw, th, i * tw + 340, th + 24], fill=(0, 0, 0))
        draw.text((i * tw + 8, th + 5), f"1.33x Pixel Zoom ({cw}x{ch}) - {['C0','T4A','T4B'][i]}", fill=(255, 230, 120))

    canvas.save(out_path, optimize=True)

def make_split_video(c0_mp4: Path, t4a_mp4: Path, t4b_mp4: Path, out_mp4: Path, label: str, c0_start_sec: float):
    """Side-by-side 3-panel real-time 25fps comparison MP4 (1920x480): C0 | T4A Fast LUT | T4B Optical 35mm."""
    ff = "fontfile='C\\:/Windows/Fonts/arial.ttf'"
    fc = (
        f"[0:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=280:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='{label} C0 Original':x=8:y=6:fontsize=16:fontcolor=white[v0];"
        f"[1:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=310:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='T4A Fast Cinema 3D-LUT':x=8:y=6:fontsize=16:fontcolor=0x90EE90[v1];"
        f"[2:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=340:h=26:color=black@0.75:t=fill,"
        f"drawtext={ff}:text='T4B Optical Despill + 35mm':x=8:y=6:fontsize=16:fontcolor=0xFFD700[v2];"
        "[v0][v1][v2]hstack=inputs=3[out]"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{c0_start_sec:.3f}", "-t", "5.000", "-i", str(c0_mp4),
        "-i", str(t4a_mp4),
        "-i", str(t4b_mp4),
        "-filter_complex", fc,
        "-map", "[out]", "-an", "-sn",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "17", "-b:v", "0",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    sp.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--clips-only", action="store_true")
    args = ap.parse_args()

    p_a = build_preset("cinema_emerald", for_ai_sr=False, grain=0.0)
    p_b = build_preset("cinema_prestige", for_ai_sr=False, grain=0.010)
    p_b_nograin = build_preset("cinema_prestige", for_ai_sr=False, grain=0.0)

    lut_a_path = LUTS / "baxian_T4A_cinema_emerald.cube"
    lut_b_path = LUTS / "baxian_T4B_cinema_prestige.cube"

    if not args.clips_only:
        t0 = time.perf_counter()
        export_cube_lut(lut_a_path, p_a, size=65, title="Baxian_T4A_Cinema_Emerald_v2")
        export_cube_lut(lut_b_path, p_b, size=65, title="Baxian_T4B_Cinema_Prestige_v2")
        lut_a_tbl = build_lut_table(p_a, size=65)
        lut_b_tbl = build_lut_table(p_b, size=65)
        print(f"Built & exported v2 65^3 LUTs in {time.perf_counter()-t0:.2f}s")

        for name, _, fidx, _, _, _, zbox in SCENES:
            raw_p = STILLS / f"raw_{name}_f{fidx}.png"
            rgb = np.asarray(Image.open(raw_p).convert("RGB"), dtype=np.float32) / 255.0

            t1 = time.perf_counter()
            out_a = apply_optical_cinema_frame(rgb, p_a, frame_seed=fidx, enable_spatial=False, lut_cache=lut_a_tbl)
            dt_a = time.perf_counter() - t1

            t2 = time.perf_counter()
            out_b = apply_optical_cinema_frame(rgb, p_b, frame_seed=fidx, enable_spatial=True, lut_cache=lut_b_tbl)
            dt_b = time.perf_counter() - t2

            c0_u8, a_u8, b_u8 = to_u8(rgb), to_u8(out_a), to_u8(out_b)
            Image.fromarray(a_u8).save(STILLS / f"T4A_v2_{name}_f{fidx}.png")
            Image.fromarray(b_u8).save(STILLS / f"T4B_v2_{name}_f{fidx}.png")

            sheet_p = STILLS / f"CMP_v2_{name}_f{fidx}_C0_T4A_T4B.png"
            make_3way_sheet(c0_u8, a_u8, b_u8, zbox, f"{name} f{fidx}", sheet_p)
            shutil.copy2(sheet_p, BRAIN_DIR / sheet_p.name)
            print(f"[{name} f{fidx}] T4A_LUT={dt_a*1000:.0f}ms | T4B_Optical={dt_b*1000:.0f}ms -> {sheet_p.name}")

            if name == "seg5_closeup":
                out_ng = apply_optical_cinema_frame(rgb, p_b_nograin, frame_seed=fidx, enable_spatial=True, lut_cache=lut_b_tbl)
                Image.fromarray(to_u8(out_ng)).save(STILLS / f"T4B_v2_nograin_{name}_f{fidx}.png")

    if not args.stills_only:
        metrics = {}
        for name, c0_mp4, fidx, _, st_f, nf, _ in SCENES:
            st_sec = st_f / 25.0
            out_t4a = CLIPS / f"{name}_T4A_fast_lut.mp4"
            out_t4b = CLIPS / f"{name}_T4B_optical_35mm.mp4"
            out_3way = CLIPS / f"{name}_3way_C0_T4A_T4B.mp4"

            dt_a = apply_ffmpeg_lut_video(
                c0_mp4, out_t4a, lut_a_path,
                start_sec=st_sec, duration_sec=nf / 25.0,
                cas_strength=0.18, chromanr_thres=14.0, grain_allf=0, cq=16,
            )
            fps_a = nf / max(dt_a, 1e-6)
            eta_a_sec = 25701.0 / fps_a

            n_b, dt_b = apply_optical_video(
                c0_mp4, out_t4b, p_b,
                start_frame=st_f, num_frames=nf, cq=16, workers=12,
            )
            fps_b = n_b / max(dt_b, 1e-6)
            eta_b_sec = 25701.0 / fps_b

            make_split_video(c0_mp4, out_t4a, out_t4b, out_3way, name, st_sec)

            metrics[name] = {
                "frames": nf,
                "T4A_ffmpeg_lut_sec": round(dt_a, 2),
                "T4A_fps": round(fps_a, 1),
                "T4A_full_film_25701f_eta_sec": round(eta_a_sec, 1),
                "T4B_optical_8proc_sec": round(dt_b, 2),
                "T4B_8proc_fps": round(fps_b, 2),
                "T4B_full_film_8proc_min": round(eta_b_sec / 60.0, 1),
            }
            print(f"[CLIP {name}] T4A: {dt_a:.2f}s ({fps_a:.1f} fps, full film ~{eta_a_sec:.0f}s) | "
                  f"T4B(8-proc): {dt_b:.2f}s ({fps_b:.2f} fps, full film ~{eta_b_sec/60.0:.1f} min)")

        (OUT_DIR / "phase1_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("Saved phase1_metrics.json")

if __name__ == "__main__":
    main()
