import json
import math
from pathlib import Path
import av
import numpy as np
from scipy import signal
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d\scratch")
BRAIN = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d")
OUT_PIC = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面")
OUT_STILLS = OUT_PIC / "同帧对照"
OUT_STILLS.mkdir(parents=True, exist_ok=True)

P15_PATH = Path(r"E:\~Video\八仙庆寿\八仙庆寿 高质版\176699367-1-160.mp4")
MKV_PATH = SCRATCH / "base_clean.mkv"

FPS = 25
SEGMENTS = [
    ("seg1_pan",     "00:12-00:20",  300,   500,  380),
    ("seg2_wide",    "00:51-01:06", 1275,  1650, 1450),
    ("seg3_white",   "07:04-07:25", 10600, 11125, 10850),
    ("seg4_sleeve",  "11:35-11:45", 17375, 17625, 17480),
    ("seg5_closeup", "14:40-14:50", 22000, 22250, 22120),
    ("seg6_damage",  "15:28-15:34", 23200, 23350, 23275),
    ("seg7_unison",  "16:53-17:02", 25325, 25550, 25440),
]

DROPOUTS = [
    ("d1_336_350",     336,   350,   341),
    ("d2_3118",       3118,  3118,  3118),
    ("d3_19644",     19644, 19644, 19644),
    ("d4_21866",     21866, 21866, 21866),
    ("d5_23269_23286",23269, 23286, 23275),
]


def read_yuv_frames(video_path: Path, start_idx: int, end_idx: int):
    """Read exact zero-based frames [start_idx, end_idx] inclusive as Y, U, V uint8 arrays."""
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    # Seek slightly before start_idx
    seek_sec = max(0.0, (start_idx - 75) / FPS)
    container.seek(int(seek_sec * av.time_base))
    tb = float(stream.time_base)
    frames = {}
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        idx = int(round(frame.pts * tb * FPS))
        if idx < start_idx:
            continue
        if idx > end_idx:
            break
        h, w = frame.height, frame.width
        y = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(h, frame.planes[0].line_size)[:, :w].copy()
        u = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(h // 2, frame.planes[1].line_size)[:, :w // 2].copy()
        v = np.frombuffer(frame.planes[2], dtype=np.uint8).reshape(h // 2, frame.planes[2].line_size)[:, :w // 2].copy()
        frames[idx] = (y, u, v)
    container.close()
    ordered = [frames[i] for i in range(start_idx, end_idx + 1) if i in frames]
    missing = [i for i in range(start_idx, end_idx + 1) if i not in frames]
    if missing:
        raise RuntimeError(f"Missing frames in {video_path.name}: {missing[:10]} (total {len(missing)})")
    return ordered


def yuv420_to_rgb(y, u, v, matrix="bt709"):
    """Exact limited-range YUV420p -> RGB uint8 conversion."""
    H, W = y.shape
    u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)[:H, :W].astype(np.float32)
    v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)[:H, :W].astype(np.float32)
    yf = (y.astype(np.float32) - 16.0) * (255.0 / 219.0)
    cb = (u_up - 128.0) * (255.0 / 224.0)
    cr = (v_up - 128.0) * (255.0 / 224.0)
    if matrix == "bt709":
        r = yf + 1.5748 * cr
        g = yf - 0.187324 * cb - 0.468124 * cr
        b = yf + 1.8556 * cb
    else:  # bt601 / bt470bg
        r = yf + 1.402 * cr
        g = yf - 0.344136 * cb - 0.714136 * cr
        b = yf + 1.772 * cb
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def find_curtain_mask_420(y_stack, u_stack, v_stack, matrix="bt709"):
    """
    Find stable green-curtain pixels at chroma (H/2, W/2) resolution:
    1) Median across segment is clearly green velvet curtain (low Cr/V, below-neutral Cb/U, moderate Y)
    2) Temporally stable across segment (low temporal std in Y) so moving foreground is excluded
    3) Upper 65% of frame where curtain resides
    """
    T, Hc, Wc = u_stack.shape
    # Downsample Y to chroma grid
    y_ds = y_stack[:, 0::2, 0::2].astype(np.float32)
    u_f = u_stack.astype(np.float32)
    v_f = v_stack.astype(np.float32)

    y_med = np.median(y_ds, axis=0)
    u_med = np.median(u_f, axis=0)
    v_med = np.median(v_f, axis=0)
    y_tstd = np.std(y_ds, axis=0)

    # Convert median to approximate RGB to find true green curtain reliably across both matrices
    yf = (y_med - 16.0) * (255.0 / 219.0)
    cb = (u_med - 128.0) * (255.0 / 224.0)
    cr = (v_med - 128.0) * (255.0 / 224.0)
    if matrix == "bt709":
        r = yf + 1.5748 * cr
        g = yf - 0.187324 * cb - 0.468124 * cr
        b = yf + 1.8556 * cb
    else:
        r = yf + 1.402 * cr
        g = yf - 0.344136 * cb - 0.714136 * cr
        b = yf + 1.772 * cb

    # Green velvet curtain: G significantly > R and G > B, not blown white, not crushed black
    green = (g - r > 14.0) & (g - b > 6.0) & (y_med > 32.0) & (y_med < 200.0)
    upper = np.zeros_like(green)
    upper[int(Hc * 0.04):int(Hc * 0.72), int(Wc * 0.04):int(Wc * 0.96)] = True

    cand = green & upper
    if cand.sum() < 200:
        cand = (g - r > 8.0) & (g - b > 2.0) & (y_med > 25.0) & (y_med < 210.0) & upper

    # Keep the most temporally stable 50% of green curtain pixels (excludes moving heads/sleeves/pan edge)
    if cand.sum() > 200:
        thresh = np.percentile(y_tstd[cand], 50)
        stable = cand & (y_tstd <= max(thresh, 6.0))
    else:
        stable = cand
    return stable


def measure_h_line_jitter(y_stack, mask_420):
    """
    Estimate VHS-style horizontal line-to-line jitter:
    For consecutive frames, measure row-wise horizontal shift residual on stable background rows
    via phase/cross-correlation of horizontal gradient, then compute row-to-row jitter std.
    """
    T, H, W = y_stack.shape
    # Sample up to 60 pairs
    step = max(1, (T - 1) // 60)
    row_jitter_stds = []
    # Upsample mask vertically
    mask_y = np.repeat(np.repeat(mask_420, 2, axis=0), 2, axis=1)[:H, :W]
    # Focus on rows with decent horizontal gradient (curtain folds or background edges)
    gx_ref = np.diff(y_stack[0].astype(np.float32), axis=1)
    row_energy = np.mean(np.abs(gx_ref), axis=1)
    good_rows = np.where((row_energy > 1.2) & (np.arange(H) > int(H * 0.08)) & (np.arange(H) < int(H * 0.75)))[0]
    if len(good_rows) < 20:
        return 0.0
    # Subsample 80 rows evenly
    rows = good_rows[np.linspace(0, len(good_rows) - 1, min(80, len(good_rows)), dtype=int)]
    x0, x1 = int(W * 0.08), int(W * 0.92)
    for t in range(0, T - 1, step):
        a = y_stack[t, rows, x0:x1].astype(np.float32)
        b = y_stack[t + 1, rows, x0:x1].astype(np.float32)
        # Skip if strong motion/pan (large global MAD)
        if np.mean(np.abs(b - a)) > 5.0:
            continue
        # Subpixel horizontal shift per row using optical flow 1D: dx = -sum(It * Ix) / sum(Ix^2)
        ix = 0.5 * (a[:, 2:] - a[:, :-2])
        it = b[:, 1:-1] - a[:, 1:-1]
        denom = np.sum(ix * ix, axis=1) + 1e-4
        dx = -np.sum(it * ix, axis=1) / denom
        dx = np.clip(dx, -3.0, 3.0)
        # Remove global frame pan (median dx across rows) -> pure line-to-line wobble!
        wobble = dx - np.median(dx)
        row_jitter_stds.append(float(np.std(wobble)))
    return float(np.median(row_jitter_stds)) if row_jitter_stds else 0.0


def measure_combing(y_stack):
    """
    Measure residual interlacing/combing on moving pixels:
    Compare vertical alternating-line comb metric |2*Y[y] - Y[y-1] - Y[y+1]| vs normal vertical diff
    specifically where temporal difference |Y_t - Y_{t-1}| > 12 (moving areas).
    Also report ratio of comb energy on moving pixels vs static pixels.
    """
    T, H, W = y_stack.shape
    step = max(1, (T - 1) // 40)
    comb_mov_list = []
    comb_stat_list = []
    comb_high_frac_list = []
    for t in range(1, T, step):
        cur = y_stack[t].astype(np.float32)
        prev = y_stack[t - 1].astype(np.float32)
        diff = np.abs(cur[1:-1, :] - prev[1:-1, :])
        # Classic combing: (cur[y] - cur[y-1]) * (cur[y] - cur[y+1]) > 0 (alternating teeth)
        d_up = cur[1:-1, :] - cur[:-2, :]
        d_dn = cur[1:-1, :] - cur[2:, :]
        teeth = np.where((d_up * d_dn) > 0, np.minimum(np.abs(d_up), np.abs(d_dn)), 0.0)
        mov = diff > 10.0
        stat = diff < 3.0
        if mov.sum() > 200:
            comb_mov_list.append(float(np.mean(teeth[mov])))
            comb_high_frac_list.append(float(np.mean(teeth[mov] > 8.0)))
        if stat.sum() > 200:
            comb_stat_list.append(float(np.mean(teeth[stat])))
    return {
        "teeth_moving_mean": round(float(np.mean(comb_mov_list)), 3) if comb_mov_list else 0.0,
        "teeth_static_mean": round(float(np.mean(comb_stat_list)), 3) if comb_stat_list else 0.0,
        "teeth_moving_gt8_pct": round(100.0 * float(np.mean(comb_high_frac_list)), 3) if comb_high_frac_list else 0.0,
    }


def analyze_segment(name, frames, matrix="bt709"):
    T = len(frames)
    y_stack = np.stack([f[0] for f in frames], axis=0)
    u_stack = np.stack([f[1] for f in frames], axis=0)
    v_stack = np.stack([f[2] for f in frames], axis=0)

    # 1. Global frame-to-frame Y MAD, duplicate detection, sudden tear/jump detection
    f2f_y = np.mean(np.abs(y_stack[1:].astype(np.float32) - y_stack[:-1].astype(np.float32)), axis=(1, 2))
    f2f_u = np.mean(np.abs(u_stack[1:].astype(np.float32) - u_stack[:-1].astype(np.float32)), axis=(1, 2))
    f2f_v = np.mean(np.abs(v_stack[1:].astype(np.float32) - v_stack[:-1].astype(np.float32)), axis=(1, 2))

    exact_dups = int(np.sum(f2f_y < 0.05))
    near_dups = int(np.sum(f2f_y < 0.30))

    # Row-wise frame-to-frame anomaly (detects partial horizontal tearing / VHS dropout lines)
    row_f2f = np.mean(np.abs(y_stack[1:].astype(np.float32) - y_stack[:-1].astype(np.float32)), axis=2)  # (T-1, H)
    # Compare each row to its frame median
    row_med = np.median(row_f2f, axis=1, keepdims=True)
    row_excess = row_f2f - row_med
    max_row_tear_spike = float(np.max(row_excess))
    tear_frames = int(np.sum(np.max(row_excess, axis=1) > 20.0))

    # 2. Stable green-curtain ROI curves
    mask = find_curtain_mask_420(y_stack, u_stack, v_stack, matrix=matrix)
    y_ds = y_stack[:, 0::2, 0::2].astype(np.float32)
    u_f = u_stack.astype(np.float32)
    v_f = v_stack.astype(np.float32)

    curtain_px = int(mask.sum())
    if curtain_px > 50:
        c_y = np.mean(y_ds[:, mask], axis=1)
        c_u = np.mean(u_f[:, mask], axis=1)
        c_v = np.mean(v_f[:, mask], axis=1)
        # Pixel-level temporal noise inside stable curtain ROI (frame-to-frame pixel MAD)
        c_px_t_y = float(np.mean(np.abs(y_ds[1:, mask] - y_ds[:-1, mask])))
        c_px_t_u = float(np.mean(np.abs(u_f[1:, mask] - u_f[:-1, mask])))
        c_px_t_v = float(np.mean(np.abs(v_f[1:, mask] - v_f[:-1, mask])))
        # Spatial blotchiness (std of U and V inside curtain per frame)
        c_sp_std_y = float(np.mean(np.std(y_ds[:, mask], axis=1)))
        c_sp_std_u = float(np.mean(np.std(u_f[:, mask], axis=1)))
        c_sp_std_v = float(np.mean(np.std(v_f[:, mask], axis=1)))
    else:
        c_y = np.mean(y_ds, axis=(1, 2))
        c_u = np.mean(u_f, axis=(1, 2))
        c_v = np.mean(v_f, axis=(1, 2))
        c_px_t_y = c_px_t_u = c_px_t_v = 0.0
        c_sp_std_y = c_sp_std_u = c_sp_std_v = 0.0

    # High-frequency flicker: 2nd difference RMS: x[t] - 0.5*(x[t-1]+x[t+1])
    def hf_flicker(arr):
        if len(arr) < 3:
            return 0.0
        d2 = arr[1:-1] - 0.5 * (arr[:-2] + arr[2:])
        return float(np.sqrt(np.mean(d2 ** 2)))

    def band_rms(arr, f_lo, f_hi):
        arr0 = arr - np.mean(arr)
        freqs = np.fft.rfftfreq(len(arr0), d=1.0 / FPS)
        spec = np.abs(np.fft.rfft(arr0)) / len(arr0)
        sel = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(sel):
            return 0.0
        # Parseval RMS for one-sided spectrum
        return float(np.sqrt(2.0 * np.sum(spec[sel] ** 2)))

    # 3. Horizontal line jitter
    h_jitter = measure_h_line_jitter(y_stack, mask)

    # 4. Residual combing
    combing = measure_combing(y_stack)

    # 5. Range / clipping check
    y_p01, y_p99 = np.percentile(y_stack[::5], [0.5, 99.5])
    u_p01, u_p99 = np.percentile(u_stack[::5], [0.5, 99.5])
    v_p01, v_p99 = np.percentile(v_stack[::5], [0.5, 99.5])

    return {
        "n_frames": T,
        "curtain_mask_px_420": curtain_px,
        "f2f_y_mean": round(float(np.mean(f2f_y)), 3),
        "f2f_y_max": round(float(np.max(f2f_y)), 3),
        "f2f_u_mean": round(float(np.mean(f2f_u)), 3),
        "f2f_v_mean": round(float(np.mean(f2f_v)), 3),
        "exact_dups_lt0.05": exact_dups,
        "near_dups_lt0.30": near_dups,
        "max_row_tear_spike": round(max_row_tear_spike, 2),
        "tear_frames_gt20": tear_frames,
        "curtain_y_mean": round(float(np.mean(c_y)), 2),
        "curtain_u_mean": round(float(np.mean(c_u)), 2),
        "curtain_v_mean": round(float(np.mean(c_v)), 2),
        "curtain_y_hf_flicker": round(hf_flicker(c_y), 4),
        "curtain_u_hf_flicker": round(hf_flicker(c_u), 4),
        "curtain_v_hf_flicker": round(hf_flicker(c_v), 4),
        "curtain_y_rms_1_5hz": round(band_rms(c_y, 1.0, 5.0), 4),
        "curtain_y_rms_5_12hz": round(band_rms(c_y, 5.0, 12.5), 4),
        "curtain_u_rms_1_5hz": round(band_rms(c_u, 1.0, 5.0), 4),
        "curtain_u_rms_5_12hz": round(band_rms(c_u, 5.0, 12.5), 4),
        "curtain_v_rms_1_5hz": round(band_rms(c_v, 1.0, 5.0), 4),
        "curtain_v_rms_5_12hz": round(band_rms(c_v, 5.0, 12.5), 4),
        "curtain_px_t_mad_y": round(c_px_t_y, 3),
        "curtain_px_t_mad_u": round(c_px_t_u, 3),
        "curtain_px_t_mad_v": round(c_px_t_v, 3),
        "curtain_sp_std_y": round(c_sp_std_y, 2),
        "curtain_sp_std_u": round(c_sp_std_u, 2),
        "curtain_sp_std_v": round(c_sp_std_v, 2),
        "h_line_jitter_px": round(h_jitter, 4),
        "combing": combing,
        "range_y_p05_p995": [round(float(y_p01), 1), round(float(y_p99), 1)],
        "range_u_p05_p995": [round(float(u_p01), 1), round(float(u_p99), 1)],
        "range_v_p05_p995": [round(float(v_p01), 1), round(float(v_p99), 1)],
        "_curves": {"y": c_y.tolist(), "u": c_u.tolist(), "v": c_v.tolist()},
    }


def main():
    results = {"segments": {}, "dropouts": {}}
    curves_plot = {}

    # 1. Analyze 7 segments
    seg_tiles = []
    for name, tc, s, e, rep_f in SEGMENTS:
        print(f"Analyzing {name} ({tc}, frames {s}-{e})...", flush=True)
        p15_frames = read_yuv_frames(P15_PATH, s, e)
        mkv_frames = read_yuv_frames(MKV_PATH, s, e)

        m_p15 = analyze_segment(name, p15_frames, matrix="bt601")
        m_mkv = analyze_segment(name, mkv_frames, matrix="bt709")
        curves_plot[name] = (tc, m_p15.pop("_curves"), m_mkv.pop("_curves"))
        results["segments"][name] = {"timecode": tc, "start": s, "end": e, "rep_frame": rep_f, "p15": m_p15, "mkv": m_mkv}

        # Prepare representative frame side-by-side (crop P15 to 608x456 matching grade.py geometry for fair visual comparison)
        idx_off = rep_f - s
        py, pu, pv = p15_frames[idx_off]
        my, mu, mv = mkv_frames[idx_off]
        p_rgb = yuv420_to_rgb(py, pu, pv, matrix="bt601")
        # Crop P15 identically to grade.py: crop=640:470:0:0 then crop=608:456:16:14 -> y:14..470, x:16..624
        p_crop = p_rgb[14:470, 16:624]
        p_img = Image.fromarray(p_crop).resize((640, 480), Image.Resampling.BICUBIC)
        m_rgb = yuv420_to_rgb(my, mu, mv, matrix="bt709")
        m_img = Image.fromarray(m_rgb).resize((640, 480), Image.Resampling.LANCZOS)
        # Also 1:1 center-top crop (320x480) from MKV 1280x960 for sharp inspection of curtain+face edge
        m_full = Image.fromarray(m_rgb)
        crop_box = (480, 140, 800, 620)
        m_zoom = m_full.crop(crop_box)
        p_full_up = Image.fromarray(p_crop).resize((1280, 960), Image.Resampling.BICUBIC)
        p_zoom = p_full_up.crop(crop_box)

        row_img = Image.new("RGB", (640 + 640 + 320 + 320, 480))
        row_img.paste(p_img, (0, 0))
        row_img.paste(m_img, (640, 0))
        row_img.paste(p_zoom, (1280, 0))
        row_img.paste(m_zoom, (1600, 0))
        draw = ImageDraw.Draw(row_img)
        draw.rectangle([0, 0, 560, 28], fill=(0, 0, 0))
        draw.text((8, 6), f"{name} ({tc}) f={rep_f} | P15 Original (608x456 crop)", fill=(255, 255, 160))
        draw.rectangle([640, 0, 1200, 28], fill=(0, 0, 0))
        draw.text((648, 6), f"MKV Base (1280x960 BT.709)", fill=(160, 255, 160))
        draw.rectangle([1280, 0, 1590, 28], fill=(0, 0, 0))
        draw.text((1288, 6), f"P15 1:1 Zoom", fill=(255, 220, 160))
        draw.rectangle([1600, 0, 1910, 28], fill=(0, 0, 0))
        draw.text((1608, 6), f"MKV 1:1 Zoom", fill=(160, 255, 220))
        seg_tiles.append(row_img)

    # Save 7-segment contact sheet (split into 2 sheets so resolution is easy to read visually)
    sheet1 = Image.new("RGB", (1920, 480 * 4))
    for i in range(4):
        sheet1.paste(seg_tiles[i], (0, i * 480))
    sheet1.save(OUT_STILLS / "S1_forensics_p15_vs_mkv_part1.png")
    sheet1.save(BRAIN / "S1_forensics_p15_vs_mkv_part1.png")

    sheet2 = Image.new("RGB", (1920, 480 * 3))
    for i in range(3):
        sheet2.paste(seg_tiles[4 + i], (0, i * 480))
    sheet2.save(OUT_STILLS / "S1_forensics_p15_vs_mkv_part2.png")
    sheet2.save(BRAIN / "S1_forensics_p15_vs_mkv_part2.png")

    # 2. Check all 5 dropout zones
    drop_tiles = []
    for dname, ds, de, df in DROPOUTS:
        print(f"Checking dropout {dname} (frames {ds}-{de}, inspect {df})...", flush=True)
        p_fr = read_yuv_frames(P15_PATH, ds - 1, de + 1)
        m_fr = read_yuv_frames(MKV_PATH, ds - 1, de + 1)
        # Compute max row tear spike across the dropout range
        p_y = np.stack([f[0] for f in p_fr], axis=0).astype(np.float32)
        m_y = np.stack([f[0] for f in m_fr], axis=0).astype(np.float32)
        p_row_diff = np.mean(np.abs(p_y[1:] - p_y[:-1]), axis=2)
        m_row_diff = np.mean(np.abs(m_y[1:] - m_y[:-1]), axis=2)
        p_spike = float(np.max(p_row_diff - np.median(p_row_diff, axis=1, keepdims=True)))
        m_spike = float(np.max(m_row_diff - np.median(m_row_diff, axis=1, keepdims=True)))
        results["dropouts"][dname] = {
            "range": [ds, de],
            "inspect_frame": df,
            "p15_max_row_spike": round(p_spike, 2),
            "mkv_max_row_spike": round(m_spike, 2),
            "repaired_confirmed": bool(m_spike < p_spike * 0.5 or m_spike < 15.0),
        }
        off = df - (ds - 1)
        prgb = yuv420_to_rgb(*p_fr[off], matrix="bt601")[14:470, 16:624]
        mrgb = yuv420_to_rgb(*m_fr[off], matrix="bt709")
        pimg = Image.fromarray(prgb).resize((640, 480), Image.Resampling.BICUBIC)
        mimg = Image.fromarray(mrgb).resize((640, 480), Image.Resampling.LANCZOS)
        row = Image.new("RGB", (1280, 480))
        row.paste(pimg, (0, 0))
        row.paste(mimg, (640, 0))
        draw = ImageDraw.Draw(row)
        draw.rectangle([0, 0, 560, 28], fill=(0, 0, 0))
        draw.text((8, 6), f"{dname} f={df} | P15 Orig (row spike={p_spike:.1f})", fill=(255, 160, 160))
        draw.rectangle([640, 0, 1200, 28], fill=(0, 0, 0))
        draw.text((648, 6), f"MKV Base Repaired (row spike={m_spike:.1f})", fill=(160, 255, 160))
        drop_tiles.append(row)

    dsheet = Image.new("RGB", (1280, 480 * 5))
    for i, r in enumerate(drop_tiles):
        dsheet.paste(r, (0, i * 480))
    dsheet.save(OUT_STILLS / "S1_dropout_5zones_p15_vs_mkv.png")
    dsheet.save(BRAIN / "S1_dropout_5zones_p15_vs_mkv.png")

    # 3. Plot Curtain Y/Cb/Cr curves and FFT spectra across all 7 segments
    fig, axes = plt.subplots(7, 4, figsize=(20, 22), constrained_layout=True)
    for row_i, (name, tc, s, e, rep_f) in enumerate(SEGMENTS):
        _, c_p15, c_mkv = curves_plot[name]
        t_axis = np.arange(len(c_mkv["y"])) / FPS
        for col_i, (ch, label) in enumerate([("y", "Curtain Y (Luma)"), ("u", "Curtain Cb (U)"), ("v", "Curtain Cr (V)")]):
            ax = axes[row_i, col_i]
            p_arr = np.array(c_p15[ch])
            m_arr = np.array(c_mkv[ch])
            # Plot zero-mean temporal fluctuation so flicker amplitude is directly comparable
            ax.plot(t_axis, p_arr - np.mean(p_arr), color="#d95f02", lw=0.9, alpha=0.85, label=f"P15 (mean={np.mean(p_arr):.1f})")
            ax.plot(t_axis, m_arr - np.mean(m_arr), color="#1b9e77", lw=1.0, alpha=0.9, label=f"MKV (mean={np.mean(m_arr):.1f})")
            ax.set_title(f"{name} ({tc}) {label}", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")
            if row_i == 6:
                ax.set_xlabel("Time in seg (s)", fontsize=8)
        # 4th column: FFT spectrum of Y and U/V (MKV vs P15)
        ax_f = axes[row_i, 3]
        for ch, col, ls in [("y", "#1b9e77", "-"), ("u", "#7570b3", "--"), ("v", "#e7298a", ":")]:
            arr = np.array(c_mkv[ch])
            arr = arr - np.mean(arr)
            freqs = np.fft.rfftfreq(len(arr), d=1.0 / FPS)
            amp = 2.0 * np.abs(np.fft.rfft(arr)) / len(arr)
            ax_f.plot(freqs[1:], amp[1:], color=col, ls=ls, lw=1.0, label=f"MKV {ch.upper()}")
        arr_py = np.array(c_p15["y"])
        arr_py = arr_py - np.mean(arr_py)
        freqs = np.fft.rfftfreq(len(arr_py), d=1.0 / FPS)
        amp_py = 2.0 * np.abs(np.fft.rfft(arr_py)) / len(arr_py)
        ax_f.plot(freqs[1:], amp_py[1:], color="#d95f02", lw=0.8, alpha=0.7, label="P15 Y")
        ax_f.set_title(f"{name} Flicker FFT (Hz)", fontsize=9)
        ax_f.set_xlim(0, 12.5)
        ax_f.grid(True, alpha=0.3)
        ax_f.legend(fontsize=7, loc="upper right")
        if row_i == 6:
            ax_f.set_xlabel("Frequency (Hz)", fontsize=8)

    fig.suptitle("Stage 1 Forensics: Green-Curtain ROI Y/Cb/Cr Temporal Curves & Flicker Spectrum (P15 vs MKV Base)", fontsize=13)
    fig.savefig(OUT_STILLS / "S1_curtain_curves_and_fft.png", dpi=130)
    fig.savefig(BRAIN / "S1_curtain_curves_and_fft.png", dpi=130)
    plt.close(fig)

    (SCRATCH / "stage1_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STAGE1_DONE", flush=True)


if __name__ == "__main__":
    main()
