"""Color, optical spill, highlight, and residual chroma-offset forensics on the 4 tournament keyframes."""
from pathlib import Path
import json
import av
import numpy as np
from PIL import Image

OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics")
C0_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面\对比样片")

SCENES = [
    ("seg2_wide",    C0_DIR / "seg2_wide_C0_baseline.mp4",    175, 1450, (420, 320, 820, 720)),
    ("seg3_white",   C0_DIR / "seg3_white_C0_baseline.mp4",   250, 10850, (460, 180, 860, 580)),
    ("seg4_sleeve",  C0_DIR / "seg4_sleeve_C0_baseline.mp4",  105, 17480, (480, 220, 880, 620)),
    ("seg5_closeup", C0_DIR / "seg5_closeup_C0_baseline.mp4", 120, 22120, (540, 100, 940, 500)),
]

def read_frame_rgb_float(mp4_path: Path, local_idx: int):
    container = av.open(str(mp4_path))
    stream = container.streams.video[0]
    for i, frame in enumerate(container.decode(stream)):
        if i == local_idx:
            # Explicit BT.709 limited -> RGB24 via PyAV/swscale
            rgb = frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0
            container.close()
            return rgb
    container.close()
    raise RuntimeError(f"Frame {local_idx} not found in {mp4_path}")

def rgb_to_hsv_np(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    mask = df > 1e-6
    rm = mask & (mx == r)
    gm = mask & (mx == g)
    bm = mask & (mx == b)
    h[rm] = (60.0 * ((g[rm] - b[rm]) / df[rm]) + 360.0) % 360.0
    h[gm] = (60.0 * ((b[gm] - r[gm]) / df[gm]) + 120.0) % 360.0
    h[bm] = (60.0 * ((r[bm] - g[bm]) / df[bm]) + 240.0) % 360.0
    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx

def rgb_to_ycbcr709(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y  =  0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.114572 * r - 0.385428 * g + 0.5 * b
    cr =  0.5 * r - 0.454153 * g - 0.045847 * b
    return y, cb, cr

def stats_region(rgb, mask, name):
    if mask.sum() == 0:
        return None
    pts = rgb[mask]
    h, s, v = rgb_to_hsv_np(pts)
    y, cb, cr = rgb_to_ycbcr709(pts)
    g_ex_max = pts[:, 1] - np.maximum(pts[:, 0], pts[:, 2])
    g_ex_avg = pts[:, 1] - 0.5 * (pts[:, 0] + pts[:, 2])
    # Circular mean hue
    rad = np.deg2rad(h)
    h_mean = (np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) + 360.0) % 360.0
    return {
        "n": int(mask.sum()),
        "rgb_p50": [round(float(x), 3) for x in np.percentile(pts, 50, axis=0)],
        "rgb_p90": [round(float(x), 3) for x in np.percentile(pts, 90, axis=0)],
        "hue_mean": round(float(h_mean), 1),
        "hue_p10_p90": [round(float(np.percentile(h, 10)), 1), round(float(np.percentile(h, 90)), 1)],
        "sat_p50_p90": [round(float(np.percentile(s, 50)), 3), round(float(np.percentile(s, 90)), 3)],
        "y_p10_p50_p95": [round(float(x), 3) for x in np.percentile(y, [10, 50, 95])],
        "cb_cr_p50": [round(float(np.median(cb)), 3), round(float(np.median(cr)), 3)],
        "g_ex_max_p50_p90": [round(float(np.percentile(g_ex_max, 50)), 3), round(float(np.percentile(g_ex_max, 90)), 3)],
        "g_ex_avg_p50_p90": [round(float(np.percentile(g_ex_avg, 50)), 3), round(float(np.percentile(g_ex_avg, 90)), 3)],
    }

def measure_chroma_shift(rgb):
    """Cross-correlate |dY/dx| with |dCb/dx|, |dCr/dx| (and y-axis) for shifts -8..+8 px."""
    y, cb, cr = rgb_to_ycbcr709(rgb)
    # Use strong interior region avoiding borders
    gy_x = np.abs(np.diff(y[60:-60, 60:-60], axis=1))
    gcb_x = np.abs(np.diff(cb[60:-60, 60:-60], axis=1))
    gcr_x = np.abs(np.diff(cr[60:-60, 60:-60], axis=1))

    gy_y = np.abs(np.diff(y[60:-60, 60:-60], axis=0))
    gcb_y = np.abs(np.diff(cb[60:-60, 60:-60], axis=0))
    gcr_y = np.abs(np.diff(cr[60:-60, 60:-60], axis=0))

    def best_shift(a, b, axis):
        scores = {}
        for s in range(-8, 9):
            if axis == 1:
                if s >= 0:
                    aa, bb = a[:, s:], b[:, :b.shape[1]-s]
                else:
                    aa, bb = a[:, :a.shape[1]+s], b[:, -s:]
            else:
                if s >= 0:
                    aa, bb = a[s:, :], b[:b.shape[0]-s, :]
                else:
                    aa, bb = a[:a.shape[0]+s, :], b[-s:, :]
            c = float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1])
            scores[s] = round(c, 4)
        best = max(scores, key=scores.get)
        return best, scores[0], scores[best]

    return {
        "cb_dx": best_shift(gy_x, gcb_x, 1),
        "cr_dx": best_shift(gy_x, gcr_x, 1),
        "cb_dy": best_shift(gy_y, gcb_y, 0),
        "cr_dy": best_shift(gy_y, gcr_y, 0),
    }

report = {}
for name, path, lidx, gidx, box in SCENES:
    rgb = read_frame_rgb_float(path, lidx)
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(OUT_DIR / "stills" / f"raw_{name}_f{gidx}.png")
    h, s, v = rgb_to_hsv_np(rgb)
    y, cb, cr = rgb_to_ycbcr709(rgb)
    g_ex = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])

    curtain_mask = (h >= 135) & (h <= 185) & (s >= 0.35) & (y >= 0.15)
    spill_rim_mask = (g_ex > 0.015) & (~curtain_mask)
    highlight_mask = (y >= 0.78)
    shadow_mask = (y <= 0.16)
    skin_mask = (h >= 8) & (h <= 42) & (s >= 0.15) & (s <= 0.65) & (y >= 0.30) & (y <= 0.88)
    red_table_mask = ((h <= 18) | (h >= 342)) & (s >= 0.45) & (y >= 0.12) & (y <= 0.65)
    gold_mask = (h >= 34) & (h <= 58) & (s >= 0.40) & (y >= 0.45)

    # Extra specific patch measurements
    patches = {}
    if name == "seg3_white":
        # Center white silk robe chest area
        m_robe = np.zeros(y.shape, dtype=bool)
        m_robe[420:760, 500:760] = True
        patches["white_robe_chest"] = stats_region(rgb, m_robe, "white_robe")
    if name == "seg5_closeup":
        # Elder forehead & cheek area
        m_face = np.zeros(y.shape, dtype=bool)
        m_face[140:380, 690:880] = True
        patches["elder_face_box"] = stats_region(rgb, m_face, "elder_face")
        # Pure curtain top-left
        m_curt = np.zeros(y.shape, dtype=bool)
        m_curt[60:350, 60:350] = True
        patches["pure_curtain_tl"] = stats_region(rgb, m_curt, "curtain_tl")
    if name == "seg4_sleeve":
        # Red tablecloth & gold text bottom center
        m_tab = np.zeros(y.shape, dtype=bool)
        m_tab[780:940, 380:780] = True
        patches["tablecloth_box"] = stats_region(rgb, m_tab, "tablecloth")

    report[name] = {
        "frame": gidx,
        "global_y_percentiles_1_5_50_95_99": [round(float(x), 3) for x in np.percentile(y, [1, 5, 50, 95, 99])],
        "clipped_r_g_b_pct": [
            round(float((rgb[..., c] >= 0.98).mean() * 100), 2) for c in range(3)
        ],
        "curtain": stats_region(rgb, curtain_mask, "curtain"),
        "spill_non_curtain": stats_region(rgb, spill_rim_mask, "spill"),
        "highlights_y78": stats_region(rgb, highlight_mask, "highlights"),
        "shadows_y16": stats_region(rgb, shadow_mask, "shadows"),
        "skin_est": stats_region(rgb, skin_mask, "skin"),
        "red_table": stats_region(rgb, red_table_mask, "red"),
        "gold_embroidery": stats_region(rgb, gold_mask, "gold"),
        "chroma_shift_px": measure_chroma_shift(rgb),
        "patches": patches,
    }

out_json = OUT_DIR / "scripts" / "forensics_report.json"
out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
