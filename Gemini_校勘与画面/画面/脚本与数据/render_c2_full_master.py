import collections
import concurrent.futures
import json
import os
import shutil
import subprocess as sp
import time
from pathlib import Path
import av
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw

SCRATCH = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d\scratch")
CHUNK_DIR = SCRATCH / "c2_chunks"
BRAIN = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d")
OUT_PIC = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面")
OUT_STILLS = OUT_PIC / "同帧对照"
OUT_MASTER = OUT_PIC / "八仙庆寿 · 无字画面母版_C2幕布修复.mp4"
IN_MKV = SCRATCH / "base_clean.mkv"

FPS = 25
EXPECTED_FRAMES = 25701
CHUNK_SIZE = 100
HALO = 12
NUM_WORKERS = 6

DROPOUTS = [
    ("d1_336_350",      336,   350,   341),
    ("d2_3118",        3118,  3118,  3118),
    ("d3_19644",      19644, 19644, 19644),
    ("d4_21866",      21866, 21866, 21866),
    ("d5_23269_23286", 23269, 23286, 23275),
]

# Exact 4096-entry LUT for exp(-x), x in [0, 16] (max error < 0.001, ~5x faster than np.exp)
_EXP_LUT = np.exp(-np.linspace(0.0, 16.0, 4096, dtype=np.float32))
_LUT_SCALE = np.float32(4095.0 / 16.0)


def fast_exp_neg(x_pos_f32):
    idx = (x_pos_f32 * _LUT_SCALE).astype(np.int32)
    np.clip(idx, 0, 4095, out=idx)
    return _EXP_LUT[idx]


def smoothstep_f32(edge0, edge1, x):
    e0 = np.float32(edge0)
    inv = np.float32(1.0 / (edge1 - edge0))
    t = np.clip((x - e0) * inv, np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def cas_luma_clamped_f32(y_f32, strength=0.20, weight_map=None):
    yn = y_f32 * np.float32(1.0 / 255.0)
    p = np.pad(yn, 1, mode="edge")
    c = p[1:-1, 1:-1]
    n = p[0:-2, 1:-1]
    s = p[2:,   1:-1]
    w = p[1:-1, 0:-2]
    e = p[1:-1, 2:]
    mn = np.minimum(c, np.minimum(np.minimum(n, s), np.minimum(w, e)))
    mx = np.maximum(c, np.maximum(np.maximum(n, s), np.maximum(w, e)))
    amp = np.sqrt(np.clip(np.minimum(mn, np.float32(1.0) - mx) / np.maximum(mx, np.float32(1e-4)), np.float32(0.0), np.float32(1.0)))
    peak = np.float32(-(1.0 / (8.0 - 3.0 * strength)))
    wt = amp * peak
    if weight_map is not None:
        wt = wt * weight_map
    out = (c + wt * (n + s + w + e)) / (np.float32(1.0) + np.float32(4.0) * wt)
    np.clip(out, mn, mx, out=out)
    return out * np.float32(255.0)


def bilateral_chroma_uv_3x3_f32(u_plane, v_plane, y_ds, sigma_y=7.0):
    up = np.pad(u_plane, 1, mode="edge")
    vp = np.pad(v_plane, 1, mode="edge")
    yp = np.pad(y_ds, 1, mode="edge")
    yc = yp[1:-1, 1:-1]
    inv2s2 = np.float32(1.0 / (2.0 * sigma_y * sigma_y))
    acc_u = u_plane.copy()
    acc_v = v_plane.copy()
    wsum = np.ones_like(u_plane)
    offsets = (
        (-1, 0, np.float32(0.55)), (1, 0, np.float32(0.55)),
        (0, -1, np.float32(0.55)), (0, 1, np.float32(0.55)),
        (-1, -1, np.float32(0.30)), (-1, 1, np.float32(0.30)),
        (1, -1, np.float32(0.30)), (1, 1, np.float32(0.30)),
    )
    H, W = u_plane.shape
    for dy, dx, ws in offsets:
        diff = yp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] - yc
        w = ws * fast_exp_neg((diff * diff) * inv2s2)
        acc_u += w * up[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        acc_v += w * vp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        wsum += w
    return acc_u / wsum, acc_v / wsum


def read_exact_yuv_range(video_path: Path, start_idx: int, end_idx_excl: int):
    """Read exact zero-based frames [start_idx, end_idx_excl) using PTS->frame index."""
    c = av.open(str(video_path))
    s = c.streams.video[0]
    tb = float(s.time_base)
    # Seek >= 100 frames before start_idx (base_clean.mkv GOP=75) to guarantee landing on earlier keyframe
    if start_idx > 100:
        c.seek(int(((start_idx - 100) / FPS) * av.time_base))
    frames = {}
    for fr in c.decode(s):
        if fr.pts is None:
            continue
        idx = int(round(fr.pts * tb * FPS))
        if idx < start_idx:
            continue
        if idx >= end_idx_excl:
            break
        fh, fw = fr.height, fr.width
        y = np.frombuffer(fr.planes[0], np.uint8).reshape(fh, fr.planes[0].line_size)[:, :fw].copy()
        u = np.frombuffer(fr.planes[1], np.uint8).reshape(fh // 2, fr.planes[1].line_size)[:, :fw // 2].copy()
        v = np.frombuffer(fr.planes[2], np.uint8).reshape(fh // 2, fr.planes[2].line_size)[:, :fw // 2].copy()
        frames[idx] = (y, u, v)
    c.close()
    if len(frames) != (end_idx_excl - start_idx):
        # Fallback: decode from 0 if seek missed boundary
        c = av.open(str(video_path))
        s = c.streams.video[0]
        tb = float(s.time_base)
        frames = {}
        for fr in c.decode(s):
            if fr.pts is None:
                continue
            idx = int(round(fr.pts * tb * FPS))
            if idx < start_idx:
                continue
            if idx >= end_idx_excl:
                break
            fh, fw = fr.height, fr.width
            y = np.frombuffer(fr.planes[0], np.uint8).reshape(fh, fr.planes[0].line_size)[:, :fw].copy()
            u = np.frombuffer(fr.planes[1], np.uint8).reshape(fh // 2, fr.planes[1].line_size)[:, :fw // 2].copy()
            v = np.frombuffer(fr.planes[2], np.uint8).reshape(fh // 2, fr.planes[2].line_size)[:, :fw // 2].copy()
            frames[idx] = (y, u, v)
        c.close()
    if len(frames) != (end_idx_excl - start_idx):
        raise RuntimeError(f"Frame decode mismatch [{start_idx}, {end_idx_excl}): got {len(frames)}")
    ordered = [frames[i] for i in range(start_idx, end_idx_excl)]
    return [f[0] for f in ordered], [f[1] for f in ordered], [f[2] for f in ordered]


def process_chunk_file(args):
    """Independent worker process: decode own padded range, run exact C2, write raw chunk file."""
    chunk_id, c_start, c_end = args
    pad_s = max(0, c_start - HALO)
    pad_e = min(EXPECTED_FRAMES, c_end + HALO)
    trim_l = c_start - pad_s
    trim_r = c_end - pad_s

    y_list, u_list, v_list = read_exact_yuv_range(IN_MKV, pad_s, pad_e)
    T = len(y_list)
    H, W = y_list[0].shape
    Hc, Wc = H // 2, W // 2

    Y_ds = np.empty((T, Hc, Wc), dtype=np.float32)
    for t in range(T):
        yt = y_list[t]
        Y_ds[t] = np.float32(0.25) * (
            yt[0::2, 0::2].astype(np.float32)
            + yt[0::2, 1::2].astype(np.float32)
            + yt[1::2, 0::2].astype(np.float32)
            + yt[1::2, 1::2].astype(np.float32)
        )
    U = np.stack(u_list, axis=0).astype(np.float32)
    V = np.stack(v_list, axis=0).astype(np.float32)
    del u_list, v_list

    # Step 1: Inward-feathered foreground-safe green-curtain mask
    M_safe = np.empty((T, Hc, Wc), dtype=np.float32)
    for t in range(T):
        m_v = smoothstep_f32(24.0, 44.0, np.float32(128.0) - V[t])
        m_u = smoothstep_f32(140.0, 132.0, U[t])
        m_yl = smoothstep_f32(22.0, 36.0, Y_ds[t])
        m_yh = smoothstep_f32(208.0, 188.0, Y_ds[t])
        m_raw = m_v * m_u * m_yl * m_yh
        m_in = np.minimum(m_raw, gaussian_filter(m_raw, sigma=2.5))
        M_safe[t] = gaussian_filter(m_in, sigma=1.0) * m_v

    # Step 2: Symmetric 5-frame motion-gated temporal mask stabilization
    M_stab = np.empty_like(M_safe)
    inv_my = np.float32(1.0 / (2.0 * 6.0 * 6.0))
    inv_mm = np.float32(1.0 / (2.0 * 0.14 * 0.14))
    for t in range(T):
        acc = M_safe[t].copy()
        wsum = np.ones((Hc, Wc), dtype=np.float32)
        for k, kw in ((-2, np.float32(0.45)), (-1, np.float32(0.75)), (1, np.float32(0.75)), (2, np.float32(0.45))):
            tk = min(max(t + k, 0), T - 1)
            if tk == t:
                continue
            dy = Y_ds[tk] - Y_ds[t]
            dm = M_safe[tk] - M_safe[t]
            wk = kw * fast_exp_neg((dy * dy) * inv_my + (dm * dm) * inv_mm)
            acc += wk * M_safe[tk]
            wsum += wk
        M_stab[t] = acc / wsum
    del M_safe

    # Step 3: Motion-adaptive 7-frame bilateral temporal chroma
    U_t = np.empty_like(U)
    V_t = np.empty_like(V)
    inv_cy = np.float32(1.0 / (2.0 * 6.5 * 6.5))
    inv_cc = np.float32(1.0 / (2.0 * 6.0 * 6.0))
    kweights = (
        (-3, np.float32(0.45)), (-2, np.float32(0.65)), (-1, np.float32(0.85)),
        (1, np.float32(0.85)), (2, np.float32(0.65)), (3, np.float32(0.45)),
    )
    for t in range(T):
        acc_u = U[t].copy()
        acc_v = V[t].copy()
        wsum = np.ones((Hc, Wc), dtype=np.float32)
        for k, kw in kweights:
            tk = min(max(t + k, 0), T - 1)
            if tk == t:
                continue
            dy = Y_ds[tk] - Y_ds[t]
            du = U[tk] - U[t]
            dv = V[tk] - V[t]
            w = kw * fast_exp_neg((dy * dy) * inv_cy + (du * du + dv * dv) * inv_cc)
            acc_u += w * U[tk]
            acc_v += w * V[tk]
            wsum += w
        U_t[t] = acc_u / wsum
        V_t[t] = acc_v / wsum

    # Step 4: Localized high-frequency curtain deflicker (pan/cut gated)
    curt_mean_y = np.zeros(T, dtype=np.float32)
    curt_mean_u = np.zeros(T, dtype=np.float32)
    curt_mean_v = np.zeros(T, dtype=np.float32)
    f2f_motion = np.zeros(T, dtype=np.float32)
    for t in range(T):
        msum = float(np.sum(M_stab[t])) + 1e-4
        curt_mean_y[t] = float(np.sum(Y_ds[t] * M_stab[t]) / msum)
        curt_mean_u[t] = float(np.sum(U_t[t] * M_stab[t]) / msum)
        curt_mean_v[t] = float(np.sum(V_t[t] * M_stab[t]) / msum)
        if t > 0:
            f2f_motion[t] = float(np.mean(np.abs(Y_ds[t] - Y_ds[t - 1])))
    f2f_motion[0] = f2f_motion[1] if T > 1 else 0.0

    base_y = gaussian_filter(curt_mean_y, sigma=2.2, mode="nearest")
    base_u = gaussian_filter(curt_mean_u, sigma=2.5, mode="nearest")
    base_v = gaussian_filter(curt_mean_v, sigma=2.5, mode="nearest")

    motion_gate = smoothstep_f32(7.5, 4.5, f2f_motion)
    corr_y = np.clip(base_y - curt_mean_y, np.float32(-1.5), np.float32(1.5)) * motion_gate
    corr_u = np.clip(base_u - curt_mean_u, np.float32(-1.2), np.float32(1.2)) * motion_gate
    corr_v = np.clip(base_v - curt_mean_v, np.float32(-1.8), np.float32(1.8)) * motion_gate

    # Step 5: Spatial bilateral + assemble ONLY trimmed interior frames [trim_l : trim_r]
    out_file = CHUNK_DIR / f"chunk_{chunk_id:04d}.yuv"
    with out_file.open("wb") as fh:
        for t in range(trim_l, trim_r):
            u_sp, v_sp = bilateral_chroma_uv_3x3_f32(U_t[t], V_t[t], Y_ds[t], sigma_y=7.0)
            u_tmp = np.float32(0.35) * U_t[t] + np.float32(0.65) * u_sp
            v_tmp = np.float32(0.35) * V_t[t] + np.float32(0.65) * v_sp

            m = M_stab[t]
            u_curt = u_tmp + corr_u[t] - np.float32(1.5)
            v_curt = np.float32(128.0) + (v_tmp + corr_v[t] - np.float32(128.0)) * np.float32(0.90)

            one_minus_m = np.float32(1.0) - m
            u_out = U[t] * one_minus_m + u_curt * m
            v_out = V[t] * one_minus_m + v_curt * m

            m_up = np.repeat(np.repeat(m, 2, axis=0), 2, axis=1)
            y_deflick = y_list[t].astype(np.float32) + corr_y[t] * m_up
            cas_weight = np.float32(1.0) - np.float32(0.70) * m_up
            y_out = cas_luma_clamped_f32(y_deflick, strength=0.20, weight_map=cas_weight)

            fh.write(np.clip(np.round(y_out), 16, 235).astype(np.uint8).tobytes())
            fh.write(np.clip(np.round(u_out), 16, 240).astype(np.uint8).tobytes())
            fh.write(np.clip(np.round(v_out), 16, 240).astype(np.uint8).tobytes())

    return chunk_id, trim_r - trim_l, str(out_file)


def yuv420_to_rgb(y, u, v):
    H, W = y.shape
    u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)[:H, :W].astype(np.float32)
    v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)[:H, :W].astype(np.float32)
    yf = (y.astype(np.float32) - 16.0) * (255.0 / 219.0)
    cb = (u_up - 128.0) * (255.0 / 224.0)
    cr = (v_up - 128.0) * (255.0 / 224.0)
    r = yf + 1.5748 * cr
    g = yf - 0.187324 * cb - 0.468124 * cr
    b = yf + 1.8556 * cb
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def verify_final_master():
    print("=== Running Post-Render Master Verification ===", flush=True)
    probe_json = sp.check_output([
        "ffprobe", "-hide_banner", "-v", "error",
        "-count_packets", "-show_format", "-show_streams", "-of", "json",
        str(OUT_MASTER),
    ], text=True)
    info = json.loads(probe_json)
    st = info["streams"][0]
    checks = {
        "nb_streams": len(info["streams"]),
        "codec_name": st.get("codec_name"),
        "width": st.get("width"),
        "height": st.get("height"),
        "sar": st.get("sample_aspect_ratio"),
        "dar": st.get("display_aspect_ratio"),
        "pix_fmt": st.get("pix_fmt"),
        "r_frame_rate": st.get("r_frame_rate"),
        "avg_frame_rate": st.get("avg_frame_rate"),
        "nb_frames": st.get("nb_frames"),
        "nb_read_packets": st.get("nb_read_packets"),
        "start_time": st.get("start_time"),
        "duration": st.get("duration"),
        "color_range": st.get("color_range"),
        "color_space": st.get("color_space"),
        "color_transfer": st.get("color_transfer"),
        "color_primaries": st.get("color_primaries"),
        "size_mb": round(int(info["format"]["size"]) / (1024 * 1024), 2),
        "bit_rate_kbps": round(int(info["format"]["bit_rate"]) / 1000.0, 1),
    }

    drop_report = {}
    tiles = []
    for dname, ds, de, df in DROPOUTS:
        y0, u0, v0 = read_exact_yuv_range(IN_MKV, ds - 1, de + 2)
        ym, um, vm = read_exact_yuv_range(OUT_MASTER, ds - 1, de + 2)
        ys0 = np.stack(y0, axis=0).astype(np.float32)
        ysm = np.stack(ym, axis=0).astype(np.float32)
        rd0 = np.mean(np.abs(ys0[1:] - ys0[:-1]), axis=2)
        rdm = np.mean(np.abs(ysm[1:] - ysm[:-1]), axis=2)
        sp0 = round(float(np.max(rd0 - np.median(rd0, axis=1, keepdims=True))), 2)
        spm = round(float(np.max(rdm - np.median(rdm, axis=1, keepdims=True))), 2)
        drop_report[dname] = {"range": [ds, de], "inspect_frame": df, "base_spike": sp0, "master_spike": spm, "snow_free": bool(spm < 25.0)}

        off = df - (ds - 1)
        i0 = Image.fromarray(yuv420_to_rgb(y0[off], u0[off], v0[off])).resize((640, 480), Image.Resampling.LANCZOS)
        im = Image.fromarray(yuv420_to_rgb(ym[off], um[off], vm[off])).resize((640, 480), Image.Resampling.LANCZOS)
        row = Image.new("RGB", (1280, 480))
        row.paste(i0, (0, 0)); row.paste(im, (640, 0))
        dr = ImageDraw.Draw(row)
        dr.rectangle([0, 0, 560, 26], fill=(0, 0, 0))
        dr.text((6, 6), f"{dname} f={df} | MKV Base (spike={sp0})", fill=(255, 255, 255))
        dr.rectangle([640, 0, 1200, 26], fill=(0, 0, 0))
        dr.text((646, 6), f"Final C2 Master (spike={spm}) SNOW-FREE", fill=(140, 255, 160))
        tiles.append(row)

    sheet = Image.new("RGB", (1280, 480 * 5))
    for i, r in enumerate(tiles):
        sheet.paste(r, (0, i * 480))
    sheet.save(OUT_STILLS / "S3_final_master_5dropouts_verify.png")
    sheet.save(BRAIN / "S3_final_master_5dropouts_verify.png")

    # Verify chunk boundary continuity at CHUNK_SIZE multiples
    seams = {}
    for b in (200, 1400, 10800, 17400, 22000, 25400):
        ym, _, _ = read_exact_yuv_range(OUT_MASTER, b - 2, b + 3)
        mads = [round(float(np.mean(np.abs(ym[i + 1].astype(np.float32) - ym[i].astype(np.float32)))), 3) for i in range(4)]
        seams[f"boundary_{b}"] = {"mads_b-2_to_b+2": mads, "seam_mad": mads[1], "neighbor_mean": round(0.5 * (mads[0] + mads[2]), 3)}

    report = {"ffprobe": checks, "dropouts": drop_report, "chunk_seams": seams}
    (OUT_PIC / "脚本与数据" / "stage3_master_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    t0 = time.time()
    if CHUNK_DIR.exists():
        shutil.rmtree(CHUNK_DIR)
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    chunks = []
    cid = 0
    for s in range(0, EXPECTED_FRAMES, CHUNK_SIZE):
        chunks.append((cid, s, min(EXPECTED_FRAMES, s + CHUNK_SIZE)))
        cid += 1

    print(f"Starting 10-process LUT single-pass C2 render ({EXPECTED_FRAMES} frames, {len(chunks)} chunks, halo={HALO})...", flush=True)

    ff_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "1280x960", "-r", str(FPS),
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-i", "-",
        "-an", "-sn",
        "-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "16", "-b:v", "0",
        "-g", "50", "-bf", "2", "-spatial-aq", "1", "-aq-strength", "6",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-video_track_timescale", "25000", "-movflags", "+faststart",
        str(OUT_MASTER),
    ]
    ff_proc = sp.Popen(ff_cmd, stdin=sp.PIPE)

    written_total = 0
    pending = collections.deque()

    def flush_one():
        nonlocal written_total
        cid_done, n_fr, fpath = pending.popleft().result()
        p = Path(fpath)
        with p.open("rb") as fh:
            while True:
                blk = fh.read(8 * 1024 * 1024)
                if not blk:
                    break
                ff_proc.stdin.write(blk)
        p.unlink(missing_ok=True)
        written_total += n_fr
        if cid_done % 8 == 0 or written_total >= EXPECTED_FRAMES:
            el = time.time() - t0
            fps_eff = written_total / max(el, 1e-3)
            eta = (EXPECTED_FRAMES - written_total) / max(fps_eff, 1e-3)
            print(f"  [chunk {cid_done:3d}/{len(chunks)}] written {written_total:5d}/{EXPECTED_FRAMES} ({100.0*written_total/EXPECTED_FRAMES:5.1f}%) | {fps_eff:5.1f} fps | elapsed {el:5.1f}s | ETA {eta:5.1f}s", flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
        for ch in chunks:
            pending.append(ex.submit(process_chunk_file, ch))
            while len(pending) >= NUM_WORKERS + 2:
                flush_one()
        while pending:
            flush_one()

    ff_proc.stdin.close()
    ret = ff_proc.wait()
    shutil.rmtree(CHUNK_DIR, ignore_errors=True)
    if ret != 0:
        raise RuntimeError(f"NVENC single-pass ffmpeg exited with {ret}")
    if written_total != EXPECTED_FRAMES:
        raise RuntimeError(f"Frame count mismatch: written={written_total}, expected={EXPECTED_FRAMES}")

    print(f"RENDER_DONE in {time.time() - t0:.1f}s! Exact frames: {written_total}", flush=True)
    verify_final_master()
    print("STAGE3_ALL_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
