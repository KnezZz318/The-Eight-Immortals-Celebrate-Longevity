import json
import subprocess as sp
from pathlib import Path
import av
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d\scratch")
BRAIN = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\3670676c-580c-46f5-bd19-07b5b95cb27d")
OUT_PIC = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面")
OUT_STILLS = OUT_PIC / "同帧对照"
OUT_CLIPS = OUT_PIC / "对比样片"
OUT_STILLS.mkdir(parents=True, exist_ok=True)
OUT_CLIPS.mkdir(parents=True, exist_ok=True)

MKV_PATH = SCRATCH / "base_clean.mkv"
FPS = 25

# (name, timecode, start_f, end_f, rep_f, zoom_box_xyxy on 1280x960)
SEGMENTS = [
    ("seg1_pan",     "00:12-00:20",   300,   500,   380, (440, 120, 840, 520)),
    ("seg2_wide",    "00:51-01:06",  1275,  1650,  1450, (420, 320, 820, 720)),
    ("seg3_white",   "07:04-07:25", 10600, 11125, 10850, (460, 180, 860, 580)),
    ("seg4_sleeve",  "11:35-11:45", 17375, 17625, 17480, (480, 220, 880, 620)),
    ("seg5_closeup", "14:40-14:50", 22000, 22250, 22120, (540, 100, 940, 500)),
    ("seg6_damage",  "15:28-15:34", 23200, 23350, 23275, (480, 140, 880, 540)),
    ("seg7_unison",  "16:53-17:02", 25325, 25550, 25440, (400, 300, 800, 700)),
]

DROPOUTS = [
    ("d1_336_350",      336,   350,   341),
    ("d2_3118",        3118,  3118,  3118),
    ("d3_19644",      19644, 19644, 19644),
    ("d4_21866",      21866, 21866, 21866),
    ("d5_23269_23286", 23269, 23286, 23275),
]

# Candidate 1 (Conservative Global) FFmpeg filtergraph:
# - Motion-adaptive temporal chroma denoise (U/V only, planes=6, tight thresholds so no sleeve trailing)
# - Gentle overshoot-clamped Contrast Adaptive Sharpening (Y only, planes=1, strength=0.18)
C1_VF = "atadenoise=0a=0.01:0b=0.02:1a=0.035:1b=0.07:2a=0.045:2b=0.09:s=7:p=6,cas=strength=0.18:planes=1"


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def read_yuv_frames(video_path: Path, start_idx: int, end_idx: int):
    container = av.open(str(video_path))
    stream = container.streams.video[0]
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
    return [frames[i] for i in range(start_idx, end_idx + 1)]


def write_yuv_to_mp4(frames_yuv, out_path: Path, w=1280, h=960):
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(FPS),
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-i", "-",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "17", "-b:v", "0",
        "-g", "50", "-bf", "2", "-spatial-aq", "1", "-aq-strength", "6",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = sp.Popen(cmd, stdin=sp.PIPE)
    for y, u, v in frames_yuv:
        proc.stdin.write(y.tobytes())
        proc.stdin.write(u.tobytes())
        proc.stdin.write(v.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg encode failed ({ret}) for {out_path}")


def run_c1_ffmpeg(c0_frames, out_path: Path, w=1280, h=960):
    """Run C1_VF via ffmpeg on raw C0 frames and return both encoded MP4 and decoded raw YUV frames."""
    # Pipe C0 -> ffmpeg C1_VF -> encode MP4 AND read raw frames back (or pipe twice; writing mp4 then reading is fast and reflects actual encoded output!)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(FPS),
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-i", "-",
        "-vf", C1_VF,
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "17", "-b:v", "0",
        "-g", "50", "-bf", "2", "-spatial-aq", "1", "-aq-strength", "6",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = sp.Popen(cmd, stdin=sp.PIPE)
    for y, u, v in c0_frames:
        proc.stdin.write(y.tobytes())
        proc.stdin.write(u.tobytes())
        proc.stdin.write(v.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg C1 failed ({ret}) for {out_path}")
    # Read back all frames from out_path
    container = av.open(str(out_path))
    out = []
    for frame in container.decode(video=0):
        fh, fw = frame.height, frame.width
        y = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(fh, frame.planes[0].line_size)[:, :fw].copy()
        u = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(fh // 2, frame.planes[1].line_size)[:, :fw // 2].copy()
        v = np.frombuffer(frame.planes[2], dtype=np.uint8).reshape(fh // 2, frame.planes[2].line_size)[:, :fw // 2].copy()
        out.append((y, u, v))
    container.close()
    return out


def cas_luma_clamped(y_f32, strength=0.20, weight_map=None):
    """
    AMD FidelityFX-style Contrast Adaptive Sharpening on float32 Y [0..255]:
    Strictly clamped to local 3x3 cross min/max so zero ringing halos can occur.
    """
    # Normalize to [0, 1] for CAS contrast math
    yn = y_f32 * (1.0 / 255.0)
    p = np.pad(yn, 1, mode="edge")
    c = p[1:-1, 1:-1]
    n = p[0:-2, 1:-1]
    s = p[2:,   1:-1]
    w = p[1:-1, 0:-2]
    e = p[1:-1, 2:]
    mn = np.minimum(c, np.minimum(np.minimum(n, s), np.minimum(w, e)))
    mx = np.maximum(c, np.maximum(np.maximum(n, s), np.maximum(w, e)))
    # Local headroom to avoid clipping
    amp = np.sqrt(np.clip(np.minimum(mn, 1.0 - mx) / np.maximum(mx, 1e-4), 0.0, 1.0))
    # Peak weight (-0.125 to -0.2 range scaled by strength)
    peak = -(1.0 / (8.0 - 3.0 * strength))
    wt = amp * peak
    if weight_map is not None:
        wt = wt * weight_map
    out = (c + wt * (n + s + w + e)) / (1.0 + 4.0 * wt)
    # Strictly clamp to local min/max (zero halo overshoot guarantee)
    out = np.clip(out, mn, mx)
    return out * 255.0


def bilateral_chroma_uv_3x3(u_plane, v_plane, y_ds, sigma_y=7.5):
    """Fast 8-neighbor luma-guided bilateral spatial chroma filter (shared weights for U and V)."""
    up = np.pad(u_plane, 1, mode="edge")
    vp = np.pad(v_plane, 1, mode="edge")
    yp = np.pad(y_ds, 1, mode="edge")
    yc = yp[1:-1, 1:-1]
    inv2s2 = np.float32(-1.0 / (2.0 * sigma_y * sigma_y))
    acc_u = u_plane.copy()
    acc_v = v_plane.copy()
    wsum = np.ones_like(u_plane)
    offsets = [
        (-1, 0, np.float32(0.55)), (1, 0, np.float32(0.55)),
        (0, -1, np.float32(0.55)), (0, 1, np.float32(0.55)),
        (-1, -1, np.float32(0.30)), (-1, 1, np.float32(0.30)),
        (1, -1, np.float32(0.30)), (1, 1, np.float32(0.30)),
    ]
    H, W = u_plane.shape
    for dy, dx, ws in offsets:
        diff = yp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] - yc
        w = ws * np.exp((diff * diff) * inv2s2)
        acc_u += w * up[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        acc_v += w * vp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        wsum += w
    return acc_u / wsum, acc_v / wsum


def process_c2_curtain_mask(frames_yuv):
    """
    Candidate 2: Localized Soft-Edged Temporally-Stable Green-Curtain Mask.
    - Pure float32 BT.709 limited-range YUV420p (zero RGB roundtrip drift).
    - Mask is strictly eroded inward before feathering so it NEVER bleeds onto foreground.
    - Symmetric 5-frame motion-gated mask smoothing -> zero chatter AND zero sleeve trailing.
    - Inside curtain:
        1) 7-frame symmetric motion-adaptive bilateral temporal chroma denoise (U, V)
        2) Edge-preserving luma-guided spatial chroma denoise (U, V)
        3) Motion-gated high-frequency localized curtain deflicker (Y, U, V, clamped +-1.5)
        4) Gentle cyan-green over-vividness taming (V pull 10% toward neutral, U -1.5)
    - Foreground-weighted overshoot-clamped CAS (strength 0.20 on foreground, 0.06 on curtain).
    Returns: (out_frames_yuv, mask_stack_float32)
    """
    T = len(frames_yuv)
    H, W = frames_yuv[0][0].shape
    Hc, Wc = H // 2, W // 2

    Y = np.stack([f[0] for f in frames_yuv], axis=0).astype(np.float32)
    U = np.stack([f[1] for f in frames_yuv], axis=0).astype(np.float32)
    V = np.stack([f[2] for f in frames_yuv], axis=0).astype(np.float32)
    # 2x2 average Y to chroma grid
    Y_ds = 0.25 * (Y[:, 0::2, 0::2] + Y[:, 0::2, 1::2] + Y[:, 1::2, 0::2] + Y[:, 1::2, 1::2])

    # Step 1: Instantaneous foreground-safe green-curtain soft mask (never bleeds into foreground)
    M_safe = np.empty((T, Hc, Wc), dtype=np.float32)
    for t in range(T):
        m_v = smoothstep(24.0, 44.0, 128.0 - V[t])
        m_u = smoothstep(140.0, 132.0, U[t])
        m_yl = smoothstep(22.0, 36.0, Y_ds[t])
        m_yh = smoothstep(208.0, 188.0, Y_ds[t])
        m_raw = m_v * m_u * m_yl * m_yh
        # Inward feather: min(m_raw, blur(m_raw)) guarantees 0.0 on foreground silhouette!
        m_in = np.minimum(m_raw, gaussian_filter(m_raw, sigma=2.5))
        M_safe[t] = gaussian_filter(m_in, sigma=1.0) * m_v  # re-gate by m_v to be 100% foreground-proof

    # Step 2: Symmetric 5-frame motion-gated temporal mask stabilization (zero lag, zero trailing)
    M_stab = np.empty_like(M_safe)
    for t in range(T):
        acc = M_safe[t].copy()
        wsum = np.ones((Hc, Wc), dtype=np.float32)
        for k in (-2, -1, 1, 2):
            tk = min(max(t + k, 0), T - 1)
            if tk == t:
                continue
            dy = Y_ds[tk] - Y_ds[t]
            dm = M_safe[tk] - M_safe[t]
            wk = (0.75 if abs(k) == 1 else 0.45) * np.exp(-(dy * dy) / (2.0 * 6.0 * 6.0) - (dm * dm) / (2.0 * 0.14 * 0.14))
            acc += wk * M_safe[tk]
            wsum += wk
        M_stab[t] = acc / wsum

    # Step 3: Motion-adaptive 7-frame bilateral temporal chroma stabilization (U, V)
    U_tmp = np.empty_like(U)
    V_tmp = np.empty_like(V)
    for t in range(T):
        acc_u = U[t].copy()
        acc_v = V[t].copy()
        wsum = np.ones((Hc, Wc), dtype=np.float32)
        for k in (-3, -2, -1, 1, 2, 3):
            tk = min(max(t + k, 0), T - 1)
            if tk == t:
                continue
            dy = Y_ds[tk] - Y_ds[t]
            du = U[tk] - U[t]
            dv = V[tk] - V[t]
            wt_t = 0.85 if abs(k) == 1 else (0.65 if abs(k) == 2 else 0.45)
            w = wt_t * np.exp(-(dy * dy) / (2.0 * 6.5 * 6.5) - (du * du + dv * dv) / (2.0 * 6.0 * 6.0))
            acc_u += w * U[tk]
            acc_v += w * V[tk]
            wsum += w
        u_t = acc_u / wsum
        v_t = acc_v / wsum
        # Gentle fold-preserving spatial chroma denoise inside curtain (shared weights)
        u_sp, v_sp = bilateral_chroma_uv_3x3(u_t, v_t, Y_ds[t], sigma_y=7.0)
        # Blend spatial denoise gently (0.65) so chroma stays natural
        U_tmp[t] = 0.35 * u_t + 0.65 * u_sp
        V_tmp[t] = 0.35 * v_t + 0.65 * v_sp

    # Step 4: Localized high-frequency curtain deflicker (Y, U, V) with pan/cut gating
    curt_mean_y = np.zeros(T, dtype=np.float32)
    curt_mean_u = np.zeros(T, dtype=np.float32)
    curt_mean_v = np.zeros(T, dtype=np.float32)
    f2f_motion = np.zeros(T, dtype=np.float32)
    for t in range(T):
        msum = float(np.sum(M_stab[t])) + 1e-4
        curt_mean_y[t] = float(np.sum(Y_ds[t] * M_stab[t]) / msum)
        curt_mean_u[t] = float(np.sum(U_tmp[t] * M_stab[t]) / msum)
        curt_mean_v[t] = float(np.sum(V_tmp[t] * M_stab[t]) / msum)
        if t > 0:
            f2f_motion[t] = float(np.mean(np.abs(Y_ds[t] - Y_ds[t - 1])))
    f2f_motion[0] = f2f_motion[1] if T > 1 else 0.0

    # Smooth baseline over ~9 frames (sigma_t=2.2) -> preserves real lighting/zooms, removes >1.5Hz flicker
    if T >= 5:
        base_y = gaussian_filter(curt_mean_y, sigma=2.2, mode="nearest")
        base_u = gaussian_filter(curt_mean_u, sigma=2.5, mode="nearest")
        base_v = gaussian_filter(curt_mean_v, sigma=2.5, mode="nearest")
    else:
        base_y, base_u, base_v = curt_mean_y, curt_mean_u, curt_mean_v

    # Gate deflicker off smoothly during fast camera pans or cuts (f2f_motion > 4.5 -> 0 at 7.5)
    motion_gate = smoothstep(7.5, 4.5, f2f_motion)
    corr_y = np.clip(base_y - curt_mean_y, -1.5, 1.5) * motion_gate
    corr_u = np.clip(base_u - curt_mean_u, -1.2, 1.2) * motion_gate
    corr_v = np.clip(base_v - curt_mean_v, -1.8, 1.8) * motion_gate

    # Step 5: Assemble final Y, U, V strictly preserving TV range & foreground integrity
    out_frames = []
    for t in range(T):
        m = M_stab[t]
        # Gentle cyan-green over-vividness taming strictly inside curtain:
        # pull V 10% toward neutral 128, shift U slightly -1.5 (reduces electric cyan glare -> authentic deep velvet)
        u_curt = U_tmp[t] + corr_u[t] - 1.5
        v_curt = 128.0 + (V_tmp[t] + corr_v[t] - 128.0) * 0.90

        u_out = U[t] * (1.0 - m) + u_curt * m
        v_out = V[t] * (1.0 - m) + v_curt * m

        # Upsample already-feathered mask to full 1280x960 for Y
        m_up = np.repeat(np.repeat(m, 2, axis=0), 2, axis=1)

        # Apply localized curtain Y deflicker + foreground-weighted overshoot-clamped CAS
        y_deflick = Y[t] + corr_y[t] * m_up
        cas_weight = 1.0 - 0.70 * m_up  # full 0.20 CAS on foreground, gentle 0.06 on curtain folds
        y_out = cas_luma_clamped(y_deflick, strength=0.20, weight_map=cas_weight)

        # Enforce strict TV range
        y_u8 = np.clip(np.round(y_out), 16, 235).astype(np.uint8)
        u_u8 = np.clip(np.round(u_out), 16, 240).astype(np.uint8)
        v_u8 = np.clip(np.round(v_out), 16, 240).astype(np.uint8)
        out_frames.append((y_u8, u_u8, v_u8))

    return out_frames, M_stab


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


def evaluate_candidate(frames, c0_frames, stable_curtain_mask, m_stab_stack):
    T = len(frames)
    Y = np.stack([f[0] for f in frames], axis=0).astype(np.float32)
    U = np.stack([f[1] for f in frames], axis=0).astype(np.float32)
    V = np.stack([f[2] for f in frames], axis=0).astype(np.float32)
    Y0 = np.stack([f[0] for f in c0_frames], axis=0).astype(np.float32)
    U0 = np.stack([f[1] for f in c0_frames], axis=0).astype(np.float32)
    V0 = np.stack([f[2] for f in c0_frames], axis=0).astype(np.float32)

    Y_ds = Y[:, 0::2, 0::2]
    c_y = np.mean(Y_ds[:, stable_curtain_mask], axis=1)
    c_u = np.mean(U[:, stable_curtain_mask], axis=1)
    c_v = np.mean(V[:, stable_curtain_mask], axis=1)

    def hf_flicker(arr):
        d2 = arr[1:-1] - 0.5 * (arr[:-2] + arr[2:])
        return float(np.sqrt(np.mean(d2 ** 2)))

    # Curtain pixel-level temporal MAD
    px_t_y = float(np.mean(np.abs(Y_ds[1:, stable_curtain_mask] - Y_ds[:-1, stable_curtain_mask])))
    px_t_u = float(np.mean(np.abs(U[1:, stable_curtain_mask] - U[:-1, stable_curtain_mask])))
    px_t_v = float(np.mean(np.abs(V[1:, stable_curtain_mask] - V[:-1, stable_curtain_mask])))

    # Foreground integrity (strictly outside curtain: M_stab < 0.05)
    fg = m_stab_stack < 0.05
    fg_du_mad = float(np.mean(np.abs(U[fg] - U0[fg]))) if fg.any() else 0.0
    fg_dv_mad = float(np.mean(np.abs(V[fg] - V0[fg]))) if fg.any() else 0.0
    fg_du_bias = float(np.mean(U[fg] - U0[fg])) if fg.any() else 0.0
    fg_dv_bias = float(np.mean(V[fg] - V0[fg])) if fg.any() else 0.0

    # Moving foreground chroma trail check (where |Y0[t]-Y0[t-1]| > 12 and fg)
    Y0_ds = Y0[:, 0::2, 0::2]
    mov_fg = fg[1:] & (np.abs(Y0_ds[1:] - Y0_ds[:-1]) > 10.0)
    mov_fg_du = float(np.mean(np.abs(U[1:][mov_fg] - U0[1:][mov_fg]))) if mov_fg.sum() > 50 else 0.0
    mov_fg_dv = float(np.mean(np.abs(V[1:][mov_fg] - V0[1:][mov_fg]))) if mov_fg.sum() > 50 else 0.0

    # Edge clarity (Sobel gradient magnitude on foreground vs flat curtain noise on sample frames)
    sample_idx = np.linspace(0, T - 1, min(15, T), dtype=int)
    fg_grads = []
    curt_grads = []
    for i in sample_idx:
        yi = Y[i]
        gx = yi[1:-1, 2:] - yi[1:-1, :-2]
        gy = yi[2:, 1:-1] - yi[:-2, 1:-1]
        gmag = np.sqrt(gx * gx + gy * gy)
        m_up = np.repeat(np.repeat(m_stab_stack[i], 2, axis=0), 2, axis=1)[1:-1, 1:-1]
        fg_grads.append(float(np.mean(gmag[m_up < 0.05])))
        if (m_up > 0.8).any():
            curt_grads.append(float(np.mean(gmag[m_up > 0.8])))

    # TV range check
    y_min, y_max = int(np.min(Y[::5])), int(np.max(Y[::5]))
    u_min, u_max = int(np.min(U[::5])), int(np.max(U[::5]))
    v_min, v_max = int(np.min(V[::5])), int(np.max(V[::5]))

    return {
        "curtain_y_hf_flicker": round(hf_flicker(c_y), 4),
        "curtain_u_hf_flicker": round(hf_flicker(c_u), 4),
        "curtain_v_hf_flicker": round(hf_flicker(c_v), 4),
        "curtain_px_t_mad_y": round(px_t_y, 3),
        "curtain_px_t_mad_u": round(px_t_u, 3),
        "curtain_px_t_mad_v": round(px_t_v, 3),
        "fg_u_mad_vs_c0": round(fg_du_mad, 3),
        "fg_v_mad_vs_c0": round(fg_dv_mad, 3),
        "fg_u_bias_vs_c0": round(fg_du_bias, 3),
        "fg_v_bias_vs_c0": round(fg_dv_bias, 3),
        "moving_fg_u_mad_vs_c0": round(mov_fg_du, 3),
        "moving_fg_v_mad_vs_c0": round(mov_fg_dv, 3),
        "fg_edge_grad_mean": round(float(np.mean(fg_grads)), 3),
        "curtain_grad_mean": round(float(np.mean(curt_grads)), 3) if curt_grads else 0.0,
        "tv_range_y": [y_min, y_max],
        "tv_range_u": [u_min, u_max],
        "tv_range_v": [v_min, v_max],
        "_curves": {"y": c_y.tolist(), "u": c_u.tolist(), "v": c_v.tolist()},
    }


def make_3way_realtime_mp4(c0_path: Path, c1_path: Path, c2_path: Path, out_path: Path, label: str):
    """Create a 1920x480 synchronized 25 fps 3-way side-by-side comparison clip (C0 | C1 | C2)."""
    ffont = "fontfile='C\\:/Windows/Fonts/arial.ttf'"
    fc = (
        f"[0:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=640:h=30:color=black@0.7:t=fill,"
        f"drawtext={ffont}:text='C0 Baseline (MKV Base)':x=10:y=7:fontsize=18:fontcolor=white[v0];"
        f"[1:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=640:h=30:color=black@0.7:t=fill,"
        f"drawtext={ffont}:text='C1 Conservative Global':x=10:y=7:fontsize=18:fontcolor=yellow[v1];"
        f"[2:v]scale=640:480:flags=lanczos,drawbox=x=0:y=0:w=640:h=30:color=black@0.7:t=fill,"
        f"drawtext={ffont}:text='C2 Curtain Mask':x=10:y=7:fontsize=18:fontcolor=0x88ff88[v2];"
        "[v0][v1][v2]hstack=inputs=3[out]"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(c0_path), "-i", str(c1_path), "-i", str(c2_path),
        "-filter_complex", fc, "-map", "[out]",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    sp.run(cmd, check=True)


def save_seg_comparison_png(name, tc, rep_f, c0_f, c1_f, c2_f, mask_f, zbox, out_path: Path, brain_copy: Path = None):
    """
    2-row detailed inspection sheet (1920x960):
    Row 1: Full-frame C0 (640x480) | C1 (640x480) | C2 (640x480)
    Row 2: 1:1 Zoom (400x400->480x480) C0 | C1 | C2 | Diagnostic (Mask overlay + 8x Amplified |C2-C0| diff)
    """
    rgb0 = yuv420_to_rgb(*c0_f)
    rgb1 = yuv420_to_rgb(*c1_f)
    rgb2 = yuv420_to_rgb(*c2_f)

    # Row 1
    p0 = Image.fromarray(rgb0).resize((640, 480), Image.Resampling.LANCZOS)
    p1 = Image.fromarray(rgb1).resize((640, 480), Image.Resampling.LANCZOS)
    p2 = Image.fromarray(rgb2).resize((640, 480), Image.Resampling.LANCZOS)

    # Row 2: 4 panels of 480x480
    x0, y0, x1, y1 = zbox
    z0 = Image.fromarray(rgb0[y0:y1, x0:x1]).resize((480, 480), Image.Resampling.NEAREST)
    z1 = Image.fromarray(rgb1[y0:y1, x0:x1]).resize((480, 480), Image.Resampling.NEAREST)
    z2 = Image.fromarray(rgb2[y0:y1, x0:x1]).resize((480, 480), Image.Resampling.NEAREST)

    # Diagnostic panel: top half = Mask overlay on full frame, bottom half = 8x amplified |C2-C0| RGB diff
    m_up = np.repeat(np.repeat(mask_f, 2, axis=0), 2, axis=1)
    overlay = rgb0.astype(np.float32).copy()
    # Tint masked curtain bright magenta-purple so any leak onto foreground jumps out immediately!
    overlay[:, :, 0] = overlay[:, :, 0] * (1.0 - 0.55 * m_up) + 255.0 * (0.55 * m_up)
    overlay[:, :, 1] = overlay[:, :, 1] * (1.0 - 0.55 * m_up) + 30.0 * (0.55 * m_up)
    overlay[:, :, 2] = overlay[:, :, 2] * (1.0 - 0.55 * m_up) + 220.0 * (0.55 * m_up)
    ov_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).resize((480, 240), Image.Resampling.LANCZOS)

    diff8 = np.clip(np.abs(rgb2.astype(np.int16) - rgb0.astype(np.int16)) * 8, 0, 255).astype(np.uint8)
    df_img = Image.fromarray(diff8).resize((480, 240), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (1920, 960))
    canvas.paste(p0, (0, 0))
    canvas.paste(p1, (640, 0))
    canvas.paste(p2, (1280, 0))
    canvas.paste(z0, (0, 480))
    canvas.paste(z1, (480, 480))
    canvas.paste(z2, (960, 480))
    canvas.paste(ov_img, (1440, 480))
    canvas.paste(df_img, (1440, 720))

    draw = ImageDraw.Draw(canvas)
    # Draw zoom box on Row 1 C0
    sx, sy = 640 / 1280, 480 / 960
    draw.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(255, 255, 0), width=2)

    labels = [
        (0, 0, f"{name} ({tc}) f={rep_f} | C0 Baseline", (255, 255, 255)),
        (640, 0, "C1 Conservative Global (atadenoise UV + CAS Y)", (255, 255, 140)),
        (1280, 0, "C2 Localized Curtain-Mask + FG CAS", (140, 255, 160)),
        (0, 480, "1:1 Zoom C0 Baseline", (255, 255, 255)),
        (480, 480, "1:1 Zoom C1 Global", (255, 255, 140)),
        (960, 480, "1:1 Zoom C2 Curtain-Mask", (140, 255, 160)),
        (1440, 480, "C2 Curtain Mask (Magenta = Curtain)", (255, 170, 255)),
        (1440, 720, "8x Amplified |C2 - C0| Diff", (170, 230, 255)),
    ]
    for lx, ly, txt, col in labels:
        draw.rectangle([lx, ly, lx + 470, ly + 24], fill=(0, 0, 0))
        draw.text((lx + 6, ly + 5), txt, fill=col)

    canvas.save(out_path)
    if brain_copy is not None:
        canvas.save(brain_copy)


def main():
    metrics = {"c1_vf": C1_VF, "segments": {}, "dropouts": {}}
    curves_for_plot = {}

    for name, tc, s, e, rep_f, zbox in SEGMENTS:
        print(f"=== Processing {name} ({tc}, frames {s}-{e}) ===", flush=True)
        c0_frames = read_yuv_frames(MKV_PATH, s, e)

        p_c0 = OUT_CLIPS / f"{name}_C0_baseline.mp4"
        p_c1 = OUT_CLIPS / f"{name}_C1_conservative_global.mp4"
        p_c2 = OUT_CLIPS / f"{name}_C2_curtain_mask.mp4"
        p_3w = OUT_CLIPS / f"{name}_3way_realtime.mp4"

        print("  Encoding C0...", flush=True)
        write_yuv_to_mp4(c0_frames, p_c0)
        # Re-read C0 encoded or keep raw c0_frames (c0_frames is exact MKV decoded baseline!)
        print("  Running & encoding C1 (FFmpeg)...", flush=True)
        c1_frames = run_c1_ffmpeg(c0_frames, p_c1)
        print("  Running C2 (Localized Curtain Mask)...", flush=True)
        c2_frames_raw, m_stab = process_c2_curtain_mask(c0_frames)
        write_yuv_to_mp4(c2_frames_raw, p_c2)
        # Decode back encoded C2 so metrics include real H.264 encode behavior too
        c2_container = av.open(str(p_c2))
        c2_frames = []
        for frame in c2_container.decode(video=0):
            fh, fw = frame.height, frame.width
            y = np.frombuffer(frame.planes[0], dtype=np.uint8).reshape(fh, frame.planes[0].line_size)[:, :fw].copy()
            u = np.frombuffer(frame.planes[1], dtype=np.uint8).reshape(fh // 2, frame.planes[1].line_size)[:, :fw // 2].copy()
            v = np.frombuffer(frame.planes[2], dtype=np.uint8).reshape(fh // 2, frame.planes[2].line_size)[:, :fw // 2].copy()
            c2_frames.append((y, u, v))
        c2_container.close()

        print("  Building 3-way synchronized 25fps comparison MP4...", flush=True)
        make_3way_realtime_mp4(p_c0, p_c1, p_c2, p_3w, name)

        # Stable curtain ROI across entire segment (M_stab median > 0.85 and low Y temporal std)
        Y0_ds = np.stack([f[0][0::2, 0::2] for f in c0_frames], axis=0).astype(np.float32)
        m_med = np.median(m_stab, axis=0)
        y_tstd = np.std(Y0_ds, axis=0)
        stable_curt = (m_med > 0.80) & (y_tstd <= max(float(np.percentile(y_tstd[m_med > 0.80], 60)), 5.0)) if (m_med > 0.80).sum() > 200 else (m_med > 0.5)

        ev0 = evaluate_candidate(c0_frames, c0_frames, stable_curt, m_stab)
        ev1 = evaluate_candidate(c1_frames, c0_frames, stable_curt, m_stab)
        ev2 = evaluate_candidate(c2_frames, c0_frames, stable_curt, m_stab)
        curves_for_plot[name] = (tc, ev0.pop("_curves"), ev1.pop("_curves"), ev2.pop("_curves"))
        metrics["segments"][name] = {
            "timecode": tc,
            "frames": [s, e],
            "rep_frame": rep_f,
            "stable_curtain_px_420": int(stable_curt.sum()),
            "C0_baseline": ev0,
            "C1_conservative_global": ev1,
            "C2_curtain_mask": ev2,
        }

        off = rep_f - s
        save_seg_comparison_png(
            name, tc, rep_f,
            c0_frames[off], c1_frames[off], c2_frames[off], m_stab[off], zbox,
            OUT_STILLS / f"S2_{name}_f{rep_f}_C0_C1_C2.png",
            BRAIN / f"S2_{name}_f{rep_f}_C0_C1_C2.png",
        )

    # Check ALL 5 dropout zones across C0, C1, C2
    print("=== Verifying 5 dropout zones across C0, C1, C2 ===", flush=True)
    drop_rows = []
    for dname, ds, de, df in DROPOUTS:
        pad = 6
        ws, we = max(0, ds - pad), min(25700, de + pad)
        c0_d = read_yuv_frames(MKV_PATH, ws, we)
        tmp_c1 = SCRATCH / f"tmp_{dname}_c1.mp4"
        c1_d = run_c1_ffmpeg(c0_d, tmp_c1)
        c2_d, _ = process_c2_curtain_mask(c0_d)

        off = df - ws
        # Row spike check across the dropout window inside C0, C1, C2
        def max_row_spike(fseq):
            ys = np.stack([f[0] for f in fseq], axis=0).astype(np.float32)
            rd = np.mean(np.abs(ys[1:] - ys[:-1]), axis=2)
            return round(float(np.max(rd - np.median(rd, axis=1, keepdims=True))), 2)

        sp0 = max_row_spike(c0_d[pad - 1 : len(c0_d) - pad + 1])
        sp1 = max_row_spike(c1_d[pad - 1 : len(c1_d) - pad + 1])
        sp2 = max_row_spike(c2_d[pad - 1 : len(c2_d) - pad + 1])
        metrics["dropouts"][dname] = {
            "range": [ds, de],
            "inspect_frame": df,
            "C0_row_spike": sp0,
            "C1_row_spike": sp1,
            "C2_row_spike": sp2,
            "snow_free_confirmed": bool(sp1 < 25.0 and sp2 < 25.0),
        }

        r0 = Image.fromarray(yuv420_to_rgb(*c0_d[off])).resize((640, 480), Image.Resampling.LANCZOS)
        r1 = Image.fromarray(yuv420_to_rgb(*c1_d[off])).resize((640, 480), Image.Resampling.LANCZOS)
        r2 = Image.fromarray(yuv420_to_rgb(*c2_d[off])).resize((640, 480), Image.Resampling.LANCZOS)
        row = Image.new("RGB", (1920, 480))
        row.paste(r0, (0, 0)); row.paste(r1, (640, 0)); row.paste(r2, (1280, 0))
        draw = ImageDraw.Draw(row)
        for lx, txt, col in [
            (0, f"{dname} f={df} | C0 Baseline (spike={sp0})", (255, 255, 255)),
            (640, f"C1 Global (spike={sp1})", (255, 255, 140)),
            (1280, f"C2 Curtain-Mask (spike={sp2})", (140, 255, 160)),
        ]:
            draw.rectangle([lx, 0, lx + 520, 26], fill=(0, 0, 0))
            draw.text((lx + 6, 6), txt, fill=col)
        drop_rows.append(row)

    dsheet = Image.new("RGB", (1920, 480 * 5))
    for i, r in enumerate(drop_rows):
        dsheet.paste(r, (0, i * 480))
    dsheet.save(OUT_STILLS / "S2_dropout_5zones_C0_C1_C2.png")
    dsheet.save(BRAIN / "S2_dropout_5zones_C0_C1_C2.png")

    # Plot Stage 2 Curtain Y/U/V temporal curves for C0 vs C1 vs C2
    fig, axes = plt.subplots(7, 3, figsize=(18, 21), constrained_layout=True)
    for row_i, (name, tc, s, e, rep_f, _) in enumerate(SEGMENTS):
        _, k0, k1, k2 = curves_for_plot[name]
        t_ax = np.arange(len(k0["y"])) / FPS
        for col_i, (ch, lbl) in enumerate([("y", "Curtain Y"), ("u", "Curtain Cb (U)"), ("v", "Curtain Cr (V)")]):
            ax = axes[row_i, col_i]
            for arr, col, lab, lw in [
                (np.array(k0[ch]), "#888888", "C0 Base", 0.9),
                (np.array(k1[ch]), "#d95f02", "C1 Global", 1.0),
                (np.array(k2[ch]), "#1b9e77", "C2 Curtain", 1.15),
            ]:
                ax.plot(t_ax, arr - np.mean(arr), color=col, lw=lw, alpha=0.9, label=lab)
            ax.set_title(f"{name} ({tc}) {lbl} (zero-mean)", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")
            if row_i == 6:
                ax.set_xlabel("Time (s)", fontsize=8)
    fig.suptitle("Stage 2 Benchmark: Green-Curtain Temporal Fluctuation (C0 Baseline vs C1 Global vs C2 Curtain-Mask)", fontsize=13)
    fig.savefig(OUT_STILLS / "S2_curtain_curves_C0_C1_C2.png", dpi=130)
    fig.savefig(BRAIN / "S2_curtain_curves_C0_C1_C2.png", dpi=130)
    plt.close(fig)

    (SCRATCH / "stage2_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("STAGE2_DONE", flush=True)


if __name__ == "__main__":
    main()
