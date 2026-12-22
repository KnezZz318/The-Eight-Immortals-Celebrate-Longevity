"""
Team 4 (`zerg-color-optics`): Bright-Stage Faithful Optical Finishing Engine (v4).

STRICT HARD RULE (#81 User Feedback):
  - ZERO darkening, dimming, or desaturating of the bright festive green stage curtain (ΔY_curtain ≈ 0)!
  - Preserves original bright, festive 1987 stage exposure & vibrant colors.
  - Performs ONLY surgical foreground-edge optical spill cleanup (warm-neutral, zero violet),
    gentle highlight/white-silk protection, Luma-Guided VHS chroma de-bleed (crisp gold 业余曲艺
    & clean hair/robe edges), and clean haloless optical micro-contrast (with --for-ai-sr toggle
    for Phase 2 fusion on top of winning GPU AI-SR engines).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import subprocess as sp
import time
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter, uniform_filter


@dataclass
class BrightStageParams:
    # Curtain MUST remain 100% faithful bright festive green (ΔY ≈ 0, zero darkening!)
    curtain_luma_scale: float = 1.00
    curtain_sat_scale: float = 1.00
    curtain_hue_shift_deg: float = 0.0
    # Subtle foreground-edge-only spill cleanup (strictly non-curtain, warm-neutral anchored!)
    despill_strength: float = 0.56        # Gentle cleanup of green haze on hair/neck/white-silk rims
    cyan_spill_coupling: float = 0.95     # Exact physical (0, 1.0, 0.76) bounce vector -> zero violet!
    # Lively, spirited, bright stage vibrance ("颜色稍微饱和点，显得有气色、有精神气" — #88)
    fg_vibrance: float = 0.22             # Smooth anti-clip vibrance lift on robes/props (peaks at S~0.4)
    black_toe_strength: float = 0.09      # Crisp clean blacks for lively pop (NO moody darkening!)
    midtone_contrast: float = 0.06        # Spirited foreground 3D pop at full bright exposure
    highlight_shoulder: float = 0.09      # Gentle forehead protection while preserving bright eye catchlights!
    highlight_desat: float = 0.08         # Keeps highlights luminous & spirited without clipping
    white_silk_neutralize: float = 0.52   # Clean radiant bright ivory-white silk (removes cold lavender)
    # Healthy rosy-warm skin vitality ("有气色"), festive red tablecloth & gleaming gold embroidery
    skin_sat_cap: float = 0.62            # Healthy lively skin saturation ceiling (anti-clip only)
    skin_mid_richness: float = 0.12       # +12% warm rosy skin vitality in midtones ("有气色"!)
    skin_hue_nudge_deg: float = 0.8       # Preserves healthy warm-rosy glow without shifting orange
    red_sat_scale: float = 1.02           # Rich celebratory festive crimson-red tablecloth (anti-clip <=0.96)
    red_hue_shift_deg: float = -1.8       # Clean vibrant imperial-festive red (less orange-bleed)
    red_luma_scale: float = 0.99
    gold_boost: float = 0.22              # Sparkling festive gold embroidery (业余曲艺 群贤共乐)
    # Spatial optical clarity & VHS chroma de-bleed (Bright-Stage Optical mode)
    guided_chroma_strength: float = 0.52  # Edge-gated Y->Cb/Cr snapping (kills red/green bleed!)
    # v6: Optical Silhouette-Normal Warp-Sharp (collapses 10px VHS green-grey face/head smudge -> 2-3px crisp edge!)
    silhouette_warp_px: float = 2.6       # Bilinear advection along ∇(G-R) silhouette normal (ZERO ringing!)
    silhouette_luma_tighten: float = 0.42 # MinMax-clamped overshoot-free edge tightening on silhouettes
    # v6: Robe-Targeted Multi-Scale Silk-Fold Sculptor ("长袍褶皱体现出来，不要磨平了" — #105!)
    robe_fold_fine: float = 0.34          # Fine seam/button/cuff weave (sigma=1.5px, minmax-clamped)
    robe_fold_mid: float = 0.42           # Primary silk changshan pleats/wrinkles (sigma=4.8px, soft-tanh)
    robe_fold_drape: float = 0.24         # Broad 3D silk drape relief (especially white/pale-grey silk!)
    clarity_fine: float = 0.16            # Clean haloless fine micro-contrast (faces/eyes/catchlights)
    clarity_form: float = 0.06            # Subtle overall 3D form relief
    grain_strength: float = 0.0           # Default OFF (optional subtle 0.005 for AI-SR fusion if desired)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def circular_hue_weight(hue_deg: np.ndarray, center: float, inner_half: float, outer_half: float) -> np.ndarray:
    d = np.abs(((hue_deg - center + 180.0) % 360.0) - 180.0)
    return 1.0 - smoothstep(inner_half, outer_half, d)


def rgb_to_hsv(rgb: np.ndarray):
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


def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h6 = (h % 360.0) / 60.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def rgb_to_ycbcr709(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.1145721 * r - 0.3854279 * g + 0.5 * b
    cr = 0.5 * r - 0.4541529 * g - 0.0458471 * b
    return y, cb, cr


def ycbcr709_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + 1.5748 * cr
    g = y - 0.1873243 * cb - 0.4681243 * cr
    b = y + 1.8556 * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def compute_curtain_protection_matte(rgb: np.ndarray) -> np.ndarray:
    """
    Smooth C1 protection matte for the bright green stage curtain.
    Where w_curt == 1.0, pixels pass through 100% UNTOUCHED in brightness, hue, and saturation!
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, v = rgb_to_hsv(rgb)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    w_hue = circular_hue_weight(h, 162.0, 18.0, 36.0)
    w_sat = smoothstep(0.30, 0.56, s)
    w_gr = smoothstep(0.14, 0.32, g - r)
    w_gb = smoothstep(-0.04, 0.08, g - b * 0.90)
    w_y = smoothstep(0.08, 0.20, y)
    return (w_hue * w_sat * w_gr * w_gb * w_y).astype(np.float32)


def bright_stage_pointwise(rgb_in: np.ndarray, params: BrightStageParams) -> np.ndarray:
    """
    Pure pointwise (65^3 3D-LUT-compilable!) Bright-Stage Faithful Finishing Science.
    Guarantees ΔY_curtain ≈ 0 and 100% original festive stage brightness while subtly
    cleaning foreground-edge green spill & protecting highlights/white-silk/skin.
    """
    rgb = np.clip(rgb_in.astype(np.float32), 0.0, 1.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, v = rgb_to_hsv(rgb)
    y0 = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # ------------------------------------------------------------------
    # 1. CURTAIN PROTECTION MATTE (100% BRIGHT CURTAIN PRESERVED!)
    # ------------------------------------------------------------------
    w_curt = compute_curtain_protection_matte(rgb)
    w_fg = 1.0 - w_curt

    # ------------------------------------------------------------------
    # 2. SUBTLE FOREGROUND-EDGE-ONLY SPILL CLEANUP (ZERO VIOLET!)
    # ------------------------------------------------------------------
    # Only touches non-curtain spill band (olive/green haze on hair, ears, cheeks, white silk)
    # Never touches pure curtain (w_fg=0), gold embroidery (<48 deg), or indigo robes (>205 deg)
    w_spill_hue = smoothstep(48.0, 82.0, h) * (1.0 - smoothstep(182.0, 206.0, h))
    # Cap spill action smoothly so only genuine foreground spill (moderate G-R, non-curtain) is cleaned
    w_fg_spill_cap = 1.0 - smoothstep(0.22, 0.40, g - r)
    shadow_soft = 0.75 + 0.25 * smoothstep(0.12, 0.38, y0)
    spill_gain = params.despill_strength * shadow_soft * w_fg * w_fg_spill_cap * w_spill_hue

    # Exact physical linear curtain-bounce subtraction (vector = [0, 1.0, 0.76])
    g_natural_floor = 0.64 * r + 0.36 * b
    g_excess = np.maximum(0.0, g - g_natural_floor)
    dg = g_excess * spill_gain
    b_floor = np.minimum(b, 0.34 * r)
    db_cyan = np.minimum(np.maximum(0.0, b - b_floor), dg * 0.76 * params.cyan_spill_coupling)

    # Preserve foreground edge luminance gently so removing spill never leaves a dark ring against bright curtain!
    luma_lost = 0.7152 * dg + 0.0722 * db_cyan
    comp_w = (0.35 + 0.40 * smoothstep(0.35, 0.75, y0)) * spill_gain
    r1 = np.clip(r + luma_lost * comp_w, 0.0, 1.0)
    g1 = np.clip(g - dg + luma_lost * comp_w * 0.96, 0.0, 1.0)
    b1 = np.clip(b - db_cyan + luma_lost * comp_w * 0.92, 0.0, 1.0)

    # Guard: NEVER dip G below B1 when pixel was originally green-dominant (zero violet/magenta!)
    was_green_dom = (g >= b).astype(np.float32) * w_spill_hue * w_fg
    g1 = np.maximum(g1, b1 * 1.01 * was_green_dom)

    rgb1 = np.stack([r1, g1, b1], axis=-1)

    # ------------------------------------------------------------------
    # 3. GENTLE WHITE-SILK NEUTRALIZATION (FIX COLD LAVENDER AWB ONLY)
    # ------------------------------------------------------------------
    h2, s2, v2 = rgb_to_hsv(rgb1)
    y2 = 0.2126 * rgb1[..., 0] + 0.7152 * rgb1[..., 1] + 0.0722 * rgb1[..., 2]
    w_lavender_white = (
        smoothstep(0.45, 0.72, y2)
        * (1.0 - smoothstep(0.10, 0.24, s2))
        * circular_hue_weight(h2, 298.0, 48.0, 76.0)
        * w_fg
    )
    ivory_target = np.stack([
        np.clip(y2 * 1.008, 0.0, 1.0),
        np.clip(y2 * 1.000, 0.0, 1.0),
        np.clip(y2 * 0.986, 0.0, 1.0),
    ], axis=-1)
    wlw = (params.white_silk_neutralize * w_lavender_white)[..., None]
    rgb2 = rgb1 * (1.0 - wlw) + ivory_target * wlw

    # ------------------------------------------------------------------
    # 4. SPIRITED VIBRANCE, HEALTHY ROSY SKIN ("有气色"), FESTIVE RED & GOLD
    # ------------------------------------------------------------------
    h3, s3, v3 = rgb_to_hsv(rgb2)
    y3 = 0.2126 * rgb2[..., 0] + 0.7152 * rgb2[..., 1] + 0.0722 * rgb2[..., 2]

    # (a) Smooth anti-clip Broadcast Vibrance on foreground robes/props (never blows out neutrals or saturated colors!)
    #     Protects pure white silk (S < 0.09) and deep blacks (Y < 0.08) so whites stay luminous & clean!
    vib_mask = smoothstep(0.08, 0.22, s3) * smoothstep(0.08, 0.24, y3) * (1.0 - smoothstep(0.84, 0.98, y3)) * w_fg
    s_vib = np.clip(s3 + params.fg_vibrance * s3 * np.power(1.0 - s3, 1.35) * vib_mask, 0.0, 0.96)

    # (b) Healthy rosy-warm skin vitality ("有气色、有精神气")
    w_skin = (
        circular_hue_weight(h3, 24.0, 12.0, 20.0)
        * smoothstep(0.13, 0.26, s3)
        * smoothstep(0.22, 0.40, y3)
        * w_fg
    )
    skin_mid_env = smoothstep(0.22, 0.42, y3) * (1.0 - smoothstep(0.72, 0.92, y3))
    s_skin_warm = s3 * (1.0 + params.skin_mid_richness * skin_mid_env)
    s_skin_out = np.where(
        s_skin_warm > params.skin_sat_cap,
        params.skin_sat_cap + (s_skin_warm - params.skin_sat_cap) * 0.48,
        s_skin_warm,
    )
    # Slight healthy rosy-warm glow on midtone skin luminance (+1.5% brightness vitality, never clips highlights)
    v_skin = np.clip(v3 * (1.0 + 0.016 * skin_mid_env), 0.0, 1.0)
    reddish_skin_w = circular_hue_weight(h3, 16.0, 5.0, 10.0)
    h_skin = (h3 + params.skin_hue_nudge_deg * reddish_skin_w) % 360.0

    # (c) Celebratory festive red tablecloth (rich vibrant red without neon clipping)
    w_red = (
        circular_hue_weight(h3, 9.0, 8.0, 14.0)
        * smoothstep(0.58, 0.80, s3)
        * (1.0 - smoothstep(0.45, 0.68, y3))
        * w_fg
    )
    h_red = (h3 + params.red_hue_shift_deg) % 360.0
    s_red = np.clip(s3 * params.red_sat_scale, 0.0, 0.95)
    v_red = np.clip(v3 * params.red_luma_scale, 0.0, 1.0)

    # (d) Gleaming festive antique gold embroidery (业余曲艺 群贤共乐)
    w_gold = (
        circular_hue_weight(h3, 42.0, 7.0, 14.0)
        * smoothstep(0.32, 0.52, s3)
        * smoothstep(0.38, 0.56, y3)
        * w_fg
    )
    h_gold = (h3 + 1.5) % 360.0
    s_gold = np.clip(s3 + 0.05 * params.gold_boost * (1.0 - s3 * 0.5), 0.0, 0.94)
    v_gold = np.clip(v3 * (1.0 + 0.045 * params.gold_boost), 0.0, 1.0)

    w_skin_eff = w_skin * (1.0 - w_red) * (1.0 - w_gold * 0.7)
    w_other_fg = np.clip(1.0 - w_skin_eff - w_red - w_gold, 0.0, 1.0)
    dh = (
        ((h_skin - h3 + 180.0) % 360.0 - 180.0) * w_skin_eff
        + ((h_red - h3 + 180.0) % 360.0 - 180.0) * w_red
        + ((h_gold - h3 + 180.0) % 360.0 - 180.0) * w_gold
    )
    h_out = (h3 + dh) % 360.0
    s_out = (
        s_vib * w_other_fg
        + s_skin_out * w_skin_eff
        + s_red * w_red
        + s_gold * w_gold
    )
    v_out = (
        v3
        + (v_skin - v3) * w_skin_eff
        + (v_red - v3) * w_red
        + (v_gold - v3) * w_gold
    )
    rgb3 = hsv_to_rgb(h_out, np.clip(s_out, 0.0, 1.0), np.clip(v_out, 0.0, 1.0))

    # ------------------------------------------------------------------
    # 5. GENTLE FOREGROUND HIGHLIGHT PROTECTION (CURTAIN 100% UNCHANGED & EYE CATCHLIGHTS PRESERVED!)
    # ------------------------------------------------------------------
    y_pre, cb_pre, cr_pre = rgb_to_ycbcr709(rgb3)

    # Light black-floor crispness (foreground shadows only, never dims curtain!)
    toe_pull = params.black_toe_strength * np.power(1.0 - smoothstep(0.0, 0.22, y_pre), 1.8) * y_pre * w_fg
    y_t = np.maximum(0.0, y_pre - toe_pull)

    # Light foreground midtone separation (curtain weight = 0 -> ΔY_curtain = 0!)
    s_wave = np.sin(np.pi * np.clip(y_t, 0.0, 1.0)) * (y_t - 0.42)
    y_t = np.clip(y_t + params.midtone_contrast * s_wave * w_fg, 0.0, 1.0)

    # Gentle highlight shoulder on broad glare (Y=0.78..0.96) while leaving sparkling 0.96..1.00 eye catchlights crisp!
    hi_excess = np.maximum(0.0, y_t - 0.78) / 0.22
    shoulder_pull = params.highlight_shoulder * 0.16 * (hi_excess * hi_excess) * (1.0 - 0.5 * smoothstep(0.94, 1.0, y_t)) * w_fg
    y_final = np.clip(y_t - shoulder_pull, 0.0, 1.0)

    ratio = np.where(y_pre > 1e-4, y_final / np.maximum(y_pre, 1e-4), 1.0)
    chroma_scale = np.clip(np.power(np.clip(ratio, 0.50, 1.25), 0.70), 0.70, 1.12)
    hi_desat_w = smoothstep(0.76, 0.97, y_pre) * w_fg
    chroma_scale = chroma_scale * (1.0 - params.highlight_desat * hi_desat_w)

    rgb_fg_final = ycbcr709_to_rgb(y_final, cb_pre * chroma_scale, cr_pre * chroma_scale)

    # Exact identity anchor on pure curtain pixels (mathematically guarantees ΔY_curtain ≈ 0.000!)
    wc = w_curt[..., None]
    rgb_final = rgb_fg_final * (1.0 - wc) + rgb * wc
    return np.clip(rgb_final, 0.0, 1.0).astype(np.float32)


def build_lut_table(params: BrightStageParams, size: int = 65) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    r, g, b = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    mapped = bright_stage_pointwise(pts, params)
    return mapped.reshape(size, size, size, 3).astype(np.float32)


def apply_lut_table_trilinear(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    n = lut.shape[0]
    scale = float(n - 1)
    coords = np.clip(rgb, 0.0, 1.0) * scale
    i0 = np.floor(coords).astype(np.int32)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (coords - i0).astype(np.float32)
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    r1, g1, b1 = i1[..., 0], i1[..., 1], i1[..., 2]

    c00 = lut[r0, g0, b0] * (1.0 - fb) + lut[r0, g0, b1] * fb
    c01 = lut[r0, g1, b0] * (1.0 - fb) + lut[r0, g1, b1] * fb
    c10 = lut[r1, g0, b0] * (1.0 - fb) + lut[r1, g0, b1] * fb
    c11 = lut[r1, g1, b0] * (1.0 - fb) + lut[r1, g1, b1] * fb

    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg
    return np.clip(c0 * (1.0 - fr) + c1 * fr, 0.0, 1.0).astype(np.float32)


def fast_guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int = 4, eps: float = 0.0025) -> np.ndarray:
    k = 2 * radius + 1
    mean_I = uniform_filter(guide, size=k, mode="reflect")
    mean_p = uniform_filter(src, size=k, mode="reflect")
    mean_Ip = uniform_filter(guide * src, size=k, mode="reflect")
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = uniform_filter(guide * guide, size=k, mode="reflect")
    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return uniform_filter(a, size=k, mode="reflect") * guide + uniform_filter(b, size=k, mode="reflect")


def silhouette_normal_warp_sharp(rgb: np.ndarray, warp_px: float = 2.6, luma_tighten: float = 0.42) -> tuple[np.ndarray, np.ndarray]:
    """
    v6 Optical Silhouette De-Smudge (Zero-Ringing, Isoluminant-Safe, ΔY_curtain = 0.0000!):
    Collapses the muddy 8-12px VHS green-grey smear around performers' heads, faces, ears,
    and shoulders against the bright green curtain down to a crisp, natural 2-3px optical edge.
    Works EVEN when Y_face == Y_curtain by guiding advection along the curtain-vs-FG scalar c = G - R!
    Returns (warped_rgb, edge_sil_mask).
    """
    h, w, _ = rgb.shape
    scale_res = w / 1280.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # Smooth scalar separating performer (0.0) from bright green curtain (1.0)
    # Curtain has G-R ~ 0.45..0.65 and B-R ~ 0.30..0.50; skin/hair/robes have G-R <= 0.05!
    c_raw = np.clip((g - r - 0.03) / 0.46, 0.0, 1.0) * smoothstep(-0.08, 0.10, g - b * 0.88)
    c_s = gaussian_filter(c_raw, sigma=1.6 * scale_res)

    # Spatial gradient pointing from performer (0) -> curtain (1)
    gy, gx = np.gradient(c_s)
    gmag = np.sqrt(gx * gx + gy * gy)
    inv_g = 1.0 / (gmag + 0.015)
    nx, ny = gx * inv_g, gy * inv_g

    # Transition bell peaking at 1.0 strictly inside the blurry silhouette ramp (0 inside face & pure curtain!)
    w_band = 4.0 * c_s * (1.0 - c_s)
    w_grad = smoothstep(0.012, 0.048, gmag)
    edge_sil = np.clip(w_band * w_grad, 0.0, 1.0).astype(np.float32)

    if warp_px <= 0.0:
        return rgb, edge_sil

    # Signed displacement:
    #   - Performer side (c_s < 0.48): push sample coordinates INWARD (-n) to pull crisp face/hair/robe to edge
    #   - Curtain side   (c_s > 0.52): push sample coordinates OUTWARD (+n) to pull pure bright curtain to edge
    # Using tanh((c_s - 0.46) * 4.5) makes the edge slightly favor keeping crisp foreground contours cleanly!
    signed_dir = np.tanh((c_s - 0.46) * 4.8)
    disp = warp_px * scale_res * edge_sil * signed_dir

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    # Stronger chroma warp (1.0x) to eradicate wide VHS chroma bleed; slightly gentler luma warp (0.72x) for zero stair-stepping
    y_ch, cb_ch, cr_ch = rgb_to_ycbcr709(rgb)

    src_y_c = np.clip(yy + ny * disp, 0.0, h - 1.0)
    src_x_c = np.clip(xx + nx * disp, 0.0, w - 1.0)
    cb_w = map_coordinates(cb_ch, [src_y_c, src_x_c], order=1, mode="nearest")
    cr_w = map_coordinates(cr_ch, [src_y_c, src_x_c], order=1, mode="nearest")

    src_y_l = np.clip(yy + ny * (disp * 0.72), 0.0, h - 1.0)
    src_x_l = np.clip(xx + nx * (disp * 0.72), 0.0, w - 1.0)
    y_w = map_coordinates(y_ch, [src_y_l, src_x_l], order=1, mode="nearest")

    # Optional overshoot-free local-minmax-clamped luma edge tightening along silhouettes (ZERO black/white ringing!)
    if luma_tighten > 0.0:
        y_blur = gaussian_filter(y_w, sigma=1.4 * scale_res)
        y_lo = minimum_filter(y_w, size=3)
        y_hi = maximum_filter(y_w, size=3)
        y_sharp = np.clip(y_w + luma_tighten * (y_w - y_blur) * edge_sil, y_lo, y_hi)
        y_w = y_sharp

    out_rgb = ycbcr709_to_rgb(y_w, cb_w, cr_w)
    return out_rgb, edge_sil


def apply_bright_optical_frame(
    rgb_in: np.ndarray,
    params: BrightStageParams,
    frame_seed: int = 0,
    enable_spatial: bool = True,
    lut_cache: np.ndarray | None = None,
) -> np.ndarray:
    """
    v6 Bright-Stage Faithful + Crisp Silhouette + Tactile Silk-Fold Optical Finishing Pipeline.
    Zero darkening of curtain (ΔY_curtain ≈ 0.0000); collapses VHS face/head edge smudge;
    sculpts crisp tactile silk robe pleats/wrinkles (`褶皱`) with zero ringing!
    """
    rgb = np.clip(rgb_in.astype(np.float32), 0.0, 1.0)
    h_img, w_img, _ = rgb.shape
    scale_res = w_img / 1280.0

    # 0. v6 Optical Silhouette-Normal Warp-Sharp FIRST (before LUT despill!)
    #    Collapses muddy 10px green-grey face/head/shoulder bleed into a crisp 2-3px natural silhouette!
    if enable_spatial and params.silhouette_warp_px > 0.0:
        rgb_sharp, edge_sil = silhouette_normal_warp_sharp(
            rgb, warp_px=params.silhouette_warp_px, luma_tighten=params.silhouette_luma_tighten
        )
    else:
        rgb_sharp = rgb
        edge_sil = np.zeros((h_img, w_img), dtype=np.float32)

    # 1. Core v5 Vibrant Bright-Stage LUT (ΔY_curtain = 0.0000, rosy 有气色 skin, clean foreground edge despill)
    graded = apply_lut_table_trilinear(rgb_sharp, lut_cache) if lut_cache is not None else bright_stage_pointwise(rgb_sharp, params)
    if not enable_spatial:
        return graded

    y, cb, cr = rgb_to_ycbcr709(graded)

    # 2. Edge-Gated Luma-Guided Chroma De-Bleed (crisp gold 业余曲艺 & sharp interior chroma borders!)
    if params.guided_chroma_strength > 0.0:
        rad_g = max(3, int(round(4 * scale_res)))
        cb_g = fast_guided_filter_gray(y, cb, radius=rad_g, eps=0.0022)
        cr_g = fast_guided_filter_gray(y, cr, radius=rad_g, eps=0.0022)
        k_std = 2 * rad_g + 1
        y_mean = uniform_filter(y, size=k_std, mode="reflect")
        y_var = np.maximum(0.0, uniform_filter(y * y, size=k_std, mode="reflect") - y_mean * y_mean)
        edge_gate = smoothstep(0.042, 0.110, np.sqrt(y_var)) * params.guided_chroma_strength
        cb = cb * (1.0 - edge_gate) + cb_g * edge_gate
        cr = cr * (1.0 - edge_gate) + cr_g * edge_gate

    # 3. Build Smooth Robe/Fabric Mask (foreground robes/cuffs/tablecloth; EXCLUDES curtain & skin!)
    r_g, g_g, b_g = graded[..., 0], graded[..., 1], graded[..., 2]
    w_curt_fast = (
        smoothstep(0.10, 0.30, g_g - r_g)
        * smoothstep(-0.04, 0.10, g_g - b_g * 0.90)
        * smoothstep(0.08, 0.20, y)
    )
    w_curt_s = gaussian_filter(w_curt_fast, sigma=2.0 * scale_res)
    w_fg = 1.0 - w_curt_s

    # Fast YCbCr skin detector (protects faces so skin stays silky-natural while robes get crisp 3D pleats!)
    # Skin sits in Cr > 0.035, Cb < -0.025, Y in 0.24..0.90
    w_skin = (
        smoothstep(0.032, 0.075, cr)
        * (1.0 - smoothstep(-0.025, 0.015, cb))
        * smoothstep(0.22, 0.36, y)
        * w_fg
    )
    w_skin_s = gaussian_filter(w_skin, sigma=3.5 * scale_res)
    sil_guard = 1.0 - 0.72 * gaussian_filter(edge_sil, sigma=2.5 * scale_res)
    w_robe = w_fg * (1.0 - 0.85 * w_skin_s) * sil_guard * smoothstep(0.04, 0.14, y)

    # 4. v6 Robe-Targeted Multi-Scale Silk-Fold Sculptor ("褶皱清晰立体，不磨平！")
    if params.robe_fold_fine > 0.0 or params.robe_fold_mid > 0.0 or params.robe_fold_drape > 0.0:
        y_lo3 = minimum_filter(y, size=3)
        y_hi3 = maximum_filter(y, size=3)

        # (a) Fine seam/button/cuff weave (sigma=1.5px, strictly minmax-clamped -> ZERO ringing!)
        if params.robe_fold_fine > 0.0:
            det_f = y - gaussian_filter(y, sigma=1.5 * scale_res)
            det_f = np.sign(det_f) * np.maximum(0.0, np.abs(det_f) - 0.0025)
            y_fine_cand = y + params.robe_fold_fine * det_f * w_robe
            y = np.clip(y_fine_cand, np.minimum(y, y_lo3), np.maximum(y, y_hi3))

        # (b) Primary silk changshan pleats & wrinkles (sigma=4.8px, soft-tanh clamped -> tactile 3D folds!)
        if params.robe_fold_mid > 0.0:
            det_m = y - gaussian_filter(y, sigma=4.8 * scale_res)
            det_m = 0.072 * np.tanh(det_m / 0.072)
            det_m = np.sign(det_m) * np.maximum(0.0, np.abs(det_m) - 0.003)
            # Extra silk-pleat lift on bright white/pale-grey silk robes (Y > 0.55) so pleats pop clearly!
            white_silk_boost = 1.0 + 0.45 * smoothstep(0.55, 0.84, y)
            y = np.clip(y + params.robe_fold_mid * det_m * w_robe * white_silk_boost, 0.0, 0.996)

        # (c) Broad fabric drape relief (sigma=13px, sculptural 3D depth on white & blue robes!)
        if params.robe_fold_drape > 0.0:
            det_d = y - gaussian_filter(y, sigma=13.0 * scale_res)
            det_d = 0.065 * np.tanh(det_d / 0.065)
            y = np.clip(y + params.robe_fold_drape * det_d * w_robe * smoothstep(0.14, 0.42, y), 0.0, 0.996)

    # 5. Gentle Haloless Overall Clarity (preserves crisp glasses, eyes & catchlights on faces + curtain pleats!)
    if params.clarity_fine > 0.0:
        y_blur_fine = gaussian_filter(y, sigma=1.7 * scale_res)
        det_fine = np.clip(y - y_blur_fine, -0.040, 0.040)
        det_fine = np.sign(det_fine) * np.maximum(0.0, np.abs(det_fine) - 0.004)
        # Apply lightly everywhere (excluding silhouette boundary where warp-sharp already tightened!)
        y = np.clip(y + params.clarity_fine * det_fine * sil_guard, 0.0, 0.998)

    if params.clarity_form > 0.0:
        y_blur_form = gaussian_filter(y, sigma=11.0 * scale_res)
        det_form = np.clip(y - y_blur_form, -0.045, 0.045)
        y = np.clip(y + params.clarity_form * det_form * sil_guard * smoothstep(0.10, 0.30, y), 0.0, 0.998)

    out = ycbcr709_to_rgb(y, cb, cr)

    # 6. Optional ultra-fine organic 35mm texture (OFF by default)
    if params.grain_strength > 0.0:
        rng = np.random.default_rng(20261987 + frame_seed * 10007)
        g_luma = gaussian_filter(rng.standard_normal((h_img, w_img), dtype=np.float32), sigma=0.45)
        g_luma /= (np.std(g_luma) + 1e-6)
        y_out = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        env = smoothstep(0.04, 0.22, y_out) * (1.0 - 0.65 * smoothstep(0.75, 0.97, y_out))
        out = np.clip(out + (g_luma * env * params.grain_strength)[..., None], 0.0, 1.0)

    return out.astype(np.float32)


def export_cube_lut(out_path: Path, params: BrightStageParams, size: int = 65, title: str = "Baxian_BrightStage_Faithful") -> Path:
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    mapped = bright_stage_pointwise(pts, params)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    arr_str = "\n".join(f"{x[0]:.6f} {x[1]:.6f} {x[2]:.6f}" for x in mapped)
    out_path.write_text("\n".join(lines) + "\n" + arr_str + "\n", encoding="utf-8")
    return out_path


def apply_ffmpeg_lut_video(
    in_mp4: Path,
    out_mp4: Path,
    cube_lut: Path,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    cas_strength: float = 0.14,
    cq: int = 16,
) -> float:
    """Fast multi-threaded FFmpeg 65^3 3D-LUT + optional gentle CAS + NVENC finishing pass."""
    lut_escaped = str(cube_lut).replace("\\", "/").replace(":", r"\:")
    vf_parts = [
        "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
        f"lut3d=file='{lut_escaped}':interp=tetrahedral",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    ]
    if cas_strength > 0:
        vf_parts.append(f"cas=strength={cas_strength:.2f}:planes=1")

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_threads", "12"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(in_mp4)]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += [
        "-an", "-sn",
        "-vf", ",".join(vf_parts),
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
        "-g", "50", "-bf", "2", "-spatial-aq", "1", "-aq-strength", "6",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    t0 = time.perf_counter()
    sp.run(cmd, check=True)
    return time.perf_counter() - t0


_WORKER_LUT = None
_WORKER_PARAMS = None


def _init_worker(params: BrightStageParams, lut_cache: np.ndarray):
    global _WORKER_LUT, _WORKER_PARAMS
    _WORKER_PARAMS = params
    _WORKER_LUT = lut_cache


def _process_worker(item: tuple[int, np.ndarray]) -> bytes:
    idx, rgb_u8 = item
    rgb = rgb_u8.astype(np.float32) / 255.0
    out = apply_bright_optical_frame(rgb, _WORKER_PARAMS, frame_seed=idx, enable_spatial=True, lut_cache=_WORKER_LUT)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8).tobytes()


def apply_optical_video(
    in_mp4: Path,
    out_mp4: Path,
    params: BrightStageParams,
    start_frame: int = 0,
    num_frames: int | None = None,
    cq: int = 16,
    workers: int = 12,
) -> tuple[int, float]:
    """Run multi-core Bright-Stage Optical Finishing via PyAV + NVENC pipe."""
    t0 = time.perf_counter()
    lut_cache = build_lut_table(params, size=65)
    container = av.open(str(in_mp4))
    stream = container.streams.video[0]
    w, h = stream.width, stream.height
    fps = float(stream.average_rate or 25)

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6g}",
        "-i", "-",
        "-vf", "zscale=matrixin=gbr:rangein=full:primariesin=709:transferin=709:matrix=709:range=limited:primaries=709:transfer=709,format=yuv420p",
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
        "-g", "50", "-bf", "2", "-spatial-aq", "1", "-aq-strength", "6",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = sp.Popen(cmd, stdin=sp.PIPE)
    processed = 0
    batch_size = max(16, workers * 4)

    def frame_iter():
        nonlocal processed
        for idx, frame in enumerate(container.decode(stream)):
            if idx < start_frame:
                continue
            if num_frames is not None and processed >= num_frames:
                break
            processed += 1
            yield (idx, frame.to_ndarray(format="rgb24"))

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(params, lut_cache)) as ex:
        buf = []
        for item in frame_iter():
            buf.append(item)
            if len(buf) >= batch_size:
                for raw_bytes in ex.map(_process_worker, buf):
                    proc.stdin.write(raw_bytes)
                buf.clear()
        if buf:
            for raw_bytes in ex.map(_process_worker, buf):
                proc.stdin.write(raw_bytes)

    container.close()
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg nvenc failed ({ret}) for {out_mp4}")
    return processed, time.perf_counter() - t0


def build_preset(name: str = "bright_faithful", for_ai_sr: bool = False, grain: float | None = None) -> BrightStageParams:
    p = BrightStageParams()
    if for_ai_sr:
        # AI-SR already sharpened faces/eyes — keep overall face clarity gentle,
        # while STILL applying full v6 Silhouette De-Smudge + Tactile Silk-Fold Sculptor on robes!
        p.clarity_fine = 0.06
        p.clarity_form = 0.04
        p.guided_chroma_strength = 0.48
        p.silhouette_warp_px = 2.6
        p.silhouette_luma_tighten = 0.38
        p.robe_fold_fine = 0.32
        p.robe_fold_mid = 0.40
        p.robe_fold_drape = 0.22
    if grain is not None:
        p.grain_strength = grain
    return p


def main():
    ap = argparse.ArgumentParser(description="Team 4 Bright-Stage Faithful Optical Finishing Engine (v4)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["lut", "optical"], default="lut")
    ap.add_argument("--for-ai-sr", action="store_true", help="Gentle clarity preset tuned for AI-SR fusion")
    ap.add_argument("--grain", type=float, default=None, help="Optional fine 35mm grain (default 0.0)")
    ap.add_argument("--export-lut", type=str, default=None)
    ap.add_argument("--lut-file", type=str, default=None)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--cq", type=int, default=16)
    args = ap.parse_args()

    params = build_preset("bright_faithful", for_ai_sr=args.for_ai_sr, grain=args.grain)
    in_path, out_path = Path(args.input), Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.export_lut:
        export_cube_lut(Path(args.export_lut), params)

    if in_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        img = np.asarray(Image.open(in_path).convert("RGB"), dtype=np.float32) / 255.0
        lut_cache = build_lut_table(params, size=65)
        out = apply_bright_optical_frame(img, params, frame_seed=0, enable_spatial=(args.mode == "optical"), lut_cache=lut_cache)
        Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(out_path)
    else:
        if args.mode == "lut":
            lut_p = Path(args.lut_file) if args.lut_file else out_path.with_suffix(".cube")
            if not lut_p.exists():
                export_cube_lut(lut_p, params)
            dur = (args.num_frames / 25.0) if args.num_frames else None
            st = (args.start_frame / 25.0) if args.start_frame > 0 else None
            apply_ffmpeg_lut_video(in_path, out_path, lut_p, start_sec=st, duration_sec=dur,
                                   cas_strength=0.06 if args.for_ai_sr else 0.14, cq=args.cq)
        else:
            apply_optical_video(in_path, out_path, params, start_frame=args.start_frame, num_frames=args.num_frames, cq=args.cq)


if __name__ == "__main__":
    main()
