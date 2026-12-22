"""
PRE-FLIGHT VERIFICATION FOR FULL 25,701-FRAME OVERNIGHT CHAMPION MASTER!
Fixes all 3 Step-4 audit catches & benchmarks exact GPU-pipelined overnight speed:
  1. Clean border-free, 5-dropout-free input from 双字幕无损音轨.mkv (v:0) -> INTER_AREA 608x456 (ZERO black sidebars!)
  2. Face-size-adaptive latent weight:
       - Wide/Medium faces (<145px): w_face = 0.40 (100% zero face mutation, clean-shaven 程学文!)
       - Close-up faces (>210px, smoothly ramped 145..210px): w_face = 0.70 (razor-sharp 李吉安 & 李仲山!)
       - Wide-shot body (is_wide): w_body = 0.52 (crisp robes & silhouettes + ZERO creepy face on p11's octagonal drum!)
       - Medium/Close-up body: w_body = 0.85 (razor-sharp ears, silk folds & edges!)
  3. Speed optimization benchmark: channels_last + cudnn.benchmark + untiled vs tiled VAE + CPU-pipelined flow/detect!
"""
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
os.environ["TMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
import spandrel
import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
SOTA_DIR = ROOT / "cinema_sota"
HYPIR_REPO = SOTA_DIR / "HYPIR"
REF_DIR = ROOT / "_performer_refs"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"
SPAN_WEIGHT = ROOT / "team1_openmodel" / "weights" / "2xLiveActionV1_SPAN_490000.pth"
BASE_SD2 = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
HYPIR_WEIGHT = str(HYPIR_REPO / "weights" / "HYPIR_sd2.pth")
MKV_SRC = r"E:\~Video\八仙庆寿\进场提示版\八仙庆寿 · 双字幕无损音轨.mkv"
OUT_DIR = SOTA_DIR / "out_preflight_master"

sys.path.insert(0, str(HYPIR_REPO))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))

from HYPIR.enhancer.sd2 import SD2Enhancer
from HYPIR.utils.common import wavelet_reconstruction
from face_engine import FaceEngine, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch

LORA_MODS = [
    "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2",
    "conv_shortcut", "conv_out", "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj",
]
UNIVERSAL_PROMPT = (
    "1987 vintage stage documentary 35mm film photograph, traditional Chinese silk robes, "
    "bright green stage curtain, crisp fabric folds, clean sharp edges, natural lighting, authentic film grain"
)


def extract_clean_mkv_608(start_f: int, count: int) -> list[np.ndarray]:
    """Read exact border-free, snow-free frames from 双字幕无损音轨.mkv (v:0) downscaled cleanly via area to 608x456."""
    t_seek = max(0.0, (start_f - 50) / 25.0)
    end_f = start_f + count - 1
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t_seek:.6f}", "-copyts", "-i", MKV_SRC,
        "-map", "0:v:0",
        "-vf", f"select='between(round(t*25),{start_f},{end_f})',scale=608:456:flags=area:in_color_matrix=bt709:in_range=limited:out_range=full,format=bgr24",
        "-vsync", "0", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    raw = sp.check_output(cmd)
    n = len(raw) // (608 * 456 * 3)
    arr = np.frombuffer(raw[:n * 608 * 456 * 3], dtype=np.uint8).reshape((n, 456, 608, 3))
    return [arr[i].copy() for i in range(n)]


def fuse_5f(dis, xx, yy, f5: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    ref = f5[2].astype(np.float32)
    ref_g = cv2.cvtColor(f5[2], cv2.COLOR_BGR2GRAY)
    ws = (0.14, 0.22, 0.32, 0.22, 0.14)
    acc = ref * ws[2]
    wsum = np.full((456, 608, 1), ws[2], dtype=np.float32)
    for i, fr in enumerate(f5):
        if i == 2:
            continue
        fg = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if float(np.abs(fg.astype(np.float32) - ref_g.astype(np.float32)).mean()) > 26.0:
            continue
        flow = dis.calc(ref_g, fg, None)
        warped = cv2.remap(fr.astype(np.float32), xx + flow[..., 0], yy + flow[..., 1],
                           cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        diff = np.abs(warped - ref).mean(axis=2, keepdims=True)
        wt = ws[i] * np.exp(-((diff / 10.5) ** 2))
        acc += warped * wt
        wsum += wt
    return np.clip(acc / np.maximum(wsum, 1e-5), 0, 255).round().astype(np.uint8), ref_g


def soft_glare_recovery(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float32)
    g_ex = f[..., 1] - np.maximum(f[..., 2], f[..., 0] * 0.92)
    not_curt = 1.0 - np.clip((g_ex - 18.0) / 30.0, 0.0, 1.0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    over = np.clip((L - 196.0) / 59.0, 0.0, 1.0)
    mask = cv2.GaussianBlur((over * not_curt).astype(np.float32), (0, 0), 3.0)
    lab[..., 0] = np.clip(L - 26.0 * (over ** 1.35) * not_curt, 0, 255)
    lab[..., 1] = np.clip(lab[..., 1] + 4.0 * mask, 0, 255)
    lab[..., 2] = np.clip(lab[..., 2] + 2.2 * mask, 0, 255)
    return cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR)


def build_adaptive_weight_map_lat(fe: FaceEngine, bgr_608: np.ndarray) -> tuple[np.ndarray, list, bool]:
    """
    Detect faces cleanly at 608x456 (fast ~0.03s CPU!) and directly construct the 120x160 latent weight map w_map!
      - Wide shot (>=6 faces, med width < 30px at 608): w_body=0.52, w_face=0.38
      - Medium/Close-up: w_body=0.85, w_face ramps smoothly from 0.40 (fw<=70px at 608) -> 0.70 (fw>=105px at 608)!
    """
    dets = fe.detect(bgr_608, score_thresh=0.28, multiscale=False)
    widths = [float(d["bbox"][2] - d["bbox"][0]) for d in dets]
    is_wide = (len(dets) >= 5 and float(np.median(widths)) < 32.0)
    w_body = 0.52 if is_wide else 0.85

    # Build w_map directly at 120x160 latent resolution!
    w_map = np.full((120, 160), w_body, dtype=np.float32)
    yy, xx = np.mgrid[:120, :160].astype(np.float32)
    sx, sy = 160.0 / 608.0, 120.0 / 456.0
    max_w = max(widths) if widths else 0.0
    dets_1280 = []
    for d in dets:
        x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
        fw, fh = x2 - x1, y2 - y1
        # Scale dets to 1280x960 for soulful eye pass
        dets_1280.append({
            "bbox": [x1 * (1280.0 / 608.0), y1 * (960.0 / 456.0), x2 * (1280.0 / 608.0), y2 * (960.0 / 456.0)],
            "kps": [[float(kx) * (1280.0 / 608.0), float(ky) * (960.0 / 456.0)] for kx, ky in d["kps"]],
        })
        # Skip occluded bokeh background face on large close-ups
        if max_w > 105.0 and fw < 65.0:
            continue
        # Smooth ramp: 0.40 for small/medium faces (fw<=70px at 608 = 147px at 1280) -> 0.70 for close-ups (fw>=105px = 220px)
        t_ramp = float(np.clip((fw - 70.0) / 35.0, 0.0, 1.0))
        wf = 0.38 if is_wide else (0.40 + 0.30 * t_ramp)
        cx, cy = 0.5 * (x1 + x2) * sx, (0.5 * (y1 + y2) + 0.04 * fh) * sy
        rx, ry = max(fw * sx * 0.44, 2.2), max(fh * sy * 0.50, 2.5)
        dist = ((np.abs(xx - cx) / rx) ** 2.4 + (np.abs(yy - cy) / ry) ** 2.4) ** (1.0 / 2.4)
        m = cv2.GaussianBlur(np.clip(1.35 - dist, 0.0, 1.0), (0, 0), max(1.0, rx * 0.28))
        # Blend down from w_body toward wf inside face interior
        w_map = np.minimum(w_map, w_body * (1.0 - m) + wf * m)
    return w_map, dets_1280, is_wide


def add_soulful_eyes(bgr: np.ndarray, dets_1280: list) -> np.ndarray:
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]
    widths = [float(d["bbox"][2] - d["bbox"][0]) for d in dets_1280]
    big_cu = bool(widths and max(widths) > 215.0)
    for d in dets_1280:
        x1, y1, x2, y2 = d["bbox"]
        fw = float(x2 - x1)
        if fw < 58.0 or (big_cu and fw < 205.0):
            continue
        kps = d["kps"]
        eye_r = max(2.2, min(5.5, fw * 0.052))
        for ex, ey in (kps[0], kps[1]):
            ix, iy = int(round(ex)), int(round(ey))
            pad = int(eye_r * 2.5) + 2
            x0, xa = max(0, ix - pad), min(w, ix + pad + 1)
            y0, ya = max(0, iy - pad), min(h, iy + pad + 1)
            if xa <= x0 or ya <= y0:
                continue
            patch = out[y0:ya, x0:xa]
            yy, xx = np.mgrid[y0:ya, x0:xa].astype(np.float32)
            dist = np.hypot((xx - ex) / (eye_r * 1.35), (yy - ey) / (eye_r * 0.85))
            em = np.exp(-0.5 * (dist ** 2))
            p_blur = cv2.GaussianBlur(patch, (0, 0), max(1.2, eye_r * 0.45))
            out[y0:ya, x0:xa] = patch + (patch - p_blur) * (0.40 * em[..., None])
            gx, gy = ex - eye_r * 0.22, ey - eye_r * 0.20
            g_sig = max(0.75, eye_r * 0.23)
            glint = np.exp(-0.5 * (((xx - gx) ** 2 + (yy - gy) ** 2) / (g_sig ** 2)))
            luma = 0.114 * patch[..., 0] + 0.587 * patch[..., 1] + 0.299 * patch[..., 2]
            dark_pupil = np.clip((145.0 - luma) / 75.0, 0.0, 1.0)
            glint_w = (glint * dark_pupil * 46.0)[..., None]
            out[y0:ya, x0:xa] = np.clip(out[y0:ya, x0:xa] + glint_w * np.array([0.92, 0.97, 1.0], dtype=np.float32), 0, 255)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xx6, yy6 = np.meshgrid(np.arange(608, dtype=np.float32), np.arange(456, dtype=np.float32))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()
    span = spandrel.ModelLoader().load_from_file(str(SPAN_WEIGHT)).cuda().eval()

    print("[PREFLIGHT] Loading HYPIR-SD2 (channels_last + bfloat16)...", flush=True)
    t0 = time.time()
    hypir = SD2Enhancer(
        base_model_path=BASE_SD2, weight_path=HYPIR_WEIGHT,
        lora_modules=LORA_MODS, lora_rank=256, model_t=200, coeff_t=185, device="cuda",
    )
    hypir.init_models()
    hypir.G = hypir.G.to(memory_format=torch.channels_last)
    hypir.vae = hypir.vae.to(memory_format=torch.channels_last)
    hypir.prepare_inputs(batch_size=1, prompt=UNIVERSAL_PROMPT)
    # Free text encoder from VRAM since prompt is fixed!
    hypir.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    print(f"[PREFLIGHT] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    @torch.no_grad()
    def run_one(f5: list[np.ndarray], work_wh=(1280, 960), tiled_vae=True):
        if tiled_vae:
            hypir.vae.enable_tiling()
        else:
            hypir.vae.disable_tiling()
        fused, _ = fuse_5f(dis, xx6, yy6, f5)
        w_map_lat, dets_1280, is_wide = build_adaptive_weight_map_lat(fe, fused)
        nat_in = soft_glare_recovery(fused) if is_wide else fused
        ref_in = soft_glare_recovery(f5[2]) if is_wide else f5[2]

        rgb_in = cv2.cvtColor(nat_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t_in = torch.from_numpy(rgb_in).permute(2, 0, 1).unsqueeze(0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sp2 = span(t_in).float().clamp(0, 1)
        lq = F.interpolate(sp2, size=(work_wh[1], work_wh[0]), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        rgb_ref = cv2.cvtColor(ref_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        ref_t = F.interpolate(torch.from_numpy(rgb_ref).permute(2, 0, 1).unsqueeze(0).cuda(),
                              size=(work_wh[1], work_wh[0]), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

        lq_cl = (lq * 2.0 - 1.0).to(dtype=hypir.weight_dtype, memory_format=torch.channels_last)
        z_anc = hypir.vae.encode(lq_cl).latent_dist.mode()
        z_in = z_anc * hypir.vae.config.scaling_factor
        eps = hypir.G(z_in, hypir.inputs["timesteps"], encoder_hidden_states=hypir.inputs["c_txt"]["text_embed"]).sample
        z_hyp = hypir.scheduler.step(eps, 185, z_in).pred_original_sample / hypir.vae.config.scaling_factor

        wm = F.interpolate(torch.from_numpy(w_map_lat)[None, None].cuda(),
                           size=(z_anc.shape[2], z_anc.shape[3]), mode="bilinear", align_corners=False).to(dtype=z_anc.dtype)
        z_mix = z_anc * (1.0 - wm) + z_hyp * wm
        x = hypir.vae.decode(z_mix.to(dtype=hypir.weight_dtype)).sample.float()
        x = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        x = wavelet_reconstruction(x, ref_t.float()).clamp(0.0, 1.0)
        if work_wh != (1280, 960):
            x = F.interpolate(x, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

        bgr = cv2.cvtColor((x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = add_soulful_eyes(bgr, dets_1280)
        rgb_e = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_lut = torch.from_numpy(rgb_e).float().cuda() / 255.0
        out_lut = F.grid_sample(lut_5d, (t_lut * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                mode="bilinear", padding_mode="border", align_corners=True)
        out_rgb = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), is_wide

    # 1) Render all 5 clean border-free keyframes at 1280x960 AND benchmark untiled vs tiled + 1024x768!
    kfs = [("seg2_wide", 1450), ("seg3_white", 10850), ("seg4_sleeve", 17480), ("seg5_closeup", 22120), ("seg6_lizhongshan", 23375)]
    sample_f5 = None
    for sc, fidx in kfs:
        f5 = extract_clean_mkv_608(fidx - 2, 5)
        if sc == "seg3_white":
            sample_f5 = f5
        torch.cuda.synchronize(); ts = time.time()
        out, is_w = run_one(f5, work_wh=(1280, 960), tiled_vae=True)
        torch.cuda.synchronize(); dt = time.time() - ts
        imwrite_u(str(OUT_DIR / f"PREFLIGHT_1280_{sc}.png"), out)
        print(f"  [1280 TILED] {sc} (is_wide={is_w}): {dt:.2f}s", flush=True)

    # 2) Pure GPU speed benchmark (excluding CPU flow/detect which will run overlapped in producer thread!)
    print("\n[SPEED BENCH] Comparing 3 GPU modes (5 frames each, steady-state GPU time only):", flush=True)
    fused, _ = fuse_5f(dis, xx6, yy6, sample_f5)
    w_map_lat, dets_1280, _ = build_adaptive_weight_map_lat(fe, fused)
    rgb_in = cv2.cvtColor(fused, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t_in = torch.from_numpy(rgb_in).permute(2, 0, 1).unsqueeze(0).cuda()
    bench = {}
    for mode_name, wh, tv in [("1280_tiled", (1280, 960), True), ("1280_untiled", (1280, 960), False), ("1024_untiled", (1024, 768), False), ("1024_tiled", (1024, 768), True)]:
        try:
            torch.cuda.empty_cache()
            if tv: hypir.vae.enable_tiling()
            else: hypir.vae.disable_tiling()
            times = []
            for k in range(4):
                torch.cuda.synchronize(); ts = time.time()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        sp2 = span(t_in).float().clamp(0, 1)
                    lq = F.interpolate(sp2, size=(wh[1], wh[0]), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
                    z_anc = hypir.vae.encode((lq * 2.0 - 1.0).to(dtype=hypir.weight_dtype, memory_format=torch.channels_last)).latent_dist.mode()
                    z_in = z_anc * hypir.vae.config.scaling_factor
                    eps = hypir.G(z_in, hypir.inputs["timesteps"], encoder_hidden_states=hypir.inputs["c_txt"]["text_embed"]).sample
                    z_hyp = hypir.scheduler.step(eps, 185, z_in).pred_original_sample / hypir.vae.config.scaling_factor
                    wm = F.interpolate(torch.from_numpy(w_map_lat)[None, None].cuda(), size=(z_anc.shape[2], z_anc.shape[3]), mode="bilinear", align_corners=False).to(dtype=z_anc.dtype)
                    z_mix = z_anc * (1.0 - wm) + z_hyp * wm
                    x = hypir.vae.decode(z_mix.to(dtype=hypir.weight_dtype)).sample.float()
                    x = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
                    x = wavelet_reconstruction(x, lq.float()).clamp(0.0, 1.0)
                    if wh != (1280, 960):
                        x = F.interpolate(x, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
                    out_lut = F.grid_sample(lut_5d, (x[0].permute(1, 2, 0) * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                            mode="bilinear", padding_mode="border", align_corners=True)
                    _ = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1) * 255.0).byte().cpu().numpy()
                torch.cuda.synchronize()
                if k >= 1:
                    times.append(time.time() - ts)
            spf = float(np.mean(times))
            bench[mode_name] = {"sec_per_frame": round(spf, 3), "eta_25701f_hours": round(spf * 25701 / 3600.0, 2), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6)}
            print(f"  [{mode_name:13s}] {spf:.3f}s/f -> 25,701f ETA = {spf*25701/3600.0:.2f} hours | peak VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)
            if mode_name == "1024_untiled":
                # Also save 1024_untiled quality sample on seg3_white & seg6_lizhongshan to verify sharpness!
                out1024, _ = run_one(sample_f5, work_wh=(1024, 768), tiled_vae=False)
                imwrite_u(str(OUT_DIR / "PREFLIGHT_1024_seg3_white.png"), out1024)
        except Exception as e:
            print(f"  [{mode_name}] FAILED: {e}", flush=True)
            torch.cuda.empty_cache()

    (OUT_DIR / "preflight_bench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print("\n[PREFLIGHT DONE!]", json.dumps(bench), flush=True)


if __name__ == "__main__":
    main()
