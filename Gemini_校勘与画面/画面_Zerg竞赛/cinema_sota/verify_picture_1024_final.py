"""
FINAL 30-SECOND PRE-COOK VISUAL GATE:
Verifies our EXACT overnight production input + 1024x768 single-pass untiled HYPIR-SD2 algorithm:
  - Source: 试制一版/工程/picture.mp4 (ALL 590 magenta tape bars fixed, ZERO black sidebars, ZERO hqdn3d smoothing!)
  - Native raw YUV420p patch injection for all 36 snow-dropout frames (齐唱精修/工程/补帧/manifest.json)
  - Exact grade.py chromashift (dx=1, dy=-4) + crop=608:456:16:14 (100% pixel-aligned with 双字幕无损音轨.mkv!)
  - 5-frame occlusion-gated DIS optical flow + 2xLiveActionV1_SPAN + 1024x768 single-pass untiled HYPIR-SD2
  - Face-size-adaptive spatial latent anchor:
      * Wide shots (>=5 faces, med_w < 32px at 608): w_body=0.45 (ZERO drum-face!), w_face=0.36 + soft glare roll-off
      * Medium/Close-up: w_body=0.84, w_face smoothly ramps 0.40 (fw<=70px) -> 0.60 (fw>=105px) (zero face mutation + natural 35mm close-up!)
  - Delicate soulful eyes + PURE 65^3 baxian_T4_bright_faithful.cube LUT
Renders all 5 keyframes (seg2_wide, seg3_white, seg4_sleeve, seg5_closeup, seg6_lizhongshan) + dropout d1_f00341 & d5_f23275!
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
PIC_SRC = r"E:\~Video\八仙庆寿\试制一版\工程\picture.mp4"
PATCH_DIR = Path(r"E:\~Video\八仙庆寿\齐唱精修\工程\补帧")
OUT_DIR = SOTA_DIR / "out_final_gate_1024"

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


def load_yuv_patches() -> dict[int, bytes]:
    manifest = json.loads((PATCH_DIR / "manifest.json").read_text(encoding="utf-8"))
    patches: dict[int, bytes] = {}
    frame_bytes = 640 * 480 * 3 // 2  # 460800
    for item in manifest:
        data = (PATCH_DIR / item["file"]).read_bytes()
        s, e = int(item["start"]), int(item["end"])
        assert len(data) == (e - s + 1) * frame_bytes
        for idx, fn in enumerate(range(s, e + 1)):
            patches[fn] = data[idx * frame_bytes:(idx + 1) * frame_bytes]
    return patches


def extract_patched_picture_608(start_f: int, count: int, patches: dict[int, bytes]) -> list[np.ndarray]:
    """Decode raw 640x480 yuv420p from picture.mp4, inject any raw snow-free .yuv patches, apply exact grade.py chromashift+crop -> 608x456 BGR."""
    t_seek = max(0.0, (start_f - 50) / 25.0)
    end_f = start_f + count - 1
    raw_yuv = sp.check_output([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t_seek:.6f}", "-copyts", "-i", PIC_SRC,
        "-vf", f"select='between(round(t*25),{start_f},{end_f})',format=yuv420p",
        "-vsync", "0", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ])
    fb = 460800
    assert len(raw_yuv) == count * fb, f"Expected {count*fb}, got {len(raw_yuv)}"
    patched_chunks = []
    for i in range(count):
        fn = start_f + i
        if fn in patches:
            patched_chunks.append(patches[fn])
        else:
            patched_chunks.append(raw_yuv[i * fb:(i + 1) * fb])
    yuv_in = b"".join(patched_chunks)
    # Apply exact grade.py chromashift + crop + clean bt470bg->bgr24 (zero hqdn3d, zero unsharp!)
    bgr_raw = sp.check_output([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "640x480", "-r", "25", "-i", "-",
        "-vf", "crop=640:470:0:0,chromashift=cbh=1:crh=1:cbv=-4:crv=-4:edge=smear,crop=608:456:16:14,format=bgr24",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ], input=yuv_in)
    arr = np.frombuffer(bgr_raw, dtype=np.uint8).reshape((count, 456, 608, 3))
    return [arr[i].copy() for i in range(count)]


def fuse_5f(dis, xx, yy, f5: list[np.ndarray]) -> np.ndarray:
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
    return np.clip(acc / np.maximum(wsum, 1e-5), 0, 255).round().astype(np.uint8)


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
    dets = fe.detect(bgr_608, score_thresh=0.28, multiscale=False)
    widths = [float(d["bbox"][2] - d["bbox"][0]) for d in dets]
    is_wide = (len(dets) >= 5 and float(np.median(widths)) < 32.0)
    w_body = 0.45 if is_wide else 0.84

    # 96x128 latent grid matches 1024x768 VAE exactly (768/8=96, 1024/8=128)
    w_map = np.full((96, 128), w_body, dtype=np.float32)
    yy, xx = np.mgrid[:96, :128].astype(np.float32)
    sx, sy = 128.0 / 608.0, 96.0 / 456.0
    max_w = max(widths) if widths else 0.0
    dets_1280 = []
    for d in dets:
        x1, y1, x2, y2 = [float(v) for v in d["bbox"]]
        fw, fh = x2 - x1, y2 - y1
        dets_1280.append({
            "bbox": [x1 * (1280.0 / 608.0), y1 * (960.0 / 456.0), x2 * (1280.0 / 608.0), y2 * (960.0 / 456.0)],
            "kps": [[float(kx) * (1280.0 / 608.0), float(ky) * (960.0 / 456.0)] for kx, ky in d["kps"]],
        })
        if max_w > 105.0 and fw < 65.0:
            continue
        t_ramp = float(np.clip((fw - 70.0) / 35.0, 0.0, 1.0))
        wf = 0.36 if is_wide else (0.40 + 0.20 * t_ramp)  # 0.40 medium -> 0.60 close-up (zero glassy sheen!)
        cx, cy = 0.5 * (x1 + x2) * sx, (0.5 * (y1 + y2) + 0.04 * fh) * sy
        rx, ry = max(fw * sx * 0.44, 2.0), max(fh * sy * 0.50, 2.2)
        dist = ((np.abs(xx - cx) / rx) ** 2.4 + (np.abs(yy - cy) / ry) ** 2.4) ** (1.0 / 2.4)
        m = cv2.GaussianBlur(np.clip(1.35 - dist, 0.0, 1.0), (0, 0), max(0.9, rx * 0.28))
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
    patches = load_yuv_patches()
    print(f"[GATE] Loaded {len(patches)} raw snow-dropout YUV patches.", flush=True)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xx6, yy6 = np.meshgrid(np.arange(608, dtype=np.float32), np.arange(456, dtype=np.float32))
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()
    span = spandrel.ModelLoader().load_from_file(str(SPAN_WEIGHT)).cuda().eval()

    hypir = SD2Enhancer(
        base_model_path=BASE_SD2, weight_path=HYPIR_WEIGHT,
        lora_modules=LORA_MODS, lora_rank=256, model_t=200, coeff_t=185, device="cuda",
    )
    hypir.init_models()
    hypir.G = hypir.G.to(memory_format=torch.channels_last)
    hypir.vae = hypir.vae.to(memory_format=torch.channels_last)
    hypir.vae.disable_tiling()
    hypir.prepare_inputs(batch_size=1, prompt=UNIVERSAL_PROMPT)
    hypir.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    kfs = [
        ("seg2_wide", 1450),
        ("seg3_white", 10850),
        ("seg4_sleeve", 17480),
        ("seg5_closeup", 22120),
        ("seg6_lizhongshan", 23375),
        ("dropout_d1_f00341", 341),
        ("dropout_d5_f23275", 23275),
    ]
    for sc, fidx in kfs:
        f5 = extract_patched_picture_608(fidx - 2, 5, patches)
        torch.cuda.synchronize(); ts = time.time()
        fused = fuse_5f(dis, xx6, yy6, f5)
        w_map_lat, dets_1280, is_wide = build_adaptive_weight_map_lat(fe, fused)
        nat_in = soft_glare_recovery(fused) if is_wide else fused
        ref_in = soft_glare_recovery(f5[2]) if is_wide else f5[2]

        with torch.no_grad():
            rgb_in = cv2.cvtColor(nat_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t_in = torch.from_numpy(rgb_in).permute(2, 0, 1).unsqueeze(0).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sp2 = span(t_in).float().clamp(0, 1)
            lq = F.interpolate(sp2, size=(768, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            rgb_ref = cv2.cvtColor(ref_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ref_t = F.interpolate(torch.from_numpy(rgb_ref).permute(2, 0, 1).unsqueeze(0).cuda(),
                                  size=(768, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

            lq_cl = (lq * 2.0 - 1.0).to(dtype=hypir.weight_dtype, memory_format=torch.channels_last)
            z_anc = hypir.vae.encode(lq_cl).latent_dist.mode()
            z_in = z_anc * hypir.vae.config.scaling_factor
            eps = hypir.G(z_in, hypir.inputs["timesteps"], encoder_hidden_states=hypir.inputs["c_txt"]["text_embed"]).sample
            z_hyp = hypir.scheduler.step(eps, 185, z_in).pred_original_sample / hypir.vae.config.scaling_factor
            wm = torch.from_numpy(w_map_lat)[None, None].cuda().to(dtype=z_anc.dtype)
            z_mix = z_anc * (1.0 - wm) + z_hyp * wm
            x = hypir.vae.decode(z_mix.to(dtype=hypir.weight_dtype)).sample.float()
            x = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
            x = wavelet_reconstruction(x, ref_t.float()).clamp(0.0, 1.0)
            x = F.interpolate(x, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            bgr = cv2.cvtColor((x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            bgr = add_soulful_eyes(bgr, dets_1280)
            rgb_e = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_lut = torch.from_numpy(rgb_e).float().cuda() / 255.0
            out_lut = F.grid_sample(lut_5d, (t_lut * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                    mode="bilinear", padding_mode="border", align_corners=True)
            out_rgb = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        torch.cuda.synchronize(); dt = time.time() - ts
        imwrite_u(str(OUT_DIR / f"GATE_1024_{sc}.png"), out_bgr)
        # Check border luminance (ensure zero black sidebars!)
        l_edge = float(out_bgr[:, :8].mean())
        r_edge = float(out_bgr[:, -8:].mean())
        print(f"  [GATE] {sc:20s} | is_wide={str(is_wide):5s} | L/R={l_edge:5.1f}/{r_edge:5.1f} | dt={dt:.2f}s", flush=True)

    print("[GATE COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
