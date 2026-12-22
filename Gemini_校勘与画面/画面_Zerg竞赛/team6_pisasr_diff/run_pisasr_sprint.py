"""
Team 6 (zerg-pisasr-diff): Ultra-Lean Single-Pass PiSA-SR (CVPR 2025) Sprint Runner.
Low RAM/pagefile footprint (loads ONLY unet_full fp16 + SD2.1 VAE fp16, frees CLIP immediately).
Runs:
  1) All 4 torture keyframes at 4.0x native PiSA-SR (2432x1824 -> 1280x960 & 1440x1080) AND 2.1x fast (1280x960)
  2) Side-by-side & 1:1 zoomed face/fold/edge inspection grids
  3) 25-frame optical-flow stabilized 25fps motion clip on seg4_sleeve + real RTX 4060 FPS & ETA telemetry
"""
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
os.environ["PIP_CACHE_DIR"] = r"E:\~Video\八仙庆寿\_uv_tmp\pip_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel

BASE_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
PISA_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--ndtran0101--pisa-sr-diffusers\snapshots\57619778f31b03b8e59a89fe1fa446ab2919b23d"

SHARED_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team6_pisasr_diff")
BRAIN_DIR = Path(r"C:\Users\Lenovo\.gemini\antigravity\brain\bc05c136-977e-42b7-8878-7d3eb4746382")

SCENES = {
    "seg2_wide": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg2_wide_f1450.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg2_wide_f1450.png",
        "zoom": (420, 320, 820, 720),
        "faces_strip": (80, 355, 1240, 545),
    },
    "seg3_white": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg3_white_f10850.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg3_white_f10850.png",
        "zoom": (460, 180, 860, 580),
        "faces_strip": (160, 165, 1020, 485),
    },
    "seg4_sleeve": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg4_sleeve_f17480.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg4_sleeve_f17480.png",
        "zoom": (480, 220, 880, 620),
        "faces_strip": (180, 180, 1240, 640),
    },
    "seg5_closeup": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg5_closeup_f22120.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg5_closeup_f22120.png",
        "zoom": (540, 100, 940, 500),
        "faces_strip": (10, 100, 1020, 820),
    },
}


def wait_for_vram(min_free_mib: int = 3400, poll_s: float = 5.0, max_wait_s: float = 240.0):
    t0 = time.time()
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        free_mib, used_mib, util = [int(x.strip()) for x in out.split(",")]
        if free_mib >= min_free_mib:
            print(f"[VRAM] OK: free={free_mib} MiB (used={used_mib} MiB, util={util}%)", flush=True)
            return free_mib
        if time.time() - t0 > max_wait_s:
            print(f"[VRAM] Timeout (free={free_mib} MiB), proceeding.", flush=True)
            return free_mib
        print(f"[VRAM] Waiting: free={free_mib} MiB < {min_free_mib} MiB...", flush=True)
        time.sleep(poll_s)


def wavelet_blur(image: torch.Tensor, radius: int) -> torch.Tensor:
    k = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        dtype=image.dtype, device=image.device,
    )[None, None].repeat(3, 1, 1, 1)
    image = F.pad(image, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(image, k, groups=3, dilation=radius)


def wavelet_color_fix(content: torch.Tensor, style: torch.Tensor, levels: int = 5) -> torch.Tensor:
    c, s = content.float(), style.float()
    c_high = torch.zeros_like(c)
    for i in range(levels):
        r = 2 ** i
        c_low = wavelet_blur(c, r)
        c_high = c_high + (c - c_low)
        c = c_low
    s_cur = s
    for i in range(levels):
        s_cur = wavelet_blur(s_cur, 2 ** i)
    return (c_high + s_cur).clamp(0.0, 1.0)


def gaussian_weights(th: int, tw: int, ch: int, device, dtype):
    my, mx = (th - 1) / 2.0, (tw - 1) / 2.0
    wy = torch.exp(-((torch.arange(th, device=device, dtype=torch.float32) - my) ** 2) / (2.0 * th * th * 0.01))
    wx = torch.exp(-((torch.arange(tw, device=device, dtype=torch.float32) - mx) ** 2) / (2.0 * tw * tw * 0.01))
    return torch.outer(wy, wx).to(dtype=dtype)[None, None].expand(1, ch, th, tw)


def tile_coords(length: int, tile_size: int, overlap: int):
    if length <= tile_size:
        return [(0, length)]
    stride = tile_size - overlap
    coords, pos = [], 0
    while pos + tile_size < length:
        coords.append((pos, pos + tile_size))
        pos += stride
    coords.append((length - tile_size, length))
    return coords


def calc_curtain_dy(src_pil: Image.Image, out_pil: Image.Image) -> float:
    s = np.asarray(src_pil.resize(out_pil.size, Image.LANCZOS), dtype=np.float32)[: int(out_pil.height * 0.22)]
    o = np.asarray(out_pil, dtype=np.float32)[: int(out_pil.height * 0.22)]
    sy = (0.2126 * s[..., 0] + 0.7152 * s[..., 1] + 0.0722 * s[..., 2]) / 255.0
    oy = (0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2]) / 255.0
    return float((oy - sy).mean())


def make_strip(labeled_imgs, crop_box=None, bar_h=34):
    panels = []
    for label, im in labeled_imgs:
        p = im.crop(crop_box) if crop_box else im.copy()
        c = Image.new("RGB", (p.width, p.height + bar_h), (18, 20, 24))
        c.paste(p, (0, bar_h))
        ImageDraw.Draw(c).text((10, 8), label, fill=(255, 240, 170))
        panels.append(c)
    w = sum(p.width for p in panels) + 6 * (len(panels) - 1)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (w, h), (8, 8, 10))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 6
    return out


def warp_frame(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def temporal_stabilize(frames_rgb, src_frames_rgb, strength=0.32):
    n = len(frames_rgb)
    h, w = frames_rgb[0].shape[:2]
    fw, fh = w // 2, h // 2
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in src_frames_rgb]

    def flow_fn(ga, gb):
        fl = cv2.resize(dis.calc(ga, gb, None), (w, h), interpolation=cv2.INTER_LINEAR)
        fl[..., 0] *= 2.0
        fl[..., 1] *= 2.0
        return fl

    out = []
    for i in range(n):
        cur = frames_rgb[i].astype(np.float32)
        acc = cur.copy()
        wsum = np.ones((h, w, 1), dtype=np.float32)
        for nb in (i - 1, i + 1):
            if 0 <= nb < n:
                f12 = flow_fn(grays[i], grays[nb])
                f21 = flow_fn(grays[nb], grays[i])
                fb_err = np.linalg.norm(f12 + warp_frame(f21, f12), axis=2)
                occ = np.exp(-(fb_err ** 2) / (2.0 * 1.8 * 1.8))
                wnb_img = warp_frame(frames_rgb[nb].astype(np.float32), f12)
                diff = np.mean(np.abs(wnb_img - cur), axis=2)
                photo = np.exp(-(diff ** 2) / (2.0 * 14.0 * 14.0))
                w_nb = (strength * 0.5 * occ * photo)[..., None]
                acc += wnb_img * w_nb
                wsum += w_nb
        out.append(np.clip(acc / wsum, 0, 255).astype(np.uint8))
    return out


def encode_mp4(frames_dir: Path, out_mp4: Path, fps=25):
    subprocess.check_call([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(frames_dir / "%05d.png"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", str(out_mp4),
    ])


@torch.no_grad()
def run_pisasr_single(vae, unet, emb, t1, pil_img: Image.Image, tw: int, th: int, out_size=(1280, 960), tile_size=96, overlap=32, scale_sem=1.0):
    tw -= tw % 8
    th -= th % 8
    up = pil_img.resize((tw, th), Image.LANCZOS)
    x01 = TF.to_tensor(up).unsqueeze(0).to("cuda", dtype=torch.float16)
    z = vae.encode(x01 * 2.0 - 1.0).latent_dist.mean * vae.config.scaling_factor

    _, c, h, w = z.shape
    if h <= tile_size and w <= tile_size:
        pred = unet(z, t1, encoder_hidden_states=emb).sample
    else:
        ys = tile_coords(h, min(tile_size, h), overlap)
        xs = tile_coords(w, min(tile_size, w), overlap)
        acc = torch.zeros((1, c, h, w), device="cuda", dtype=torch.float32)
        wsum = torch.zeros((1, c, h, w), device="cuda", dtype=torch.float32)
        for y0, y1 in ys:
            for x0, x1 in xs:
                p = unet(z[:, :, y0:y1, x0:x1], t1, encoder_hidden_states=emb).sample.float()
                gw = gaussian_weights(y1 - y0, x1 - x0, c, "cuda", torch.float32)
                acc[:, :, y0:y1, x0:x1] += p * gw
                wsum[:, :, y0:y1, x0:x1] += gw
        pred = (acc / wsum.clamp_min(1e-6)).to(dtype=z.dtype)

    dec = vae.decode((z - pred * scale_sem) / vae.config.scaling_factor).sample.clamp(-1.0, 1.0)
    dec01 = wavelet_color_fix((dec * 0.5 + 0.5).clamp(0.0, 1.0), x01, levels=5)
    out = TF.to_pil_image(dec01[0].float().cpu())
    if out.size != out_size:
        out = out.resize(out_size, Image.LANCZOS)
    del x01, z, pred, dec, dec01
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("keyframes", "comparisons", "clips"):
        (OUT_DIR / sub).mkdir(exist_ok=True)

    wait_for_vram(3200)
    t0 = time.time()

    # 1) Encode empty prompt on CPU/GPU and immediately destroy CLIP to save RAM+VRAM
    print("[1/3] Encoding prompt & freeing CLIP...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_SNAP, subfolder="tokenizer", local_files_only=True)
    te = CLIPTextModel.from_pretrained(
        BASE_SNAP, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16,
        local_files_only=True, low_cpu_mem_usage=True,
    ).to("cuda").eval()
    ids = tok("", max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        emb = te(ids)[0].to(dtype=torch.float16).detach()
    del te, tok, ids
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load VAE fp16 (167 MB)
    print("[2/3] Loading SD2.1 VAE fp16 (tiled+sliced)...", flush=True)
    vae = AutoencoderKL.from_pretrained(
        BASE_SNAP, subfolder="vae", variant="fp16", torch_dtype=torch.float16,
        local_files_only=True, low_cpu_mem_usage=True,
    ).to("cuda").eval()
    vae.enable_slicing()
    vae.enable_tiling()
    vae.tile_sample_min_size = 512
    vae.tile_latent_min_size = 64

    # 3) Load PiSA-SR unet_full fp16 (1.7 GB)
    print("[3/3] Loading PiSA-SR unet_full fp16...", flush=True)
    unet = UNet2DConditionModel.from_pretrained(
        PISA_SNAP, subfolder="unet_full", torch_dtype=torch.float16,
        local_files_only=True, low_cpu_mem_usage=True,
    ).to("cuda").eval()
    t1 = torch.tensor([1], device="cuda", dtype=torch.long)

    torch.cuda.synchronize()
    peak_init = torch.cuda.max_memory_allocated() / 1e6
    print(f"[READY] Models loaded in {time.time() - t0:.1f}s | VRAM alloc={peak_init:.0f} MB", flush=True)

    metrics = {"init_vram_mb": round(peak_init, 1), "keyframes": {}, "clip": {}}

    # Run all 4 torture keyframes at:
    # - 2.1x direct (1280x960) [fast]
    # - 3.0x supersampled (1824x1368 -> 1280x960) [balanced]
    # - 4.0x native PiSA-SR (2432x1824 -> 1280x960 & 1440x1080) [max detail]
    # Also test residual strength 0.85 at 4.0x (preserves subtle features & Chinese text!)
    for scene, info in SCENES.items():
        print(f"\n=== KEYFRAME: {scene} ===", flush=True)
        src_nat = Image.open(info["native"]).convert("RGB")
        src_mkv = Image.open(info["mkv"]).convert("RGB")
        metrics["keyframes"][scene] = {}
        res = {}

        configs = [
            ("2x_1280_s10", 1280, 960, 1.0),
            ("3x_1824_s10", 1824, 1368, 1.0),
            ("4x_2432_s10", 2432, 1824, 1.0),
            ("4x_2432_s085", 2432, 1824, 0.85),
        ]
        for tag, tw, th, sc in configs:
            torch.cuda.synchronize()
            ts = time.time()
            out = run_pisasr_single(vae, unet, emb, t1, src_nat, tw, th, out_size=(1280, 960), tile_size=96, overlap=32, scale_sem=sc)
            torch.cuda.synchronize()
            dt = time.time() - ts
            dy = calc_curtain_dy(src_mkv, out)
            p_out = OUT_DIR / "keyframes" / f"{scene}_pisasr_{tag}_1280x960.png"
            out.save(p_out)
            res[tag] = out
            metrics["keyframes"][scene][tag] = {
                "time_s": round(dt, 3),
                "fps": round(1.0 / dt, 3),
                "curtain_dY": round(dy, 4),
            }
            print(f"  {tag:14s} | {dt:.2f}s ({1.0/dt:.2f} fps) | curtain_dY={dy:+.4f}", flush=True)
            torch.cuda.empty_cache()

        # Save 1440x1080 supersampled at 4x
        out_1440 = run_pisasr_single(vae, unet, emb, t1, src_nat, 2432, 1824, out_size=(1440, 1080), tile_size=96, overlap=32, scale_sem=1.0)
        out_1440.save(OUT_DIR / "keyframes" / f"{scene}_pisasr_4x_1440x1080.png")

        # Build comparison strips & copy key visuals to BRAIN_DIR
        g_zoom = make_strip(
            [
                ("Source MKV 1280x960", src_mkv),
                ("PiSA-SR 2.1x (1280)", res["2x_1280_s10"]),
                ("PiSA-SR 3.0x->1280", res["3x_1824_s10"]),
                ("PiSA-SR 4.0x->1280", res["4x_2432_s10"]),
                ("PiSA-SR 4.0x s0.85", res["4x_2432_s085"]),
            ],
            crop_box=info["zoom"],
        )
        p_zoom = OUT_DIR / "comparisons" / f"PISASR_{scene}_zoom_compare.png"
        g_zoom.save(p_zoom)
        g_zoom.save(BRAIN_DIR / f"PISASR_{scene}_zoom_compare.png")

        # Full faces/edges strip (2-row: Source MKV top, PiSA-SR 4x bottom)
        fc_src = src_mkv.crop(info["faces_strip"])
        fc_p4 = res["4x_2432_s10"].crop(info["faces_strip"])
        fc_p3 = res["3x_1824_s10"].crop(info["faces_strip"])
        bh = 28
        w_f, h_f = fc_src.size
        stack = Image.new("RGB", (w_f, (h_f + bh) * 3 + 8), (10, 10, 12))
        for idx_r, (lbl, im_r) in enumerate([
            (f"{scene} | Source MKV 1280x960", fc_src),
            (f"{scene} | PiSA-SR 3.0x->1280 (Wavelet5)", fc_p3),
            (f"{scene} | PiSA-SR 4.0x->1280 (Wavelet5)", fc_p4),
        ]):
            y0 = idx_r * (h_f + bh + 4)
            ImageDraw.Draw(stack).text((10, y0 + 6), lbl, fill=(255, 240, 170))
            stack.paste(im_r, (0, y0 + bh))
        p_stack = OUT_DIR / "comparisons" / f"PISASR_{scene}_wide_strip.png"
        stack.save(p_stack)
        stack.save(BRAIN_DIR / f"PISASR_{scene}_wide_strip.png")

    # 4) Run 25-frame motion clip on seg4_sleeve at 3.0x (1824x1368 -> 1280x960) with DIS optical-flow stabilization!
    print("\n=== 25-FRAME 25FPS MOTION CLIP: seg4_sleeve (3.0x->1280 + DIS Optical Flow) ===", flush=True)
    seg = "seg4_sleeve"
    start_idx, n_frames = 43, 25
    src_dir = SHARED_DIR / "native_608x456" / "frames" / seg
    mkv_dir = SHARED_DIR / "mkv_1280x960" / "frames" / seg
    raw_dir = OUT_DIR / "clips" / f"{seg}_pisasr3x_raw_frames"
    stab_dir = OUT_DIR / "clips" / f"{seg}_pisasr3x_stab_frames"
    sbs_dir = OUT_DIR / "clips" / f"{seg}_pisasr3x_sbs_frames"
    for d in (raw_dir, stab_dir, sbs_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_frames, src_frames, ftimes = [], [], []
    for k in range(n_frames):
        idx = start_idx + k
        im_n = Image.open(src_dir / f"{idx:05d}.png").convert("RGB")
        im_m = Image.open(mkv_dir / f"{idx:05d}.png").convert("RGB")
        src_frames.append(np.asarray(im_m))
        torch.cuda.synchronize()
        tf = time.time()
        out = run_pisasr_single(vae, unet, emb, t1, im_n, 1824, 1368, out_size=(1280, 960), tile_size=96, overlap=32, scale_sem=1.0)
        torch.cuda.synchronize()
        dt = time.time() - tf
        ftimes.append(dt)
        arr = np.asarray(out)
        raw_frames.append(arr)
        out.save(raw_dir / f"{k:05d}.png")
        if (k + 1) % 5 == 0 or k == 0:
            print(f"  clip {k+1:2d}/{n_frames} | {dt:.2f}s ({1.0/dt:.2f} fps)", flush=True)

    t_s0 = time.time()
    stab_frames = temporal_stabilize(raw_frames, src_frames, strength=0.32)
    t_stab = time.time() - t_s0
    for k in range(n_frames):
        Image.fromarray(stab_frames[k]).save(stab_dir / f"{k:05d}.png")
        sbs = np.concatenate([src_frames[k], stab_frames[k]], axis=1)
        Image.fromarray(sbs).save(sbs_dir / f"{k:05d}.png")

    raw_mp4 = OUT_DIR / "clips" / f"{seg}_pisasr3x_25f_raw.mp4"
    stab_mp4 = OUT_DIR / "clips" / f"{seg}_pisasr3x_25f_stab.mp4"
    sbs_mp4 = OUT_DIR / "clips" / f"{seg}_pisasr3x_25f_sbs.mp4"
    encode_mp4(raw_dir, raw_mp4, 25)
    encode_mp4(stab_dir, stab_mp4, 25)
    encode_mp4(sbs_dir, sbs_mp4, 25)

    mad = lambda fs: float(np.mean([np.mean(np.abs(fs[i].astype(np.float32) - fs[i - 1].astype(np.float32))) for i in range(1, len(fs))]))
    steady_s = float(np.mean(ftimes[1:]))
    peak_vram = torch.cuda.max_memory_allocated() / 1e6
    metrics["clip"] = {
        "segment": seg,
        "num_frames": n_frames,
        "scale_in": [1824, 1368],
        "out_size": [1280, 960],
        "steady_s_per_frame": round(steady_s, 3),
        "steady_fps": round(1.0 / steady_s, 3),
        "stab_s_per_frame": round(t_stab / n_frames, 3),
        "peak_vram_mb": round(peak_vram, 1),
        "full_film_25701f_eta_hours_3x": round(25701 * steady_s / 3600.0, 2),
        "full_film_25701f_eta_hours_2x": round(25701 * metrics["keyframes"]["seg4_sleeve"]["2x_1280_s10"]["time_s"] / 3600.0, 2),
        "temporal_mad_src": round(mad(src_frames), 3),
        "temporal_mad_raw": round(mad(raw_frames), 3),
        "temporal_mad_stab": round(mad(stab_frames), 3),
        "stab_mp4": str(stab_mp4),
        "sbs_mp4": str(sbs_mp4),
    }
    with open(OUT_DIR / "pisasr_sprint_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\n=== ALL DONE ===", flush=True)
    print(json.dumps(metrics["clip"], indent=2), flush=True)


if __name__ == "__main__":
    main()
