"""
Team 6 (zerg-pisasr-diff): PiSA-SR (CVPR 2025) One-Step Dual-LoRA Latent Diffusion SR
Optimized for RTX 4060 8 GB VRAM (shared GPU etiquette) on 《八仙庆寿》 (1987 VHS).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\~Video\八仙庆寿\_hf_cache")
os.environ.setdefault("TEMP", r"E:\~Video\八仙庆寿\_uv_tmp")
os.environ.setdefault("PIP_CACHE_DIR", r"E:\~Video\八仙庆寿\_uv_tmp\pip_cache")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel

BASE_MODEL = "sd2-community/stable-diffusion-2-1-base"
PISA_REPO = "ndtran0101/pisa-sr-diffusers"

SHARED_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team6_pisasr_diff")

SCENES = {
    "seg2_wide": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg2_wide_f1450.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg2_wide_f1450.png",
        "zoom": (420, 320, 820, 720),
        "extra_crops": [
            ("faces_left", (80, 360, 560, 540)),
            ("faces_mid", (420, 350, 900, 530)),
            ("faces_right", (780, 370, 1260, 550)),
        ],
    },
    "seg3_white": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg3_white_f10850.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg3_white_f10850.png",
        "zoom": (460, 180, 860, 580),
        "extra_crops": [
            ("faces_all", (160, 160, 1020, 480)),
            ("white_robe", (520, 360, 960, 860)),
        ],
    },
    "seg4_sleeve": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg4_sleeve_f17480.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg4_sleeve_f17480.png",
        "zoom": (480, 220, 880, 620),
        "extra_crops": [
            ("head_edge", (200, 180, 680, 560)),
            ("gold_text", (480, 780, 960, 950)),
            ("sanxian_player", (860, 380, 1260, 780)),
        ],
    },
    "seg5_closeup": {
        "native": SHARED_DIR / r"native_608x456\keyframes\seg5_closeup_f22120.png",
        "mkv": SHARED_DIR / r"mkv_1280x960\keyframes\seg5_closeup_f22120.png",
        "zoom": (540, 100, 940, 500),
        "extra_crops": [
            ("sanxian_left", (10, 460, 420, 880)),
            ("blue_robe", (400, 520, 1240, 950)),
        ],
    },
}


def wait_for_vram(min_free_mib: int = 3800, poll_s: float = 5.0, max_wait_s: float = 600.0):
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
        waited = time.time() - t0
        if waited > max_wait_s:
            print(f"[VRAM] Timeout after {waited:.0f}s (free={free_mib} MiB). Proceeding cautiously.", flush=True)
            return free_mib
        print(f"[VRAM] Waiting ({waited:.0f}s): free={free_mib} MiB < {min_free_mib} MiB...", flush=True)
        time.sleep(poll_s)


def wavelet_blur(image: torch.Tensor, radius: int) -> torch.Tensor:
    kernel_vals = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ]
    kernel = torch.tensor(kernel_vals, dtype=image.dtype, device=image.device)[None, None].repeat(3, 1, 1, 1)
    image = F.pad(image, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(image, kernel, groups=3, dilation=radius)


def wavelet_color_fix_tensor(content: torch.Tensor, style: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """Preserve exact local luminance & stage color from `style`, inject high-freq detail from `content`."""
    c = content.float()
    s = style.float()
    c_high = torch.zeros_like(c)
    for i in range(levels):
        r = 2 ** i
        c_low = wavelet_blur(c, r)
        c_high = c_high + (c - c_low)
        c = c_low
    s_cur = s
    for i in range(levels):
        r = 2 ** i
        s_cur = wavelet_blur(s_cur, r)
    return (c_high + s_cur).clamp(0.0, 1.0)


def adain_color_fix_tensor(content: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
    c = content.float()
    s = style.float()
    c_mean = c.mean(dim=[2, 3], keepdim=True)
    c_std = c.std(dim=[2, 3], keepdim=True) + 1e-5
    s_mean = s.mean(dim=[2, 3], keepdim=True)
    s_std = s.std(dim=[2, 3], keepdim=True) + 1e-5
    return (((c - c_mean) / c_std) * s_std + s_mean).clamp(0.0, 1.0)


def gaussian_weights(tile_h: int, tile_w: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    my = (tile_h - 1) / 2.0
    mx = (tile_w - 1) / 2.0
    y = torch.arange(tile_h, device=device, dtype=torch.float32)
    x = torch.arange(tile_w, device=device, dtype=torch.float32)
    wy = torch.exp(-((y - my) ** 2) / (2.0 * (tile_h ** 2) * 0.01))
    wx = torch.exp(-((x - mx) ** 2) / (2.0 * (tile_w ** 2) * 0.01))
    w = torch.outer(wy, wx).to(dtype=dtype)
    return w[None, None, :, :].expand(1, channels, tile_h, tile_w)


def build_tile_coords(length: int, tile_size: int, overlap: int):
    if length <= tile_size:
        return [(0, length)]
    stride = tile_size - overlap
    coords = []
    pos = 0
    while pos + tile_size < length:
        coords.append((pos, pos + tile_size))
        pos += stride
    coords.append((length - tile_size, length))
    return coords


class PiSASREngine:
    def __init__(self, device="cuda", dtype=torch.float16, load_pix=True):
        self.device = torch.device(device)
        self.dtype = dtype
        self.load_pix = load_pix

        print("[PiSA-SR] Loading tokenizer & CLIP text encoder...", flush=True)
        tok = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder", torch_dtype=dtype).to(self.device).eval()
        self._tok = tok
        self._te = te
        self._prompt_cache = {}
        # Pre-encode common prompts then free CLIP from VRAM!
        self.precompute_prompts([
            "",
            "1987 Chinese traditional stage performance, clear elder faces, silk robes with crisp folds, emerald green stage curtain",
        ])
        del self._te, self._tok
        torch.cuda.empty_cache()
        print("[PiSA-SR] Prompt embeddings cached & CLIP freed from VRAM.", flush=True)

        print("[PiSA-SR] Loading SD 2.1 VAE (tiled + sliced)...", flush=True)
        self.vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", torch_dtype=dtype).to(self.device).eval()
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        # Keep VAE tile sizes friendly for 8 GB VRAM
        self.vae.tile_sample_min_size = 512
        self.vae.tile_latent_min_size = 64

        print("[PiSA-SR] Loading unet_full (pix+sem fused)...", flush=True)
        self.unet_full = UNet2DConditionModel.from_pretrained(
            PISA_REPO, subfolder="unet_full", torch_dtype=dtype
        ).to(self.device).eval()

        self.unet_pix = None
        if load_pix:
            print("[PiSA-SR] Loading unet_pix (CPU offload until needed)...", flush=True)
            self.unet_pix = UNet2DConditionModel.from_pretrained(
                PISA_REPO, subfolder="unet_pix", torch_dtype=dtype
            ).to("cpu", dtype=dtype).eval()

        self.t1 = torch.tensor([1], device=self.device, dtype=torch.long)

    @torch.no_grad()
    def precompute_prompts(self, prompts):
        for p in prompts:
            ids = self._tok(
                p,
                max_length=self._tok.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(self.device)
            self._prompt_cache[p] = self._te(ids)[0].to(dtype=self.dtype).detach()

    @torch.no_grad()
    def _run_unet_tiled(self, unet, z: torch.Tensor, emb: torch.Tensor, tile_size: int = 96, overlap: int = 32) -> torch.Tensor:
        _, c, h, w = z.shape
        if h <= tile_size and w <= tile_size:
            return unet(z, self.t1, encoder_hidden_states=emb).sample

        ys = build_tile_coords(h, min(tile_size, h), overlap)
        xs = build_tile_coords(w, min(tile_size, w), overlap)
        acc = torch.zeros((1, c, h, w), device=z.device, dtype=torch.float32)
        wsum = torch.zeros((1, c, h, w), device=z.device, dtype=torch.float32)

        for y0, y1 in ys:
            for x0, x1 in xs:
                tile = z[:, :, y0:y1, x0:x1]
                pred = unet(tile, self.t1, encoder_hidden_states=emb).sample.float()
                gw = gaussian_weights(y1 - y0, x1 - x0, c, z.device, torch.float32)
                acc[:, :, y0:y1, x0:x1] += pred * gw
                wsum[:, :, y0:y1, x0:x1] += gw
        return (acc / wsum.clamp_min(1e-6)).to(dtype=z.dtype)

    @torch.no_grad()
    def encode_image(self, pil_img: Image.Image, target_w: int, target_h: int, deterministic: bool = True):
        tw = target_w - (target_w % 8)
        th = target_h - (target_h % 8)
        up = pil_img.resize((tw, th), Image.LANCZOS)
        x01 = TF.to_tensor(up).unsqueeze(0).to(self.device, dtype=self.dtype)
        x = x01 * 2.0 - 1.0
        dist = self.vae.encode(x).latent_dist
        z = (dist.mean if deterministic else dist.sample()) * self.vae.config.scaling_factor
        return z, x01, up

    @torch.no_grad()
    def predict_branches(self, z: torch.Tensor, prompt: str = "", tile_size: int = 96, overlap: int = 32, need_pix: bool = True):
        emb = self._prompt_cache[prompt]
        pred_sem = self._run_unet_tiled(self.unet_full, z, emb, tile_size=tile_size, overlap=overlap)
        if not need_pix or self.unet_pix is None:
            return pred_sem, None
        # Swap safely to keep peak VRAM < 3.6 GB!
        self.unet_full.to("cpu")
        torch.cuda.empty_cache()
        self.unet_pix.to(self.device)
        pred_pix = self._run_unet_tiled(self.unet_pix, z, emb, tile_size=tile_size, overlap=overlap)
        self.unet_pix.to("cpu")
        torch.cuda.empty_cache()
        self.unet_full.to(self.device)
        return pred_sem, pred_pix

    @torch.no_grad()
    def decode_with_lambdas(
        self,
        z: torch.Tensor,
        x01: torch.Tensor,
        pred_sem: torch.Tensor,
        pred_pix: torch.Tensor | None,
        lambda_pix: float = 1.0,
        lambda_sem: float = 1.0,
        color_fix: str = "wavelet5",
        out_size: tuple[int, int] = (1280, 960),
    ) -> Image.Image:
        if pred_pix is None or (abs(lambda_pix - 1.0) < 1e-6 and abs(lambda_sem - 1.0) < 1e-6):
            pred = pred_sem
        else:
            pred = lambda_pix * pred_pix + lambda_sem * (pred_sem - pred_pix)
        z_out = z - pred
        dec = self.vae.decode(z_out / self.vae.config.scaling_factor).sample.clamp(-1.0, 1.0)
        dec01 = (dec * 0.5 + 0.5).clamp(0.0, 1.0)

        if color_fix == "wavelet5":
            dec01 = wavelet_color_fix_tensor(dec01, x01, levels=5)
        elif color_fix == "wavelet4":
            dec01 = wavelet_color_fix_tensor(dec01, x01, levels=4)
        elif color_fix == "adain":
            dec01 = adain_color_fix_tensor(dec01, x01)
        elif color_fix == "wavelet5_adain":
            dec01 = adain_color_fix_tensor(wavelet_color_fix_tensor(dec01, x01, levels=5), x01)
        elif color_fix == "none":
            pass

        pil = TF.to_pil_image(dec01[0].float().cpu())
        if pil.size != out_size:
            pil = pil.resize(out_size, Image.LANCZOS)
        return pil


def calc_curtain_delta_y(src_pil: Image.Image, out_pil: Image.Image) -> float:
    """Measure luminance delta on upper emerald green stage curtain (top 22% of frame)."""
    s = np.asarray(src_pil.resize(out_pil.size, Image.LANCZOS), dtype=np.float32)
    o = np.asarray(out_pil, dtype=np.float32)
    h = s.shape[0]
    s_top = s[: int(h * 0.22), :, :]
    o_top = o[: int(h * 0.22), :, :]
    # BT.709 Y
    sy = 0.2126 * s_top[..., 0] + 0.7152 * s_top[..., 1] + 0.0722 * s_top[..., 2]
    oy = 0.2126 * o_top[..., 0] + 0.7152 * o_top[..., 1] + 0.0722 * o_top[..., 2]
    return float((oy - sy).mean())


def make_comparison_strip(imgs_labeled: list[tuple[str, Image.Image]], crop_box=None, scale: int = 1) -> Image.Image:
    panels = []
    for label, im in imgs_labeled:
        p = im.crop(crop_box) if crop_box is not None else im.copy()
        if scale != 1:
            p = p.resize((p.width * scale, p.height * scale), Image.NEAREST if scale > 1 else Image.LANCZOS)
        # Add label header bar
        bar_h = 34
        canvas = Image.new("RGB", (p.width, p.height + bar_h), (18, 18, 22))
        canvas.paste(p, (0, bar_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), label, fill=(255, 240, 180))
        panels.append(canvas)
    total_w = sum(p.width for p in panels) + 6 * (len(panels) - 1)
    max_h = max(p.height for p in panels)
    out = Image.new("RGB", (total_w, max_h), (8, 8, 10))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 6
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sweep", "best_all"], default="sweep")
    ap.add_argument("--tile_size", type=int, default=96)
    ap.add_argument("--tile_overlap", type=int, default=32)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "keyframes").mkdir(exist_ok=True)
    (OUT_DIR / "comparisons").mkdir(exist_ok=True)
    (OUT_DIR / "crops").mkdir(exist_ok=True)

    wait_for_vram(3800)
    t_init = time.time()
    engine = PiSASREngine(load_pix=True)
    print(f"[PiSA-SR] Engine initialized in {time.time() - t_init:.2f}s", flush=True)

    # Sweep configurations:
    # 1) Scale: 2.1x direct (1280x960), 3x supersample (1824x1368 -> 1280x960), 4x native PiSA-SR (2432x1824 -> 1280x960)
    # 2) Lambda pairs: (1.0, 0.65), (1.0, 1.0), (1.0, 1.35), (1.15, 0.85)
    # 3) Color fix: wavelet5 vs adain
    scales = [
        ("s21_1280", 1280, 960),
        ("s30_1824", 1824, 1368),
        ("s40_2432", 2432, 1824),
    ]
    lambdas = [
        ("p10_s065", 1.0, 0.65),
        ("p10_s100", 1.0, 1.0),
        ("p10_s135", 1.0, 1.35),
        ("p115_s085", 1.15, 0.85),
    ]

    metrics = {}
    for scene_name, info in SCENES.items():
        print(f"\n================ {scene_name} ================", flush=True)
        src_native = Image.open(info["native"]).convert("RGB")
        src_mkv = Image.open(info["mkv"]).convert("RGB")
        metrics[scene_name] = {}

        # First save baseline comparison refs
        scene_results = {}

        for s_tag, tw, th in scales:
            t0 = time.time()
            z, x01, up_pil = engine.encode_image(src_native, tw, th, deterministic=True)
            t_enc = time.time() - t0

            t1 = time.time()
            pred_sem, pred_pix = engine.predict_branches(
                z, prompt="", tile_size=args.tile_size, overlap=args.tile_overlap, need_pix=True
            )
            t_unet = time.time() - t1

            for l_tag, l_pix, l_sem in lambdas:
                t2 = time.time()
                out_pil = engine.decode_with_lambdas(
                    z, x01, pred_sem, pred_pix,
                    lambda_pix=l_pix, lambda_sem=l_sem,
                    color_fix="wavelet5", out_size=(1280, 960),
                )
                t_dec = time.time() - t2
                key = f"{s_tag}_{l_tag}_wav5"
                out_path = OUT_DIR / "keyframes" / f"{scene_name}_{key}.png"
                out_pil.save(out_path)
                dy = calc_curtain_delta_y(src_mkv, out_pil)
                scene_results[key] = out_pil
                metrics[scene_name][key] = {
                    "enc_s": round(t_enc, 3),
                    "unet_2pass_s": round(t_unet, 3),
                    "dec_s": round(t_dec, 3),
                    "est_1pass_s": round(t_enc + t_unet * 0.45 + t_dec, 3),
                    "curtain_dY": round(dy, 3),
                }
                print(
                    f"  {key:24s} | enc={t_enc:.2f}s unet2={t_unet:.2f}s dec={t_dec:.2f}s | curtain_dY={dy:+.2f}",
                    flush=True,
                )

            # Also test AdaIN vs Wavelet5 on default (1.0, 1.0) at s40_2432
            if s_tag == "s40_2432":
                out_adain = engine.decode_with_lambdas(
                    z, x01, pred_sem, pred_pix,
                    lambda_pix=1.0, lambda_sem=1.0,
                    color_fix="adain", out_size=(1280, 960),
                )
                out_adain.save(OUT_DIR / "keyframes" / f"{scene_name}_s40_2432_p10_s100_adain.png")
                dy_a = calc_curtain_delta_y(src_mkv, out_adain)
                scene_results["s40_2432_p10_s100_adain"] = out_adain
                metrics[scene_name]["s40_2432_p10_s100_adain"] = {"curtain_dY": round(dy_a, 3)}
                print(f"  s40_2432_p10_s100_adain  | curtain_dY={dy_a:+.2f}", flush=True)

                # Also save 1440x1080 supersampled output for default & s135
                out_1440 = engine.decode_with_lambdas(
                    z, x01, pred_sem, pred_pix,
                    lambda_pix=1.0, lambda_sem=1.0,
                    color_fix="wavelet5", out_size=(1440, 1080),
                )
                out_1440.save(OUT_DIR / "keyframes" / f"{scene_name}_s40_p10_s100_1440x1080.png")

            del z, x01, pred_sem, pred_pix
            torch.cuda.empty_cache()

        # Build visual inspection grids!
        # Grid 1: Scale comparison on main zoom box (Source MKV vs 2.1x vs 3.0x vs 4.0x at p1.0/s1.0)
        g_scale = make_comparison_strip(
            [
                ("Source MKV 1280x960", src_mkv),
                ("PiSA 2.1x (1280) p1/s1", scene_results["s21_1280_p10_s100_wav5"]),
                ("PiSA 3.0x->1280 p1/s1", scene_results["s30_1824_p10_s100_wav5"]),
                ("PiSA 4.0x->1280 p1/s1", scene_results["s40_2432_p10_s100_wav5"]),
            ],
            crop_box=info["zoom"],
            scale=1,
        )
        g_scale.save(OUT_DIR / "comparisons" / f"{scene_name}_scale_zoom.png")

        # Grid 2: Lambda sweep at 4.0x on main zoom box
        g_lam = make_comparison_strip(
            [
                ("Source MKV", src_mkv),
                ("4x pix1.0 sem0.65", scene_results["s40_2432_p10_s065_wav5"]),
                ("4x pix1.0 sem1.00", scene_results["s40_2432_p10_s100_wav5"]),
                ("4x pix1.0 sem1.35", scene_results["s40_2432_p10_s135_wav5"]),
                ("4x pix1.15 sem0.85", scene_results["s40_2432_p115_s085_wav5"]),
            ],
            crop_box=info["zoom"],
            scale=1,
        )
        g_lam.save(OUT_DIR / "comparisons" / f"{scene_name}_lambda_zoom.png")

        # Grid 3: Extra critical crops (faces / text / robe folds / head edges)
        for cname, cbox in info["extra_crops"]:
            g_ext = make_comparison_strip(
                [
                    ("Source MKV", src_mkv),
                    ("PiSA 3x p1/s1", scene_results["s30_1824_p10_s100_wav5"]),
                    ("PiSA 4x p1/s0.65", scene_results["s40_2432_p10_s065_wav5"]),
                    ("PiSA 4x p1/s1.0", scene_results["s40_2432_p10_s100_wav5"]),
                    ("PiSA 4x p1/s1.35", scene_results["s40_2432_p10_s135_wav5"]),
                ],
                crop_box=cbox,
                scale=1,
            )
            g_ext.save(OUT_DIR / "crops" / f"{scene_name}_{cname}.png")

    with open(OUT_DIR / "bench_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("\n[DONE] Saved all benchmark keyframes, crops, comparisons & bench_metrics.json!", flush=True)


if __name__ == "__main__":
    main()
