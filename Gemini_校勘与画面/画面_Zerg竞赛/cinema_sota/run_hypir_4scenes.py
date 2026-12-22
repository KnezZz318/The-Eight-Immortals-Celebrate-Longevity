"""
SIGGRAPH 2025 HYPIR-SD2 (by XPixelGroup / SUPIR team) — All 4 Native 608x456 Scenes Benchmark
Runs BOTH 2x (1216x912->1280x960) and 4x supersampled (2432x1824->1280x960) with Wavelet bright-curtain lock.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms

SOTA_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\cinema_sota")
sys.path.insert(0, str(SOTA_DIR / "HYPIR"))
from HYPIR.enhancer.sd2 import SD2Enhancer

BASE_SD2 = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
WEIGHT_P = str(SOTA_DIR / "HYPIR" / "weights" / "HYPIR_sd2.pth")
SHARED = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
OUT_DIR = SOTA_DIR / "out_hypir"
LORA_MODS = [
    "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2",
    "conv_shortcut", "conv_out", "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj",
]

SCENE_PROMPTS = {
    "seg2_wide": (
        "1987 vintage stage documentary photograph of twelve traditional Chinese Beijing quyi elders "
        "standing in silk changshan robes in front of bright green stage curtain, crisp fabric folds, "
        "sharp clothing edges, red and gold embroidered tablecloth, 35mm film"
    ),
    "seg3_white": (
        "1987 vintage stage documentary photograph of Chinese Beijing quyi elders singing, center man in "
        "clean white silk robe with smooth clean-shaven chin and clear bright eyes, crisp robe folds, "
        "bright green stage curtain, sharp 35mm film"
    ),
    "seg4_sleeve": (
        "1987 vintage stage documentary photograph of Chinese Beijing quyi elder in dark navy silk robe "
        "raising sleeve with white cuff, crisp embroidered red gold tablecloth, sanxian musician on right, "
        "bright green stage curtain, sharp 35mm film"
    ),
    "seg5_closeup": (
        "1987 vintage stage documentary close-up photograph of Chinese Beijing quyi elder wearing black-rimmed "
        "glasses and blue silk robe singing expressively, crisp eyes, hair and ears, bright green stage curtain, 35mm film"
    ),
}

SCENES = [
    ("seg2_wide", "seg2_wide_f1450.png"),
    ("seg3_white", "seg3_white_f10850.png"),
    ("seg4_sleeve", "seg4_sleeve_f17480.png"),
    ("seg5_closeup", "seg5_closeup_f22120.png"),
]


def wavelet_color_lock(content_rgb: np.ndarray, style_rgb: np.ndarray) -> np.ndarray:
    c = content_rgb.astype(np.float32)
    s = style_rgb.astype(np.float32)
    return np.clip((c - cv2.GaussianBlur(c, (0, 0), 21.0)) + cv2.GaussianBlur(s, (0, 0), 21.0), 0, 255).round().astype(np.uint8)


def imread_rgb(p: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def imwrite_rgb(p: Path, rgb: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    buf.tofile(str(p))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[HYPIR] Loading SIGGRAPH 2025 HYPIR-SD2 on RTX 4060...", flush=True)
    t0 = time.time()
    model = SD2Enhancer(
        base_model_path=BASE_SD2,
        weight_path=WEIGHT_P,
        lora_modules=LORA_MODS,
        lora_rank=256,
        model_t=200,
        coeff_t=200,
        device="cuda",
    )
    model.init_models()
    print(f"[HYPIR] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    to_tensor = transforms.ToTensor()
    metrics = {}
    for sc, fn in SCENES:
        nat_p = SHARED / "native_608x456" / "keyframes" / fn
        mkv_p = SHARED / "mkv_1280x960" / "keyframes" / fn
        nat_pil = Image.open(nat_p).convert("RGB")
        mkv_rgb = imread_rgb(mkv_p)
        lq = to_tensor(nat_pil).unsqueeze(0)
        prompt = SCENE_PROMPTS[sc]
        metrics[sc] = {}

        for up in (2, 4):
            torch.cuda.synchronize()
            ts = time.time()
            torch.manual_seed(231)
            res_pil = model.enhance(
                lq=lq, prompt=prompt, scale_by="factor", upscale=up,
                patch_size=512, stride=256, return_type="pil",
            )[0]
            torch.cuda.synchronize()
            dt = time.time() - ts
            res_1280 = np.asarray(res_pil.resize((1280, 960), Image.LANCZOS), dtype=np.uint8)
            locked = wavelet_color_lock(res_1280, mkv_rgb)
            imwrite_rgb(OUT_DIR / f"{sc}_hypir_{up}x_1280x960.png", locked)
            metrics[sc][f"{up}x_s"] = round(dt, 2)
            print(f"  [HYPIR] {sc} {up}x: {dt:.2f}s", flush=True)
            torch.cuda.empty_cache()

    (OUT_DIR / "hypir_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[HYPIR DONE]", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
