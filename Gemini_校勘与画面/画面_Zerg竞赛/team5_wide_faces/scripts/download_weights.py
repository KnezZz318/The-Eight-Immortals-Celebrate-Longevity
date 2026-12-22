#!/usr/bin/env python3
"""Download Team 5 face detection, parsing, and restoration weights to E:."""
import os
import sys
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Add team3 scripts to reuse fast_dl.parallel_download
sys.path.insert(0, r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team3_vsr_face\scripts")
from fast_dl import parallel_download

WEIGHTS_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team5_wide_faces\weights")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Candidate URLs (primary + fallbacks)
TARGETS = {
    "retinaface_10g.onnx": [
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/retinaface_10g.onnx",
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/retinaface_10g.onnx",
    ],
    "bisenet_resnet_34.onnx": [
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx",
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
    ],
    "gpen_bfr_512.onnx": [
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gpen_bfr_512.onnx",
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_512.onnx",
    ],
    "gfpgan_1.4.onnx": [
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
        "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
    ],
    "GFPGANv1.4.pth": [
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
        "https://huggingface.co/gmk123/GFPGAN/resolve/main/GFPGANv1.4.pth",
    ],
}

def dl_one(name: str, urls: list):
    dest = WEIGHTS_DIR / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[SKIP] {name} already exists ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return (name, True, "cached")
    for url in urls:
        try:
            print(f"[TRY] {name} <- {url}", flush=True)
            parallel_download(url, str(dest), workers=8, chunk_mb=4)
            if dest.exists() and dest.stat().st_size > 1_000_000:
                return (name, True, url)
        except Exception as e:
            print(f"[FAIL] {name} ({url}): {e}", flush=True)
    return (name, False, "all failed")

if __name__ == "__main__":
    # Skip GFPGANv1.4.pth if gfpgan_1.4.onnx succeeds, or download the 4 ONNX models in parallel!
    onnx_targets = ["retinaface_10g.onnx", "bisenet_resnet_34.onnx", "gpen_bfr_512.onnx", "gfpgan_1.4.onnx"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(dl_one, k, TARGETS[k]) for k in onnx_targets]
        results = [f.result() for f in futs]
    print("\n=== DOWNLOAD SUMMARY ===", flush=True)
    for name, ok, info in results:
        p = WEIGHTS_DIR / name
        sz = p.stat().st_size / 1e6 if p.exists() else 0.0
        print(f"  {name}: ok={ok} ({sz:.1f} MB) [{info}]", flush=True)
    # If gfpgan_1.4.onnx failed, fallback to GFPGANv1.4.pth
    if not any(n == "gfpgan_1.4.onnx" and ok for n, ok, _ in results):
        dl_one("GFPGANv1.4.pth", TARGETS["GFPGANv1.4.pth"])
