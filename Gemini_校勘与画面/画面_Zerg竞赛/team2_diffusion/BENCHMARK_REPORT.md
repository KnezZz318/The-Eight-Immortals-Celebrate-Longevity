# Team 2 (`zerg-diffusion`) — 2025–2026 Video Diffusion Restoration Benchmark Report

## Hardware & Environment Observed
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, CUDA 12.6, PyTorch `2.14.1+cu126`, `triton-windows 3.9.0`)
- **System RAM / Disk Constraint:** `23.73 GB` RAM (`~19.4–19.5 GB` committed by OS + concurrent swarm workers, leaving `3.2–6.2 GB` free); **`C:\` has only `3.0 GB` free** (preventing `C:\pagefile.sys` expansion), while `E:\` has `555+ GB` free.

## Real Local Runs & Diagnostics (Zero Theorizing)

### 1. `SeedVR2-3B` (`numz/ComfyUI-SeedVR2_VideoUpscaler` v2.5.24)
- **Downloaded & Verified on `E:` (`_models/SEEDVR2/`):**
  - `ema_vae_fp16.safetensors` (`478.1 MB`)
  - `seedvr2_ema_3b_fp8_e4m3fn.safetensors` (`3,234.4 MB`)
  - `seedvr2_ema_3b-Q4_K_M.gguf` (`1,902.9 MB`)
- **Fixes Applied:** Patched `downloads.py` SHA256 chunk read & staged pure-ASCII I/O path (`E:\~Video\_zerg_t2_io\`) to bypass Windows OpenCV Unicode path bug.
- **Measured Result on RTX 4060 (`608×456 -> 1280×960`, LAB color preservation, tiled VAE):**
  - **Phase 1 (Tiled VAE Encoding): SUCCEEDED!** `1.95s/frame`, Peak VRAM **`3.77 GB`**.
  - **Phase 2 (DiT 3B FP8 Loading): BLOCKED by Windows Pagefile Commit Limit** — `safetensors.safe_open()` threw `OSError: 页面文件太小，无法完成操作。 (os error 1455)` (both with CPU offload and direct CUDA load due to Windows virtual commit limit when `C:\` has only `3.0 GB` free).
  - **Phase 2 (DiT 3B Q4_K_M GGUF, 1.90 GB): STALLED** at `1922 MiB` VRAM / `0% GPU` for >5m under the same Windows commit-limit / WDDM paging ceiling.

### 2. `FlashVSR-v1.1 Tiny-Long` (`lihaoyun6/FlashVSR_plus` + `JunhaoZhuang/FlashVSR-v1.1`)
- **Downloaded & Verified on `E:` (`_repos/FlashVSR_plus/models/FlashVSR-v1.1/`):**
  - `LQ_proj_in.ckpt` (`549.0 MB`), `TCDecoder.ckpt` (`180.3 MB`), `Wan2.1_VAE.pth` (`484.1 MB`), `diffusion_pytorch_model_streaming_dmd.safetensors` (`5,413.1 MB`) — total `6.63 GB`, plus `triton-windows 3.9.0`.
- **Measured Result on RTX 4060 (`seg5_closeup` 25f, `-v 11 -m tiny-long -s 4 --tiled-dit --tile-size 256 --unload-dit --color-fix`):**
  - **BLOCKED by the exact same Windows Pagefile Commit Limit** — `safe_open("diffusion_pytorch_model_streaming_dmd.safetensors", device="cpu")` threw `OSError: 页面文件太小，无法完成操作。 (os error 1455)`.

## 1-Step Unlock for User (Zero Re-Downloads Required)
All repos, dependencies (`triton-windows`, `omegaconf`, `peft`, `rotary_embedding_torch`, `gguf`), and **12.4 GB of verified weights** are already cached on `E:`. To unlock both `SeedVR2-3B FP8` and `FlashVSR-v1.1 Tiny-Long` on this machine:
- Add a **32 GB Windows Pagefile on `E:\`** (System Properties -> Advanced -> Performance Settings -> Virtual Memory -> Custom size on `E:` `32768 MB`), then run `SeedVR2/inference_cli.py` or `FlashVSR_plus/run.py` against `E:\~Video\_zerg_t2_io\`.

## Tournament Recommendation
Do not delay final convergence on Windows pagefile expansion — proceed immediately via `@gpu-forge`'s `fusion_engine/zone_compositor.py` combining Team 1 Round-2 (`4xNomos8kDAT` / `2xLiveActionV1_SPAN` + `CrispFold`), Team 3 (`T3B_v2` close-ups), Team 5 + Ref-Bank (reference-guided wide/medium faces), Team 6 (`PiSA-SR`/`OSEDiff` lightweight 1-step diffusion if ready), and Team 4 (`v5 Vibrant Bright-Stage`, `ΔY_curtain = 0`).
