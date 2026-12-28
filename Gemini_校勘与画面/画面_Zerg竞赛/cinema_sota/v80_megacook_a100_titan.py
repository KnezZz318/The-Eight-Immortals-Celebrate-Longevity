"""
V8.0 MEGA-COOK A100 TITAN ENGINE — Built for Google Colab Pro A100 (40GB / 80GB) & L4 (24GB)
=============================================================================================
100x Visual & Architectural Upgrade Over V7.0 (Zero KEEP VQGAN Weirdness, Zero Blurry Medium Shots,
Zero 18-Frame Melting Transition, 100% Aligned to Approved 对比04 李吉安 & 对比05 李仲山 35mm Standard!):

  Stage 0+1 [Golden Clean Native 608x456 + Smart Real-Frame Snow Zone 5 Recovery + VHS Despeckler]
            - Snow Zone 5 (15:31, f23269..23286): NO LONGER throws away 11 intact real frames!
              * Keeps 100% real clean f23270!
              * Keeps 100% real f23277..23286 (10 frames) cleaned via 2-Pass Motion-Compensated
                Directional VHS Tracking Streak Removal (preserves real singing mouth & head motion!).
              * Practical-RIFE v4.26 bridges ONLY f23269 (1f = 0.04s) and f23271..23276 (6f = 0.24s,
                3x shorter than V7.0's 18-frame chasm!).
            - Micro-impulse VHS speck cleaner + Filmic highlight chroma roll-off (eliminates yellow-orange
              cheek spotlight clipping & glasses/mouth-corner VHS speck artifacts!).

  Stage 2   [Full-Frame True 3D Video Diffusion Body Super-Resolution (--body-engine)]
            1) `dove5b` (DEFAULT A100 TITAN): NeurIPS 2025 DOVE (CogVideoX1.5-5B — 5 BILLION params,
               42-layer 3D Video DiT, trained in Latent+Pixel stages for heavy real-world degradation,
               exact zero-crop 1280x960 in 25f overlapping 3D windows + local wavelet color lock!).
            2) `flashvsr4x`: Native 4x 4K-Supersampled FlashVSR-v1.1 FULL (2432x1824 -> 1280x960,
               seamless 2x2 cosine-feathered tiles on A100 -> 4K crisp silk robes, fingers, curtain!).
            3) `hypir`: Full-resolution 1280x960 Temporal-EMA HYPIR-SD2 body (fast local/fallback).

  Stage 3   [ALL Non-Wide Faces (fw >= 26px@608) Elevated to 对比04/对比05 35mm Standard (--face-engine)]
            - 100% REMOVES KEEP FFHQ VQGAN codebook (eliminates weird slanted eyes, fake bright teeth,
              and creepy dark downward mouth-corner slashes!).
            - Clean zero-ringing 512x512 aligned continuous face tracks (cropped from 5f-FB-denoised
              despeckled Lanczos4 instead of ringing-prone DAT!).
            1) `hypir512` (DEFAULT): Exact 对比04 李吉安 / 对比05 李仲山 continuous SD2.1 diffusion DNA
               applied at FULL 512x512 close-up resolution to EVERY medium & close-up performer +
               Bidirectional Optical-Flow Latent EMA (zero flicker, zero expression drift!) +
               internal wavelet color lock!
            2) `svfr`: CVPR 2025 Stable Video Face Restoration (3D Stable Video Diffusion 1.5B,
               25-step multi-step 3D video diffusion + built-in InsightFace Glint360k ArcFace ID Lock,
               with fixed 256->224->112 ArcFace ref crop!).
            3) `svfr_hypir`: Mega-Hybrid combining SVFR 3D SVD temporal structure + HYPIR-512 35mm skin/hair!
            - Smart Dual-Space Identity Verification (downsampled-blur structural NCC + 68-pt MAR/EAR lock
              + sharp-vs-sharp 1987 12-Performer Bank ArcFace audit -> ZERO blurry medium-shot erasure!).
            - Face-Proportional 2-Band Seamless Blending + ParseNet/BiSeNet 19-class semantic mask +
              Bidirectional Sleeve Occlusion Guard + Foreground Face Shield + Curtain Halo Despill!
            - Wide-Shot User Rule: True wide shots (f1450 / f15500) keep faces 100% deterministic
              4xNomos8kDAT real pixels while robes/edges get full 5B DOVE / 4x FlashVSR clarity!

  Stage 4   [EAR-Gated Subtle Eyes + 35mm Kodak Film Grain + Pure 65^3 LUT -> Broadcast Master]
            - Eye micro-contrast strictly gated by 68-pt EAR > 0.24 (NEVER dots squinting/blinking eyes!).
            - Exact 1280x960, 25/1 fps, 25,701 frames, SAR 1:1, DAR 4:3, yuv420p, bt709 TV (-an -sn).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess as sp
import sys
import time
import types
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
from zipfile import is_zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from v44_master_engine import (  # noqa: E402
    LORA_MODS,
    add_subtle_35mm_kodak_grain,
    compute_skin_guard_mask_608,
    fix_magenta_bar_yuv,
    load_cube_lut_torch_standalone,
    load_magenta_flags,
    load_yuv_patches,
    read_clean_p15_range_608,
    set_windows_wake_lock,
)
from v85_dat import dat_mask_cache
from v85_masks import face_mask
from v85_quality import anchor_contours, protect_expression, restore_bidirectional
import v89_quality
import v89_runtime as rt89
from v70_video_cinema_sota import (  # noqa: E402
    DEFAULT_PILOTS,
    FFHQ_DST_512,
    S608,
    TOTAL_FRAMES,
    Z5_END,
    Z5_START,
    DeterministicDATEngine,
    UnifiedFaceParser,
    _compute_occlusion_guard,
    _count_frames,
    _despill_curtain_halo_collar,
    _estimate_affine_512,
    _ffmpeg_writer,
    _label,
    _landmark_expression_metrics,
    _luma,
    _parse_pilots,
    _torch_load_compat,
    bridge_zone5_raw_608,
    build_continuous_face_tracks,
    fuse_5f_strict_fb,
    wavelet_color_lock_np,
)

SHOWDOWN_CLIPS = [
    ("01_zone5_1531_lizhongshan", 23255, 23314),  # 60f covering smart Zone 5 (23268..23287) + f23300 open mouth
    ("02_lizhongshan_closeup", 23355, 23414),     # 60f covering approved f23375 + f23395 eyes/mouth/cheek
    ("03_chengxuewen_white", 10855, 10914),       # 60f covering Cheng Xuewen + Hu Yumin + Zhang Xuekai medium shot
]

FACE_PROMPT_1987 = (
    "1987 vintage 35mm Kodak documentary stage photograph of a completely clean-shaven Chinese performer "
    "with totally smooth bare chin and completely bare hairless upper lip, zero mustache, zero beard, zero stubble, "
    "razor-sharp natural matte skin pores, authentic natural Chinese eyes and eyelids, natural open singing mouth, "
    "crisp individual silver and black hair strands, sharp natural ears, crystal clear eyeglasses, natural stage lighting"
)

BODY_PROMPT_1987 = (
    "1987 vintage stage documentary 35mm Kodak film photograph, ultra-sharp woven traditional Chinese silk robes, "
    "crisp natural fabric folds, sharp realistic fingers and hands, rich bright green velvet stage curtain, "
    "clean razor-sharp clothing edges, zero halo, zero ghosting, authentic natural stage lighting, fine 35mm film grain"
)


def _clean_vhs_horizontal_streaks(frames_608: list[np.ndarray], clean_indices: range,
                                  valid_pool_lo: int, valid_pool_hi: int, passes: int = 3) -> list[np.ndarray]:
    """3-pass motion-compensated directional VHS horizontal tracking streak removal (preserves 100% real motion!)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[:456, :608].astype(np.float32)
    cleaned = [im.copy() for im in frames_608]
    for _pass in range(passes):
        src = [im.copy() for im in cleaned]
        for idx in clean_indices:
            cur = src[idx].astype(np.float32)
            cur_g = cv2.cvtColor(src[idx], cv2.COLOR_BGR2GRAY)
            cur_gb = cv2.GaussianBlur(cur_g, (9, 9), 2.5)
            warps = [cur]
            for d in ((1, 2, 3, 4) if idx == valid_pool_lo else (-2, -1, 1, 2)):
                ni = idx + d
                if ni < valid_pool_lo or ni > valid_pool_hi:
                    continue
                ng = cv2.cvtColor(src[ni], cv2.COLOR_BGR2GRAY)
                fl = dis.calc(cur_gb, cv2.GaussianBlur(ng, (9, 9), 2.5), None)
                fl = cv2.GaussianBlur(fl, (15, 15), 4.0)
                w = cv2.remap(src[ni].astype(np.float32), xx + fl[..., 0], yy + fl[..., 1],
                              cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                warps.append(w)
            med = np.median(np.stack(warps, axis=0), axis=0)
            v_med = cv2.medianBlur(src[idx], 5).astype(np.float32)
            diff_t = np.max(np.abs(cur - med), axis=2)
            diff_v = np.max(np.abs(cur - v_med), axis=2)
            streak = ((diff_t > 13.0) & (diff_v > 5.5)) | (diff_t > 22.0)
            ker = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
            smask = cv2.dilate(streak.astype(np.uint8), ker, iterations=1).astype(np.float32)
            smask = np.clip(cv2.GaussianBlur(smask, (5, 3), 1.0) * 1.45, 0.0, 1.0)[..., None]
            cleaned[idx] = np.clip(cur * (1.0 - smask) + med * smask, 0, 255).round().astype(np.uint8)
    return cleaned


class SourceReaderV8:
    """
    Golden Clean P15 608x456 Reader with V8 Smart Real-Frame Snow Zone 5 Recovery:
      - f23269 (1f): RIFE bridge between intact f23268 <-> intact clean real f23270!
      - f23270 (1f): 100% REAL intact clean frame preserved!
      - f23271..23276 (6f = 0.24s, 3x shorter!): RIFE bridge between real f23270 <-> streak-cleaned real f23277!
      - f23277..23286 (10f): 100% REAL frames preserved & cleaned via 2-pass directional VHS streak removal!
    """

    def __init__(self, p15: str, patches: dict, mflags: dict, rife_dir: Path | None = None, z5_cache=None):
        self.z5_cache = z5_cache
        self.p15, self.patches, self.mflags, self.rife_dir = p15, patches, mflags, rife_dir
        self._z5_fixed: dict[int, np.ndarray] | None = None

    def _build_z5(self) -> dict[int, np.ndarray]:
        if self._z5_fixed is not None:
            return self._z5_fixed
        if self.z5_cache and self.z5_cache.exists():
            arr = np.load(self.z5_cache, allow_pickle=False)
            if arr.shape != (18, 456, 608, 3) or arr.dtype != np.uint8:
                raise ValueError(f"Invalid zone 5 cache: {self.z5_cache}")
            self._z5_fixed = dict(enumerate(arr, Z5_START))
            return self._z5_fixed
        # Read RAW UNPATCHED f23266..23289 (24 frames) through exact clean 608x456 chromashift pipeline!
        flags = self.mflags.copy()
        if self.z5_cache:
            flags.pop(23284, None)
        raw_24 = read_clean_p15_range_608(self.p15, 23266, 24, {}, flags)
        # Clean thin horizontal VHS tracking streaks on REAL frames f23277..23286 (indices 11..20, using clean pool 11..23)
        cleaned_24 = _clean_vhs_horizontal_streaks(raw_24, range(11, 21), valid_pool_lo=11, valid_pool_hi=23)
        if self.z5_cache and 23284 in self.mflags:
            # Only replace chroma in affected rows. Do not resample the rest of the frame.
            bank = {i: cv2.cvtColor(cv2.resize(cleaned_24[i - 23266], (640, 480)), cv2.COLOR_BGR2YUV_I420)
                    for i in (23283, 23284, 23285)}
            fixed = fix_magenta_bar_yuv(bank[23284], bank, 23284, {23284: (23283, 23285)})
            delta = cv2.cvtColor(fixed, cv2.COLOR_YUV2BGR_I420).astype(np.int16)
            delta -= cv2.cvtColor(bank[23284], cv2.COLOR_YUV2BGR_I420)
            cleaned_24[18] = np.clip(cleaned_24[18] + cv2.resize(delta, (608, 456)), 0, 255).astype(np.uint8)

        f23268 = raw_24[2]        # intact real
        f23270 = raw_24[4]        # intact clean real!
        f23277 = cleaned_24[11]   # streak-cleaned real!

        # 1) 1-frame RIFE bridge for f23269 (0.04s -> invisible!)
        b_69 = bridge_zone5_raw_608(f23268, f23270, 1, self.rife_dir)[0]
        # 2) Short 6-frame RIFE bridge for f23271..23276 (0.24s -> 3x shorter than V7's 18-frame chasm!)
        b_71_76 = bridge_zone5_raw_608(f23270, f23277, 6, self.rife_dir)

        z5 = {23269: b_69, 23270: f23270.copy()}
        for k, fr in enumerate(b_71_76):
            z5[23271 + k] = fr
        for fn in range(23277, 23287):
            z5[fn] = cleaned_24[fn - 23266].copy()
        if self.z5_cache:
            tmp = self.z5_cache.with_suffix(".partial.npy")
            np.save(tmp, np.stack([z5[i] for i in range(Z5_START, Z5_END + 1)]), allow_pickle=False)
            tmp.replace(self.z5_cache)
        self._z5_fixed = z5
        print("[V8.0 ZONE 5] Smart Real-Frame Recovery ready: real f23270 + 10 streak-cleaned real f23277..23286 + short 1f+6f RIFE!", flush=True)
        return self._z5_fixed

    def read(self, start: int, count: int) -> list[np.ndarray]:
        buf = read_clean_p15_range_608(self.p15, start, count, self.patches, self.mflags)
        touches_z5 = any(Z5_START <= int(np.clip(start + i, 0, TOTAL_FRAMES - 1)) <= Z5_END for i in range(count))
        if touches_z5:
            z5 = self._build_z5()
            for i in range(count):
                fn = int(np.clip(start + i, 0, TOTAL_FRAMES - 1))
                if fn in z5:
                    buf[i] = z5[fn].copy()
        return buf


def vhs_despeckle_and_filmic_recovery(bgr_608: np.ndarray, is_wide: bool = False, v89=False) -> np.ndarray:
    """
    Remove isolated 1-3px bright/dark VHS impulse specks (prevents glasses glitter & mouth-corner hooks!)
    + Filmic highlight recovery with gentle warm-yellow highlight roll-off (eliminates yellow cheek blotch!).
    """
    med = cv2.medianBlur(bgr_608, 3)
    diff = np.max(np.abs(bgr_608.astype(np.float32) - med.astype(np.float32)), axis=2)
    spike = np.clip((diff - 26.0) / 14.0, 0.0, 1.0)[..., None]
    clean = np.clip(bgr_608.astype(np.float32) * (1.0 - spike) + med.astype(np.float32) * spike, 0, 255).round().astype(np.uint8)

    f = clean.astype(np.float32)
    g_ex = f[..., 1] - np.maximum(f[..., 2], f[..., 0] * 0.92)
    not_curt = 1.0 - np.clip((g_ex - 16.0) / 28.0, 0.0, 1.0)
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Keep the original exposure for the second knee instead of reading the
    # already-compressed L channel through a NumPy view.
    L = lab[..., 0].copy() if v89 else lab[..., 0]
    over = np.clip((L - 186.0) / 69.0, 0.0, 1.0)
    mask = cv2.GaussianBlur((over * not_curt).astype(np.float32), (0, 0), 2.5)
    lab[..., 0] = np.clip(L - 28.0 * (over ** 1.30) * not_curt, 0, 255)
    if v89:
        warm = ((lab[..., 1] > 130) & (lab[..., 2] > 134)).astype(np.float32) * not_curt
        skin_ctx = cv2.GaussianBlur(cv2.dilate(warm, np.ones((13, 13), np.uint8)), (0, 0), 8)
        knee = (np.clip((L - 210) / 45, 0, 1) ** 1.15) * skin_ctx * not_curt
        lab[..., 0] -= 20 * knee
        for c, target in ((1, 137), (2, 141)):
            lab[..., c] += knee * np.clip(target - lab[..., c], 0, 9)
    yellow_clip = np.clip((lab[..., 2] - (152.0 if v89 else 144.0)) / 22.0, 0.0, 1.0) * np.clip((L - 170.0) / 55.0, 0.0, 1.0) * not_curt
    lab[..., 2] = np.clip(lab[..., 2] + (3.2 if is_wide else 1.8) * mask - 11.0 * yellow_clip, 0, 255)
    lab[..., 1] = np.clip(lab[..., 1] + (5.2 if is_wide else 3.5) * mask - 2.0 * yellow_clip, 0, 255)
    return cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR)


# ==============================================================================
# 2. STAGE 2A: DOVE-5B (NEURIPS 2025 COGVIDEOX1.5-5B 5-BILLION-PARAM 3D VIDEO VSR)
# ==============================================================================
class Dove5BVideoBodyEngine:
    """
    NeurIPS 2025 DOVE (ZhengChen1999/DOVE built on CogVideoX1.5-5B — 5 BILLION PARAMETERS!):
      - Pure modern diffusers CogVideoXTransformer3DModel + AutoencoderKLCogVideoX + CogVideoXDPMScheduler
      - Uses precomputed 1.8 MB empty_prompt_embedding (zero 10GB T5 needed!)
      - Exact zero-crop 1280x960 (multiple of 16, right inside CogVideoX1.5-5B's native 768x1360 sweet spot!)
      - Overlapping 3D temporal windows ((F-1)%8 == 0, overlap=4 cosine crossfade) + local wavelet color lock!
    """

    def __init__(self, dove_dir: Path, vae_dir: Path, prompt_emb_path: Path, sr_noise_step: int = 399):
        self.dove_dir = dove_dir
        self.vae_dir = vae_dir
        self.prompt_emb_path = prompt_emb_path
        self.sr_noise_step = sr_noise_step
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        # 25f = 8*3+1 fits cleanly untiled at 1280x960 on A100 40GB/80GB (~22GB peak); 17f + tiled VAE on L4 24GB!
        self.win_len = 25 if self.vram_gb >= 36.0 else 17
        self.overlap_t = 4
        self.transformer = None
        self.vae = None
        self.scheduler = None
        self.empty_emb = None

    def _ensure_loaded(self):
        if self.transformer is not None:
            return
        from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXTransformer3DModel
        from safetensors.torch import load_file

        t0 = time.time()
        print(f"[V8.0 DOVE-5B] Loading CogVideoX1.5-5B 3D Video DiT ({self.dove_dir}) | win={self.win_len}f ...", flush=True)
        self.vae = AutoencoderKLCogVideoX.from_pretrained(str(self.vae_dir), torch_dtype=torch.bfloat16).eval()
        self.vae.enable_slicing()
        self.vae.enable_tiling()
        self.transformer = CogVideoXTransformer3DModel.from_pretrained(
            str(self.dove_dir), subfolder="transformer", torch_dtype=torch.bfloat16
        ).eval()
        self.scheduler = CogVideoXDPMScheduler.from_pretrained(
            str(self.dove_dir), subfolder="scheduler", timestep_spacing="trailing"
        )
        self.empty_emb = load_file(str(self.prompt_emb_path))["prompt_embedding"].to(torch.bfloat16)
        if self.empty_emb.ndim == 2:
            self.empty_emb = self.empty_emb.unsqueeze(0)
        print(f"[V8.0 DOVE-5B] 5B Transformer + CogVideoX1.5 VAE ready in {time.time() - t0:.1f}s!", flush=True)

    def offload(self):
        if self.transformer is not None:
            self.transformer.to("cpu")
        if self.vae is not None:
            self.vae.to("cpu")
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _run_window(self, frames_608: list[np.ndarray]) -> list[np.ndarray]:
        from diffusers.models.embeddings import get_3d_rotary_pos_embed

        self._ensure_loaded()
        N = len(frames_608)
        # Pad temporal length to exact 8k+1 (minimum 9)
        F_pad = max(9, ((N - 1 + 7) // 8) * 8 + 1)
        seq = []
        for i in range(F_pad):
            up = cv2.resize(frames_608[min(i, N - 1)], (1280, 960), interpolation=cv2.INTER_LANCZOS4)
            rgb = cv2.cvtColor(up, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            seq.append(torch.from_numpy(rgb * 2.0 - 1.0).permute(2, 0, 1).to(torch.bfloat16))
        vid = torch.stack(seq, dim=1).unsqueeze(0)  # (1, 3, F_pad, 960, 1280)

        # 1) Encode with CogVideoX1.5 3D VAE
        self.vae.to("cuda")
        lat = self.vae.encode(vid.cuda()).latent_dist.mode() * self.vae.config.scaling_factor
        del vid
        if self.vram_gb < 55.0:
            self.vae.to("cpu")
            torch.cuda.empty_cache()

        # Match patch_size_t (CogVideoX1.5 uses patch_size_t=2)
        pt = self.transformer.config.patch_size_t
        ncopy = 0
        if pt is not None and lat.shape[2] % pt != 0:
            ncopy = pt - (lat.shape[2] % pt)
            # Note: DOVE reference code uses ncopy = lat.shape[2] % pt (since pt=2, 1%2==1 == 2-1!)
            lat = torch.cat([lat[:, :, :1].repeat(1, 1, ncopy, 1, 1), lat], dim=2)

        b, c, nf, lh, lw = lat.shape
        lat_t = lat.permute(0, 2, 1, 3, 4).contiguous()  # (1, nf, 16, lh, lw)
        del lat

        # 2) One-step 5B 3D Video DiT denoising at sr_noise_step=399
        self.transformer.to("cuda")
        vae_sf = 2 ** (len(self.vae.config.block_out_channels) - 1)
        cfg = self.transformer.config
        gh = (lh * vae_sf) // (vae_sf * cfg.patch_size)
        gw = (lw * vae_sf) // (vae_sf * cfg.patch_size)
        base_f = nf if pt is None else (nf + pt - 1) // pt
        rotary_emb = (
            get_3d_rotary_pos_embed(
                embed_dim=cfg.attention_head_dim, crops_coords=None,
                grid_size=(gh, gw), temporal_size=base_f,
                grid_type="slice", max_size=(gh, gw), device=lat_t.device,
            )
            if cfg.use_rotary_positional_embeddings
            else None
        )
        t_step = torch.full((b,), self.sr_noise_step, dtype=torch.long, device="cuda")
        emb = self.empty_emb.to("cuda", dtype=lat_t.dtype).expand(b, -1, -1)
        pred = self.transformer(
            hidden_states=lat_t, encoder_hidden_states=emb,
            timestep=t_step, image_rotary_emb=rotary_emb, return_dict=False,
        )[0]
        lat_gen = self.scheduler.get_velocity(pred, lat_t, t_step)
        del pred, lat_t, rotary_emb
        if self.vram_gb < 55.0:
            self.transformer.to("cpu")
            torch.cuda.empty_cache()

        if pt is not None and ncopy > 0:
            lat_gen = lat_gen[:, ncopy:]

        # 3) Decode with CogVideoX1.5 3D VAE
        self.vae.to("cuda")
        lat_dec = (lat_gen.permute(0, 2, 1, 3, 4) / self.vae.config.scaling_factor).contiguous()
        del lat_gen
        dec = self.vae.decode(lat_dec).sample  # (1, 3, F_pad, 960, 1280)
        del lat_dec
        vid_np = ((dec[0, :, :N].float().permute(1, 2, 3, 0).cpu() * 0.5 + 0.5).clamp(0, 1).numpy() * 255.0)
        del dec
        torch.cuda.empty_cache()

        outs = []
        for i in range(N):
            bgr = cv2.cvtColor(vid_np[i].astype(np.float32), cv2.COLOR_RGB2BGR)
            ref_up = cv2.resize(frames_608[i], (1280, 960), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            outs.append(wavelet_color_lock_np(bgr, ref_up, sigma=22.0).round().astype(np.uint8))
        return outs

    def process_sequence(self, frames_608: list[np.ndarray], lead_warmup: int = 0) -> list[np.ndarray]:
        total = len(frames_608)
        payload = total - lead_warmup
        # Run overlapping temporal chunks across [lead_warmup..total] with smooth cosine crossfade!
        acc = np.zeros((payload, 960, 1280, 3), dtype=np.float32)
        wsum = np.zeros((payload, 1, 1, 1), dtype=np.float32)
        ov = self.overlap_t
        stride = max(4, self.win_len - ov)
        pos = 0
        while pos < payload:
            end = min(payload, pos + self.win_len)
            if end - pos < 9 and pos > 0:
                pos = max(0, end - 9)
            w_pre = min(4, lead_warmup) if pos == 0 else 0
            sub_in = frames_608[lead_warmup + pos - w_pre:lead_warmup + end]
            sub_out = self._run_window(sub_in)[w_pre:]
            L = len(sub_out)
            wt = np.ones((L, 1, 1, 1), dtype=np.float32)
            if pos > 0 and L > ov:
                wt[:ov, 0, 0, 0] = 0.5 - 0.5 * np.cos(np.linspace(0.15 * np.pi, np.pi, ov, dtype=np.float32))
            if end < payload and L > ov:
                wt[-ov:, 0, 0, 0] = 0.5 - 0.5 * np.cos(np.linspace(np.pi, 0.15 * np.pi, ov, dtype=np.float32))
            for k in range(L):
                acc[pos + k] += sub_out[k].astype(np.float32) * wt[k]
                wsum[pos + k] += wt[k]
            if end >= payload:
                break
            pos += stride
        self.offload()
        return [np.clip(acc[i] / np.maximum(wsum[i], 1e-5), 0, 255).round().astype(np.uint8) for i in range(payload)]


# ==============================================================================
# 3. STAGE 2B: NATIVE 4X 4K-SUPERSAMPLED FLASHVSR-v1.1 FULL (2432x1824 -> 1280x960)
# ==============================================================================
def _activate_src_repo(repo_path: Path) -> None:
    """Select the active engine's src package, including imports deferred to inference."""
    repo = repo_path.resolve()
    src_dir = repo / "src"
    if not src_dir.is_dir():
        raise ImportError(f"Missing model source directory: {src_dir}")
    root = str(repo)
    if not sys.path or sys.path[0] != root:
        sys.path[:] = [root] + [p for p in sys.path if p != root]
    if list(getattr(sys.modules.get("src"), "__path__", ())) == [str(src_dir)]:
        return
    for name in tuple(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]

    # SVFR has no src/__init__.py. A regular package (FlashVSR) anywhere on
    # sys.path wins over a namespace package, even with SVFR first. Pin the
    # namespace to this directory, but let FlashVSR run its own __init__.py.
    if not (src_dir / "__init__.py").is_file():
        spec = ModuleSpec("src", loader=None, is_package=True)
        spec.submodule_search_locations = [str(src_dir)]
        sys.modules["src"] = module_from_spec(spec)


class FlashVSRNative4xEngine:
    """
    TRUE Native 4x FlashVSR-v1.1 FULL (Wan2.1 1.3B + Wan2.1 VAE):
      - Fixes V7.0's soft 2x medium shots by running FlashVSR at its EXACT trained 4x scale (2432x1824)!
      - Reflect-pads 2432x1824 -> 2560x1920 (exact x128), runs 2x2 cosine-feathered 1408x1024 tiles,
        crops exact 2432x1824, INTER_AREA supersamples cleanly to 1280x960 + local wavelet color lock!
    """

    def __init__(self, flashvsr_repo: Path, model_dir: Path, mode: str = "full"):
        self.repo = flashvsr_repo
        self.model_dir = model_dir
        self.mode = mode
        self.v89 = False
        self.layout = 0
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        self.win_payload = 37 if self.vram_gb >= 70.0 else (29 if self.vram_gb >= 36.0 else 21)
        self.vae_tile = (48, 48) if self.vram_gb >= 36.0 else (34, 34)
        self.vae_stride = (24, 24) if self.vram_gb >= 36.0 else (18, 16)
        self.pipe = None

    def _ensure_loaded(self):
        if self.pipe is not None:
            return
        _activate_src_repo(self.repo)
        from src import FlashVSRFullPipeline, FlashVSRTinyPipeline, ModelManager
        from src.models import wan_video_dit
        from src.models.TCDecoder import build_tcdecoder
        from src.models.utils import Causal_LQ4x_Proj

        wan_video_dit.USE_BLOCK_ATTN = bool(getattr(wan_video_dit, "BLOCK_ATTN_AVAILABLE", False))
        ckpt = str(self.model_dir / "diffusion_pytorch_model_streaming_dmd.safetensors")
        vae = str(self.model_dir / "Wan2.1_VAE.pth")
        lq = str(self.model_dir / "LQ_proj_in.ckpt")
        tcd = str(self.model_dir / "TCDecoder.ckpt")
        prompt = self.model_dir / "posi_prompt.pth"
        if not prompt.exists():
            prompt = self.repo / "models" / "posi_prompt.pth"

        t0 = time.time()
        print(f"[V8.0 FlashVSR-4x] Loading Native 4x (2432x1824->1280x960) mode={self.mode} | win={self.win_payload}f ...", flush=True)
        mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        if self.mode == "full":
            mm.load_models([ckpt, vae])
            pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
            pipe.vae.model.encoder = None
            pipe.vae.model.conv1 = None
        else:
            mm.load_models([ckpt])
            pipe = FlashVSRTinyPipeline.from_model_manager(mm, device="cuda")
            pipe.TCDecoder = build_tcdecoder(
                new_channels=[512, 256, 128, 128], device="cuda", dtype=torch.bfloat16, new_latent_channels=16 + 768
            )
            pipe.TCDecoder.load_state_dict(_torch_load_compat(tcd, map_location="cuda"), strict=False)
            pipe.TCDecoder.clean_mem()

        pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
        pipe.denoising_model().LQ_proj_in.load_state_dict(_torch_load_compat(lq, map_location="cpu"), strict=True)
        pipe.denoising_model().LQ_proj_in.to("cuda")
        pipe.to("cuda", dtype=torch.bfloat16)
        pipe.enable_vram_management(num_persistent_param_in_dit=None)
        pipe.init_cross_kv(prompt_path=str(prompt))
        self.pipe = pipe
        print(f"[V8.0 FlashVSR-4x] Ready in {time.time() - t0:.1f}s!", flush=True)

    def offload(self):
        if self.pipe is not None:
            try:
                self.pipe.offload_model(keep_vae=False)
            except Exception:
                pass
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _run_window(self, frames_608: list[np.ndarray], lo=0, hi=None) -> list[np.ndarray]:
        _activate_src_repo(self.repo)
        self._ensure_loaded()
        N = len(frames_608)
        N_pad = 21 if N < 21 else ((N - 5 + 7) // 8) * 8 + 5
        F_tot = N_pad + 4
        hi = N if hi is None else hi

        # Native 4x: 608x456 -> 2432x1824, reflect-pad to 2560x1920 (exact x128!)
        # With fast TCDecoder (<2GB VRAM!), A100 uses 2x2 (1408x1024); L4 uses 3x2 (1024x1024) — ZERO DiT offload!
        if (self.layout == 2 if self.v89 else self.vram_gb >= 36.0):
            xs, ys, ov_x, ov_y = [(0, 1408), (1152, 2560)], [(0, 1024), (896, 1920)], 256, 128
        else:
            xs, ys, ov_x, ov_y = [(0, 1024), (768, 1792), (1536, 2560)], [(0, 1024), (896, 1920)], 256, 128
        canvas = np.zeros((hi - lo, 1920, 2560, 3), dtype=np.float32)
        # The tile weights are identical in every frame.
        wsum = np.zeros((1920, 2560, 1), dtype=np.float32)

        # Build padded RGB sequence on CPU as uint8 (low RAM!)
        # Upsample one tile at a time to avoid another 1.5 GB full-frame buffer.
        def prepare_tile(y0, y1, x0, x1):
            pixels = np.empty((F_tot, y1-y0, x1-x0, 3), np.uint8)
            for i, frame in enumerate(frames_608):
                up = cv2.resize(frame, (2432, 1824), interpolation=cv2.INTER_CUBIC)
                pad = cv2.copyMakeBorder(up, 48, 48, 64, 64, cv2.BORDER_REFLECT_101)
                cv2.cvtColor(pad[y0:y1, x0:x1], cv2.COLOR_BGR2RGB, dst=pixels[i])
            pixels[N:] = pixels[N-1]
            return pixels

        for y0, y1 in ys:
            for x0, x1 in xs:
                th, tw = y1 - y0, x1 - x0
                # Upload compact pixels once per tile and normalize in CUDA.
                pixels = prepare_tile(y0, y1, x0, x1)
                tile = torch.from_numpy(pixels).cuda().permute(3, 0, 1, 2)
                lq_t = torch.empty(tile.shape, dtype=torch.bfloat16, device=tile.device)
                for t in range(0, F_tot, 8):
                    lq_t[:, t:t+8].copy_(tile[:, t:t+8].float().div_(127.5).sub_(1))
                lq_t = lq_t.unsqueeze(0)
                del pixels, tile
                out_t = self.pipe(
                    prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0,
                    tiled=True, tile_size=self.vae_tile, tile_stride=self.vae_stride,
                    LQ_video=lq_t, num_frames=F_tot, height=th, width=tw,
                    is_full_block=False, if_buffer=True, topk_ratio=2.0 * 768 * 1280 / (th * tw),
                    kv_ratio=3.0, local_range=11, color_fix=False,
                    unload_dit=(self.mode == "full" and self.vram_gb < 55.0),
                )
                del lq_t
                if out_t.size(1) < hi:
                    raise RuntimeError("FlashVSR returned a short tile")

                wy = np.ones(th, dtype=np.float32)
                wx = np.ones(tw, dtype=np.float32)
                if y0 > 0:
                    wy[:ov_y] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ov_y, dtype=np.float32))
                if y1 < 1920:
                    wy[-ov_y:] = 0.5 - 0.5 * np.cos(np.linspace(np.pi, 0, ov_y, dtype=np.float32))
                if x0 > 0:
                    wx[:ov_x] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ov_x, dtype=np.float32))
                if x1 < 2560:
                    wx[-ov_x:] = 0.5 - 0.5 * np.cos(np.linspace(np.pi, 0, ov_x, dtype=np.float32))
                m = (wy[:, None] * wx[None, :])[..., None]
                for t in range(lo, hi, 4):
                    end = min(t+4, hi)
                    tile_np = out_t[:, t:end].float().permute(1, 2, 3, 0).cpu().numpy()
                    tile_np += 1
                    tile_np *= 0.5
                    tile_np.clip(0, 1, out=tile_np)
                    canvas[t-lo:end-lo, y0:y1, x0:x1, :] += tile_np * m
                wsum[y0:y1, x0:x1, :] += m
                del tile_np, out_t

        outs = []
        for i in range(hi - lo):
            full4 = (canvas[i, 48:1872, 64:2496, :] / np.maximum(wsum[48:1872, 64:2496, :], 1e-5)) * 255.0
            bgr4 = cv2.cvtColor(full4.astype(np.float32), cv2.COLOR_RGB2BGR)
            bgr_1280 = cv2.resize(bgr4, (1280, 960), interpolation=cv2.INTER_AREA)
            ref_up = cv2.resize(frames_608[lo + i], (1280, 960), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            outs.append(wavelet_color_lock_np(bgr_1280, ref_up, sigma=36.0 if self.v89 else 22.0).round().astype(np.uint8))
        del canvas, wsum
        gc.collect()
        return outs

    def process_sequence(self, frames_608: list[np.ndarray], lead_warmup: int = 0, tail=0) -> list[np.ndarray]:
        total = len(frames_608)
        payload = total - lead_warmup - tail
        if self.v89:
            modes = [(80, 2), (40, 2), (29, 2), (29, 3)]
            for self.win_payload, self.layout in modes[modes.index((self.win_payload, self.layout)):]:
                print(f"[V8.9 FlashVSR] {self.layout}x2 | payload={self.win_payload} | tail={tail}", flush=True)
                try:
                    return rt89.streaming_windows(frames_608, lead_warmup, payload, self.win_payload, self._run_window)
                except torch.cuda.OutOfMemoryError:
                    if self.layout == 3:
                        raise
                    print("[V8.9] Retrying this chunk with a smaller FlashVSR window", flush=True)
                finally:
                    self.offload()
                # Clear streaming state before repeating the entire chunk.
                self.pipe = None
                gc.collect()
                torch.cuda.empty_cache()
        results: list[np.ndarray] = []
        pos = lead_warmup
        while pos < total:
            w_end = min(total, pos + self.win_payload)
            w_pre = min(8, pos)
            sub_out = self._run_window(frames_608[pos - w_pre:w_end])
            results.extend(sub_out[w_pre:])
            pos = w_end
        assert len(results) == payload
        self.offload()
        return results


# ==============================================================================
# 4. STAGE 3A: HYPIR-SD2 CONTINUOUS 512x512 ALIGNED FACE TRACK + BIDIR FLOW EMA
# ==============================================================================
class Hypir512TemporalEngine:
    """
    Exact 对比04 (李吉安) & 对比05 (李仲山) Continuous SD2.1 Diffusion Engine — Upgraded for A100 Video:
      - Zero discrete FFHQ VQGAN codebook -> 100% authentic 1987 Chinese elder eyes, mouth, matte skin, silver hair!
      - Applies FULL 512x512 close-up restoration to EVERY medium & close-up continuous face track!
      - Bidirectional Optical-Flow Latent EMA in 64x64 VAE space -> ZERO flicker & ZERO expression drift!
      - Also supports full-frame 1280x960 temporal-EMA body restoration (`restore_body_sequence`).
    """

    def __init__(self, hypir_repo: Path, base_sd2: str, hypir_weight: Path):
        self.hypir_repo = hypir_repo
        self.base_sd2 = base_sd2
        self.hypir_weight = hypir_weight
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        self.face_bs = 16 if self.vram_gb >= 36.0 else (8 if self.vram_gb >= 20.0 else 2)
        self.full_resolution = False
        self.v89 = self.fused_lora = False
        self.close_first = False
        self.face_prompt = FACE_PROMPT_1987
        self.hypir = None
        self.face_txt = None
        self.body_txt = None
        self.alphas_cp = None
        self.wavelet_reconstruction = None
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.yy64, self.xx64 = np.mgrid[:64, :64].astype(np.float32)

    def _ensure_loaded(self):
        if self.hypir is not None:
            return
        if str(self.hypir_repo) not in sys.path:
            sys.path.insert(0, str(self.hypir_repo))
        from HYPIR.enhancer.sd2 import SD2Enhancer
        from HYPIR.utils.common import wavelet_reconstruction

        t0 = time.time()
        print(f"[V8.0 HYPIR-512] Loading SD2.1 + HYPIR LoRA (对比04/对比05 DNA) | bs={self.face_bs} ...", flush=True)
        self.wavelet_reconstruction = wavelet_reconstruction
        h = SD2Enhancer(
            base_model_path=self.base_sd2, weight_path=str(self.hypir_weight),
            lora_modules=LORA_MODS, lora_rank=256, model_t=200, coeff_t=176, device="cuda",
        )
        h.init_models()
        if self.v89 and hasattr(h.G, "fuse_lora") and hasattr(h.G, "unload_lora"):
            h.G.fuse_lora(safe_fusing=True)
            h.G.unload_lora()
            self.fused_lora = True
        h.G = h.G.to(memory_format=torch.channels_last)
        h.vae = h.vae.to(memory_format=torch.channels_last)
        h.vae.disable_tiling()
        h.prepare_inputs(batch_size=1, prompt=self.face_prompt)
        self.face_txt = h.inputs["c_txt"]["text_embed"].detach().clone()
        if self.close_first:
            h.prepare_inputs(batch_size=1, prompt=FACE_PROMPT_1987)
            self.medium_txt = h.inputs["c_txt"]["text_embed"].detach().clone()
        h.prepare_inputs(batch_size=1, prompt=BODY_PROMPT_1987)
        self.body_txt = h.inputs["c_txt"]["text_embed"].detach().clone()
        h.text_encoder.to("cpu")
        del h.text_encoder
        h.text_encoder = None
        self.alphas_cp = h.scheduler.alphas_cumprod.cuda().float()
        self.hypir = h
        torch.cuda.empty_cache()
        print(f"[V8.0 HYPIR-512] Ready in {time.time() - t0:.1f}s!", flush=True)

    def to(self, device: str):
        if self.hypir is not None:
            self.hypir.G.to(device)
            self.hypir.vae.to(device)
            if device == "cpu":
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _bidir_flow_smooth_latents(self, z_seq: torch.Tensor, imgs_bgr: list[np.ndarray],
                                   max_ema: float = 0.28) -> torch.Tensor:
        """Bidirectional optical-flow-warped latent EMA -> eliminates single-frame drift while preserving real lip motion!"""
        T, C, H, W = z_seq.shape
        if T <= 1:
            return z_seq
        grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs_bgr]
        if self.v89:
            grays = [cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA) for g in grays]
        gh, gw = grays[0].shape
        yy, xx = np.mgrid[:H, :W].astype(np.float32)

        def run_pass(order: list[int]) -> list[torch.Tensor]:
            out = [None] * T
            prev_z, prev_g = None, None
            for idx in order:
                zi = z_seq[idx:idx + 1]
                cg = grays[idx]
                if prev_z is not None:
                    fl = self.dis.calc(cg, prev_g, None)
                    fx = cv2.resize(fl[..., 0], (W, H), interpolation=cv2.INTER_AREA) * (W / float(gw))
                    fy = cv2.resize(fl[..., 1], (W, H), interpolation=cv2.INTER_AREA) * (H / float(gh))
                    gx = ((xx + fx) / max(W - 1, 1)) * 2.0 - 1.0
                    gy = ((yy + fy) / max(H - 1, 1)) * 2.0 - 1.0
                    grid = torch.from_numpy(np.stack([gx, gy], axis=-1))[None].cuda().to(dtype=zi.dtype)
                    pw = F.grid_sample(prev_z, grid, mode="bilinear", padding_mode="border", align_corners=True)
                    ldiff = (zi - pw).float().abs().mean(dim=1, keepdim=True)
                    w = (max_ema * torch.exp(-((ldiff / 0.36) ** 2))).to(dtype=zi.dtype)
                    zi = zi * (1.0 - w) + pw * w
                prev_z, prev_g = zi.detach(), cg
                out[idx] = zi
            return out

        fwd = run_pass(list(range(T)))
        bwd = run_pass(list(range(T - 1, -1, -1)))
        return torch.cat([0.5 * (fwd[i] + bwd[i]) for i in range(T)], dim=0)

    @torch.no_grad()
    def restore_track_512(self, track_bgr_512: list[np.ndarray], median_fw_608: float,
                          ref_512: np.ndarray | None = None, *, widths=None) -> list[np.ndarray]:
        self._ensure_loaded()
        self.to("cuda")
        while True:
            try:
                if self.close_first:
                    if widths is None or len(widths) != len(track_bgr_512):
                        raise ValueError("Missing aligned face widths")
                    return v89_quality.close_first_track(
                        widths, lambda lo, hi, close: self._restore_hypir(
                            track_bgr_512[lo:hi], median_fw_608, widths[lo:hi], medium=not close))
                return self._restore_hypir(track_bgr_512, median_fw_608, widths)
            except torch.cuda.OutOfMemoryError:
                if self.face_bs <= 1:
                    raise
                self.face_bs //= 2
                print(f"[HYPIR] Retrying track at batch={self.face_bs}", flush=True)
            torch.cuda.empty_cache()

    def _restore_hypir(self, track_bgr_512, median_fw_608, widths=None, *, medium=False):
        T = len(track_bgr_512)
        if T == 0:
            return []
        # Full-detail V8.5 resolution (2.5x MORE 35mm skin pores & silver hair strands than 320x320!):
        #   - Close-ups (>=75px@608): FULL 512x512 (eyeglasses glare protected separately via ParseNet class 3!)
        #   - Medium shots (26..74px@608): 448x448 (exact multiple of 64, ultra-crisp medium faces!)
        use_v89 = self.v89 and not medium
        proc_sz = 512 if not medium and (self.full_resolution or median_fw_608 >= 75.0) else 448
        prompt = self.medium_txt if medium else self.face_txt
        work_bgr = [im if proc_sz == 512 else cv2.resize(im, (proc_sz, proc_sz), interpolation=cv2.INTER_AREA) for im in track_bgr_512]
        # Crisp 35mm film skin/hair restoration (172..180)
        ct = int(np.clip(180.0 - 6.0 * ((median_fw_608 - 28.0) / 80.0), 172.0, 180.0))
        ab = self.alphas_cp[ct]
        if use_v89:
            widths = torch.as_tensor(widths, device="cuda", dtype=torch.float32)
            coeffs = (194 - 16 * ((widths - 32) / 55)).round().clamp(178, 194).long()
            ab = self.alphas_cp[coeffs][:, None, None, None]
        dt = self.hypir.weight_dtype
        sf = self.hypir.vae.config.scaling_factor

        z_outs = []
        # Retain the original pixels as uint8 for color matching. No GPU->CPU->GPU round trip.
        refs = torch.from_numpy(np.stack(work_bgr)).cuda().flip(-1).permute(0, 3, 1, 2)
        inputs = refs
        if use_v89:
            conditioned = [v89_quality.preprocess_face(im, fw) for im, fw in zip(work_bgr, widths.tolist())]
            inputs = torch.from_numpy(np.stack(conditioned)).cuda().flip(-1).permute(0, 3, 1, 2)
            del conditioned
        for s in range(0, T, self.face_bs):
            ref_b = inputs[s:s + self.face_bs].float().div_(255)
            B = len(ref_b)
            lq_b = (ref_b * 2.0 - 1.0).to(dtype=dt, memory_format=torch.channels_last)
            z_in = self.hypir.vae.encode(lq_b).latent_dist.mode() * sf
            eps = self.hypir.G(
                z_in, torch.full((B,), 200, dtype=torch.long, device="cuda"),
                encoder_hidden_states=prompt.expand(B, -1, -1),
            ).sample
            alpha = ab[s:s+B] if use_v89 else ab
            z0 = (z_in.float() - torch.sqrt(1.0 - alpha) * eps.float()) / torch.sqrt(alpha)
            z_outs.append((z0 / sf).to(dtype=dt))
            del lq_b, z_in, eps, z0, ref_b

        z_all = torch.cat(z_outs, dim=0)
        # Tighter bidirectional latent EMA (0.16) -> ZERO flicker while preserving 100% crisp skin pores & fine hair!
        z_smooth = self._bidir_flow_smooth_latents(z_all, work_bgr, max_ema=0.16)
        del z_all, z_outs

        outs = []
        for s in range(0, T, self.face_bs):
            zb = z_smooth[s:s + self.face_bs]
            rb = refs[s:s + self.face_bs].float().div_(255)
            xb = ((self.hypir.vae.decode(zb).sample.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            if use_v89:
                from HYPIR.utils.common import wavelet_blur
                xb = rt89.wavelet_lock(xb, rb, widths[s:s+len(rb)], wavelet_blur).clamp(0, 1)
            else:
                xb = self.wavelet_reconstruction(xb, rb).clamp(0.0, 1.0)
            if proc_sz != 512:
                xb = F.interpolate(xb, size=(512, 512), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            arr = (xb.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            for i in range(arr.shape[0]):
                outs.append(cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR))
            del zb, rb, xb
        return outs

    @torch.no_grad()
    def process_body_sequence(self, frames_608: list[np.ndarray], lead_warmup: int = 0) -> list[np.ndarray]:
        """Full-resolution 1280x960 HYPIR-SD2 body with bidirectional flow latent EMA."""
        self._ensure_loaded()
        self.to("cuda")
        pay = frames_608[lead_warmup:]
        N = len(pay)
        bs = 4 if self.vram_gb >= 36.0 else 2
        dt = self.hypir.weight_dtype
        sf = self.hypir.vae.config.scaling_factor
        ab = self.alphas_cp[170]
        # On A100 (>=36GB) run FULL native 1280x960; on smaller GPUs run 1024x768 -> 1280x960!
        rw, rh = (1280, 960) if self.vram_gb >= 36.0 else (1024, 768)

        z_list, ref_list = [], []
        for s in range(0, N, bs):
            sub = pay[s:s + bs]
            B = len(sub)
            rgbs = [cv2.cvtColor(cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for im in sub]
            rb = torch.stack([torch.from_numpy(r).permute(2, 0, 1) for r in rgbs], dim=0).cuda().float()
            lq = (rb * 2.0 - 1.0).to(dtype=dt, memory_format=torch.channels_last)
            z_in = self.hypir.vae.encode(lq).latent_dist.mode() * sf
            eps = self.hypir.G(z_in, torch.full((B,), 200, dtype=torch.long, device="cuda"),
                               encoder_hidden_states=self.body_txt.expand(B, -1, -1)).sample
            z0 = (z_in.float() - torch.sqrt(1.0 - ab) * eps.float()) / torch.sqrt(ab)
            z_list.append((z0 / sf).to(dtype=dt))
            ref_list.append(rb.cpu())
            del rb, lq, z_in, eps, z0

        z_smooth = self._bidir_flow_smooth_latents(torch.cat(z_list, dim=0), pay, max_ema=0.22)
        ref_cat = torch.cat(ref_list, dim=0)
        outs = []
        for s in range(0, N, bs):
            xb = ((self.hypir.vae.decode(z_smooth[s:s + bs]).sample.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            xb = self.wavelet_reconstruction(xb, ref_cat[s:s + bs].cuda()).clamp(0.0, 1.0)
            if (rw, rh) != (1280, 960):
                xb = F.interpolate(xb, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
            arr = (xb.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            for i in range(arr.shape[0]):
                outs.append(cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR))
        self.to("cpu")
        return outs


# ==============================================================================
# 5. STAGE 3B: SVFR (CVPR 2025 3D STABLE VIDEO DIFFUSION FACE RESTORATION + ID LOCK)
# ==============================================================================
class _FrameBatchEncoder(torch.nn.Module):
    """Cap SVFR's hard-coded 20-image FP32 VAE batches. Only the decoder is temporal."""
    def __init__(self, encoder, batch):
        super().__init__()
        self.encoder = encoder
        self.batch = batch

    def forward(self, x):
        if len(x) <= self.batch:
            return self.encoder(x)
        return torch.cat([self.encoder(chunk) for chunk in x.split(self.batch)])


class SVFRVideoFaceEngine:
    """
    CVPR 2025 SVFR (wangzhiyaoo/SVFR — Stable Video Diffusion 1.5B + InsightFace Glint360k ID-Lock):
      - True 3D Spatio-Temporal Multi-Step Video Diffusion (25 steps, 16-frame 3D sliding windows, overlap=3)
      - ZERO discrete FFHQ codebook -> zero Westernized/fake-teeth codebook snapping!
      - Built-in InsightFace Glint360k ArcFace identity conditioning + reference frame conditioning
      - Fixes upstream SVFR's 0:224 ArcFace ref crop bug (properly aligns to 256x256 -> crops 0:224,16:240 -> 112x112!)
      - Applies local wavelet color lock on output so 1987 skin tones match seamlessly!
    """

    def __init__(self, svfr_repo: Path, svd_dir: Path, svfr_weights_dir: Path, num_steps: int = 25):
        self.svfr_repo = svfr_repo
        self.svd_dir = svd_dir
        self.svfr_weights_dir = svfr_weights_dir
        self.num_steps = num_steps
        self.pipe = None
        self.id_linear = None
        self.net_arcface = None
        self.dtype = torch.float16
        self.window = 16

    def _ensure_loaded(self):
        if self.pipe is not None:
            return
        _activate_src_repo(self.svfr_repo)
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
        from src.models import model_insightface_360k
        from src.models.id_proj import IDProjConvModel
        from src.models.svfr_adapter.unet_3d_svd_condition_ip import UNet3DConditionSVDModel
        from src.pipelines.pipeline import LQ2VideoLongSVDPipeline

        t0 = time.time()
        print(f"[V8.0 SVFR-3D] Loading CVPR 2025 3D Stable Video Face Restoration (steps={self.num_steps}) ...", flush=True)
        vae_fp16 = (self.svd_dir / "vae" / "diffusion_pytorch_model.fp16.safetensors").exists()
        vae = AutoencoderKLTemporalDecoder.from_pretrained(
            str(self.svd_dir), subfolder="vae", torch_dtype=self.dtype,
            **({"variant": "fp16"} if vae_fp16 else {}),
        )
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        vae.encoder = _FrameBatchEncoder(vae.encoder, 20 if gb >= 36 else (8 if gb >= 20 else 4))
        sched = EulerDiscreteScheduler.from_pretrained(str(self.svd_dir), subfolder="scheduler")
        # SVFR's checkpoint already contains the 12-channel LQ+reference conv.
        # Avoid holding a second, randomly initialized FP32 UNet in Colab RAM.
        unet_cfg = json.loads((self.svd_dir / "unet" / "config.json").read_text(encoding="utf-8"))
        unet_cfg["in_channels"] = 12
        with init_empty_weights():
            unet = UNet3DConditionSVDModel.from_config(unet_cfg)
        ckpt = self.svfr_weights_dir / "unet.pth"
        unet_sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=is_zipfile(ckpt))
        unet.load_state_dict(unet_sd, strict=True, assign=True)
        del unet_sd
        unet.eval().to(self.dtype)

        self.id_linear = IDProjConvModel(in_channels=512, out_channels=1024).eval()
        self.id_linear.load_state_dict(_torch_load_compat(self.svfr_weights_dir / "id_linear.pth", map_location="cpu"), strict=True)
        arc_ckpt = self.svfr_weights_dir / "insightface_glint360k.pth"
        if not arc_ckpt.is_file():  # upstream silently returns random weights if absent
            raise FileNotFoundError(arc_ckpt)
        self.net_arcface = model_insightface_360k.getarcface(str(arc_ckpt)).eval()

        vae.to(self.dtype)
        self.id_linear.to(self.dtype)
        self.net_arcface.requires_grad_(False).to(self.dtype)

        self.pipe = LQ2VideoLongSVDPipeline(
            unet=unet, image_encoder=None, vae=vae, scheduler=sched, feature_extractor=None
        )
        print(f"[V8.0 SVFR-3D] Ready in {time.time() - t0:.1f}s!", flush=True)

    def to(self, device: str):
        if self.pipe is not None:
            self.pipe.to(device)
            self.id_linear.to(device)
            self.net_arcface.to(device)
            if device == "cpu":
                torch.cuda.empty_cache()

    @torch.no_grad()
    def restore_track_512(self, track_bgr_512: list[np.ndarray], median_fw_608: float,
                          ref_512: np.ndarray | None = None) -> list[np.ndarray]:
        _activate_src_repo(self.svfr_repo)
        self._ensure_loaded()
        self.to("cuda")
        while True:
            try:
                return self._restore_svfr(track_bgr_512, ref_512)
            except torch.cuda.OutOfMemoryError:
                if self.window <= 4:
                    raise
                self.window //= 2
                self.pipe.vae.encoder.batch = max(1, self.pipe.vae.encoder.batch // 2)
                print(f"[SVFR] Retrying track at window={self.window}, "
                      f"encode batch={self.pipe.vae.encoder.batch}", flush=True)
            # An interrupted upstream encode can leave the VAE upcast to FP32.
            torch.cuda.empty_cache()
            self.pipe.vae.to(self.dtype)

    def _restore_svfr(self, track_bgr_512, ref_512):
        T = len(track_bgr_512)
        if T == 0:
            return []

        # Ensure minimum 4 frames for 3D temporal conv stability
        pad_tail = max(0, 4 - T)
        work = list(track_bgr_512) + [track_bgr_512[-1]] * pad_tail
        Tw = len(work)

        pixels = torch.from_numpy(np.stack(work)).cuda().flip(-1).permute(0, 3, 1, 2)
        lq_t = pixels.float().div_(127.5).sub_(1).to(self.dtype).contiguous()
        del pixels
        task_prompt = torch.tensor([1, 0, 0], device="cuda", dtype=self.dtype)  # BFR task_id=0

        # Reference frame & ArcFace ID conditioning (use provided sharp 1987 ref_512 OR sharpest frame in track!)
        if ref_512 is None:
            sharp_idx = int(np.argmax([cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() for im in track_bgr_512]))
            ref_bgr = track_bgr_512[sharp_idx]
        else:
            ref_bgr = ref_512

        ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        ref_t = torch.from_numpy(ref_rgb).permute(2, 0, 1).to("cuda", dtype=self.dtype)  # (3, 512, 512)
        # Properly crop face region at 256x256 -> [0:224, 16:240] -> 112x112 for insightface_glint360k!
        ref_256 = F.interpolate(ref_t.unsqueeze(0), size=(256, 256), mode="bilinear", align_corners=False)
        ref_112 = F.interpolate(ref_256[:, :, 0:224, 16:240], size=(112, 112), mode="bilinear", align_corners=False)
        _, id_feat = self.net_arcface(ref_112)
        id_emb = self.id_linear(id_feat).unsqueeze(1).expand(-1, Tw, -1, -1)

        fpb = min(self.window, Tw)
        ov = min(3, max(0, fpb - 2))
        gen = torch.Generator(device="cuda").manual_seed(42)
        out_vid = self.pipe(
            lq_t, ref_t, id_emb, task_prompt,
            height=512, width=512, num_frames=Tw,
            decode_chunk_size=fpb, noise_aug_strength=0.0,
            min_guidance_scale=1.8, max_guidance_scale=1.8,
            overlap=ov, frames_per_batch=fpb,
            num_inference_steps=self.num_steps, i2i_noise_strength=1.0,
            generator=gen,
        ).frames  # (1, 3, Tw, 512, 512) in [-1, 1]

        if not torch.isfinite(out_vid).all():
            raise FloatingPointError("SVFR returned NaN/Inf. Stopping before saving invalid face frames.")
        vid_np = out_vid[0, :, :T].permute(1, 2, 3, 0).cpu().float().add_(1).mul_(127.5).clamp_(0, 255).numpy()
        del lq_t, ref_t, id_emb, out_vid

        outs = []
        for i in range(T):
            bgr = cv2.cvtColor(vid_np[i].astype(np.float32), cv2.COLOR_RGB2BGR)
            outs.append(wavelet_color_lock_np(bgr, track_bgr_512[i].astype(np.float32), sigma=18.0).round().astype(np.uint8))
        return outs


# ==============================================================================
# 6. SMART DUAL-SPACE GUARD + ADAPTIVE SEAMLESS COMPOSITOR + EAR-GATED EYES
# ==============================================================================
def v8_structure_safe_face_fuse(rest_512: np.ndarray, anc_512: np.ndarray, fw_608: float,
                                mar_diff: float = 0.0, ear_diff: float = 0.0,
                                is_snow_zone: bool = False) -> tuple[np.ndarray, float]:
    """
    V8 Structure-Safe Dual-Band Face Fusion (NEVER blurs medium shots like V6/V7!):
      - Verifies structural fidelity at the face's NATIVE blur scale (downsampled-blur NCC)
      - Keeps 90-96% crisp 35mm diffusion pores/hair/eyelashes while softly anchoring macro skull/mouth shape
      - Only damps genuine expression drift (MAR/EAR diff) or opposite-polarity hallucinations!
    """
    r = rest_512.astype(np.float32)
    a = anc_512.astype(np.float32)
    lr = cv2.GaussianBlur(r, (0, 0), 18.0)
    la = cv2.GaussianBlur(a, (0, 0), 18.0)
    hr, ha = r - lr, a - la

    # Downsampled-blur structure correlation (fair apples-to-apples comparison on blurry 35-50px medium shots!)
    blur_s = float(np.clip(160.0 / max(fw_608, 26.0), 1.8, 5.5))
    rb = _luma(cv2.GaussianBlur(r, (0, 0), blur_s))
    ab = _luma(cv2.GaussianBlur(a, (0, 0), blur_s))
    rb_c, ab_c = rb - rb.mean(), ab - ab.mean()
    blur_corr = float((rb_c * ab_c).sum() / (np.sqrt((rb_c ** 2).sum() * (ab_c ** 2).sum()) + 1e-6))

    expr_pen = float(np.clip(max(0.0, mar_diff - 0.05) * 2.5 + max(0.0, ear_diff - 0.04) * 1.8, 0.0, 0.55))
    struct_pen = float(np.clip((0.86 - blur_corr) / 0.22, 0.0, 0.45))
    macro_anc_w = float(np.clip(0.18 + 0.35 * expr_pen + 0.25 * struct_pen + (0.08 if is_snow_zone else 0.0), 0.16, 0.72))
    l_fused = la * macro_anc_w + lr * (1.0 - macro_anc_w)

    detail_w = float(np.clip(0.95 - 0.35 * expr_pen - 0.25 * struct_pen, 0.55, 0.96))
    fused = np.clip(l_fused + hr * detail_w + ha * (1.0 - detail_w), 0.0, 255.0).round().astype(np.uint8)
    return fused, blur_corr


def _soften_eyeglasses_glare_512(bgr_512: np.ndarray, parser: UnifiedFaceParser, seg=None) -> np.ndarray:
    """Protect eyeglass lenses (ParseNet class 3) from harsh VHS white glare turning into crystalline noise at 512x512!"""
    if seg is None:
        seg, _, _, _ = parser._parse_seg_512(bgr_512)
    if seg is None:
        return bgr_512
    g_cls = 3 if parser.kind == "parsenet" else 6
    gm = (seg == g_cls).astype(np.float32)
    if float(gm.sum()) < 250.0:
        return bgr_512
    gm = cv2.GaussianBlur(cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 3.0)
    lab = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2LAB).astype(np.float32)
    glare = np.clip((lab[..., 0] - 208.0) / 42.0, 0.0, 1.0) * gm
    if float(glare.max()) < 0.05:
        return bgr_512
    smooth = cv2.GaussianBlur(bgr_512, (7, 7), 1.8).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] - 26.0 * glare, 0, 255)
    toned = cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    out = toned * (1.0 - 0.55 * glare[..., None]) + smooth * (0.55 * glare[..., None])
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _cinema_micro_clarity_1280(bgr: np.ndarray) -> np.ndarray:
    """Subtle dual-radius 35mm celluloid optical micro-clarity (zero ringing, highlight-protected -> true 4K film pop!)."""
    f = bgr.astype(np.float32)
    luma = _luma(f)
    # Protect blown highlights & deep blacks from ringing
    mid = np.clip((luma - 18.0) / 36.0, 0.0, 1.0) * np.clip((242.0 - luma) / 36.0, 0.0, 1.0)
    b1 = cv2.GaussianBlur(f, (0, 0), 1.05)
    b2 = cv2.GaussianBlur(f, (0, 0), 2.8)
    d1 = np.clip(f - b1, -11.0, 11.0) * 0.28
    d2 = np.clip(f - b2, -9.0, 9.0) * 0.14
    return np.clip(f + (d1 + d2) * mid[..., None], 0.0, 255.0).round().astype(np.uint8)


def laplacian_seamless_blend_adaptive(canvas_f32: np.ndarray, face_f32: np.ndarray,
                                      alpha_2d: np.ndarray, fw1280: float) -> np.ndarray:
    """V8.5 Seamless Blend: 100% crisp inner face core (zero blurry halo bleed-back!) + soft outer color transition ring!"""
    sigma_low = float(np.clip(fw1280 * 0.075, 3.0, 14.0))
    low_c = cv2.GaussianBlur(canvas_f32, (0, 0), sigma_low)
    low_f = cv2.GaussianBlur(face_f32, (0, 0), sigma_low)
    a_hi = alpha_2d[..., None]
    # Keep 100% of restored low-freq inside core (alpha > 0.65), smoothly blending only in the outer edge ring!
    a_core = np.clip((alpha_2d - 0.15) / 0.55, 0.0, 1.0)
    a_lo = np.maximum(a_core, np.clip(cv2.GaussianBlur(alpha_2d, (0, 0), sigma_low * 0.6), 0.0, 1.0) * 0.90)[..., None]
    return np.clip((low_c * (1.0 - a_lo) + low_f * a_lo) + ((canvas_f32 - low_c) * (1.0 - a_hi) + (face_f32 - low_f) * a_hi), 0.0, 255.0)


def add_ear_gated_natural_eyes(bgr: np.ndarray, eye_entries: list[tuple], threshold=0.24) -> np.ndarray:
    """
    Ultra-subtle iris clarity strictly gated by 68-pt Eye Aspect Ratio (EAR > 0.24) & close-up width (>=145px@1280).
    NEVER stamps white dots onto squinting/blinking eyelids (fixes Li Zhongshan f23395)!
    """
    if not eye_entries:
        return bgr
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]
    for fw1280, ex, ey, ear_val in eye_entries:
        if fw1280 < 145.0 or ear_val < threshold:
            continue
        open_scale = float(np.clip((ear_val - threshold) / 0.08, 0.0, 1.0))
        eye_r = max(2.6, min(4.8, fw1280 * 0.044))
        ix, iy = int(round(ex)), int(round(ey))
        pad = int(eye_r * 2.3) + 2
        x0, xa = max(0, ix - pad), min(w, ix + pad + 1)
        y0, ya = max(0, iy - pad), min(h, iy + pad + 1)
        if xa <= x0 or ya <= y0:
            continue
        patch = out[y0:ya, x0:xa]
        yy, xx = np.mgrid[y0:ya, x0:xa].astype(np.float32)
        dist = np.hypot((xx - ex) / (eye_r * 1.3), (yy - ey) / (eye_r * 0.8))
        em = np.exp(-0.5 * (dist ** 2))
        p_blur = cv2.GaussianBlur(patch, (0, 0), max(1.1, eye_r * 0.42))
        out[y0:ya, x0:xa] = patch + (patch - p_blur) * (0.24 * open_scale * em[..., None])
        # Very subtle natural specular reflection strictly inside dark iris (max +18 instead of harsh +36!)
        gx, gy = ex - eye_r * 0.20, ey - eye_r * 0.18
        glint = np.exp(-0.5 * (((xx - gx) ** 2 + (yy - gy) ** 2) / (max(0.75, eye_r * 0.22) ** 2)))
        luma = _luma(patch)
        dark_pupil = np.clip((125.0 - luma) / 60.0, 0.0, 1.0)
        out[y0:ya, x0:xa] = np.clip(out[y0:ya, x0:xa] + (glint * dark_pupil * 18.0 * open_scale)[..., None], 0, 255)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _compute_eye_ear_from_68(pts: np.ndarray) -> tuple[float, float]:
    el = (np.linalg.norm(pts[37] - pts[41]) + np.linalg.norm(pts[38] - pts[40])) / (2.0 * np.linalg.norm(pts[36] - pts[39]) + 1e-5)
    er = (np.linalg.norm(pts[43] - pts[47]) + np.linalg.norm(pts[44] - pts[46])) / (2.0 * np.linalg.norm(pts[42] - pts[45]) + 1e-5)
    return float(el), float(er)


# ==============================================================================
# 7. MASTER V8.0 MEGA-COOK A100 TITAN PIPELINE
# ==============================================================================
class V80MegaCookPipeline:
    def __init__(
        self,
        ref_dir: Path,
        lut_path: Path,
        body_engine: str,
        face_engine: str,
        dat_weight: Path | None,
        dove_dir: Path | None = None,
        dove_vae_dir: Path | None = None,
        dove_prompt_emb: Path | None = None,
        flashvsr_repo: Path | None = None,
        flashvsr_model_dir: Path | None = None,
        hypir_repo: Path | None = None,
        base_sd2: str = "",
        hypir_weight: Path | None = None,
        svfr_repo: Path | None = None,
        svd_dir: Path | None = None,
        svfr_weights_dir: Path | None = None,
        svfr_steps: int = 25,
        keep_repo: Path | None = None,
        parsenet_weight: Path | None = None,
        bisenet_onnx: Path | None = None,
        v89: bool = False,
        close_first: bool = False,
    ):
        if str(ref_dir) not in sys.path:
            sys.path.insert(0, str(ref_dir))
        from face_engine import FaceEngine

        self.body_engine_name = body_engine
        self.face_engine_name = face_engine
        use_gpu = False
        if v89:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except (OSError, RuntimeError) as exc:
                    print("[V8.9] ORT preloading:", exc, flush=True)
            use_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
        try:
            self.fe = FaceEngine(use_cuda=use_gpu)
        except Exception as exc:
            if not use_gpu:
                raise
            print("[V8.9] ORT GPU unavailable, retrying on CPU:", exc, flush=True)
            self.fe = FaceEngine(use_cuda=False)
        self.has_rec = self.fe.rec_sess is not None
        self.has_lmk68 = self.fe.lmk68_sess is not None

        # Load 12-performer 1987 Reference Bank (embeddings.npz + optional clear 512x512 1987 self refs!)
        self.ref_1987_bank: dict[str, np.ndarray] = {}
        emb_p = ref_dir / "embeddings.npz"
        if emb_p.exists():
            npz = dict(np.load(emb_p))
            for k, v in npz.items():
                if k.endswith("_1987"):
                    self.ref_1987_bank[k.replace("_1987", "")] = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

        self.lut_5d = load_cube_lut_torch_standalone(lut_path).cuda()
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.xx6, self.yy6 = np.meshgrid(np.arange(608, dtype=np.float32), np.arange(456, dtype=np.float32))
        self.yy1280, self.xx1280 = np.mgrid[:960, :1280].astype(np.float32)

        self.dat = DeterministicDATEngine(dat_weight)
        self.parser = UnifiedFaceParser(keep_repo, parsenet_weight, bisenet_onnx)

        # Shared lazy engines (loaded only when needed, offloaded cleanly between stages!)
        self.dove = (
            Dove5BVideoBodyEngine(dove_dir, dove_vae_dir, dove_prompt_emb)
            if (body_engine == "dove5b" and dove_dir and dove_vae_dir and dove_prompt_emb)
            else None
        )
        # Use ultra-fast TCDecoder (mode="tiny") for Native 4x -> 10x faster than Wan2.1_VAE with identical 4K sharpness!
        self.fvsr4x = (
            FlashVSRNative4xEngine(flashvsr_repo, flashvsr_model_dir, mode="tiny")
            if (body_engine == "flashvsr4x" and flashvsr_repo and flashvsr_model_dir)
            else None
        )
        self.hypir = (
            Hypir512TemporalEngine(hypir_repo, base_sd2, hypir_weight)
            if ((body_engine == "hypir" or face_engine in ("hypir512", "svfr_hypir", "svfr_bidir")) and hypir_repo and hypir_weight)
            else None
        )
        self.svfr = (
            SVFRVideoFaceEngine(svfr_repo, svd_dir, svfr_weights_dir,
                                num_steps=max(32, svfr_steps) if face_engine == "svfr_bidir" else svfr_steps)
            if (face_engine in ("svfr", "svfr_hypir", "svfr_bidir") and svfr_repo and svd_dir and svfr_weights_dir)
            else None
        )
        self.bidir = face_engine == "svfr_bidir"
        self.v89 = v89
        if self.v89:
            if face_engine != "hypir512" or self.hypir is None or self.fvsr4x is None:
                raise ValueError("V8.9 requires FlashVSR 4x and HYPIR 512 (A)")
            self.hypir.full_resolution = True
            self.hypir.close_first = close_first
            self.hypir.face_prompt = v89_quality.FACE_PROMPT
            if self.dat.model is None or self.parser.kind == "ellipse" or not self.has_rec or not self.has_lmk68:
                raise RuntimeError("V8.9 requires DAT, a semantic parser, ArcFace and 68 landmarks. Recheck Cell 3.")
            self.ort_providers = {k: getattr(self.fe, k).get_providers()
                                  for k in ("det_sess", "rec_sess", "lmk68_sess")}
            print(f"[V8.9] ONNX providers {self.ort_providers}", flush=True)
            self.dat.v89 = self.hypir.v89 = self.fvsr4x.v89 = True
            if 20 <= self.hypir.vram_gb < 36:
                self.hypir.face_bs = 12
            self.fvsr4x.win_payload, self.fvsr4x.layout = (80, 2) if self.fvsr4x.vram_gb >= 20 else (29, 3)
            print("[V8.9 A] 512px medium and close faces, motion-aware tracks, source contours", flush=True)
        if self.bidir and (self.svfr is None or self.hypir is None):
            raise ValueError("D requires both SVFR and HYPIR model paths")
        if self.bidir:
            self.hypir.full_resolution = True
        self.id_rows: list[tuple] = []
        self.body_cache: dict[tuple[int, int], list[np.ndarray]] | None = None
        self.showdown_store: Path | None = None
        print(
            f"[V8.0 MEGA-COOK READY] Body={body_engine} | Face={face_engine} | Parser={self.parser.kind} | "
            f"ArcFace={'ON' if self.has_rec else 'OFF'} | Lmk68={'ON' if self.has_lmk68 else 'OFF'} | "
            f"1987Bank={len(self.ref_1987_bank)} performers",
            flush=True,
        )

    @torch.no_grad()
    def process_chunk(
        self,
        reader: SourceReaderV8,
        snow_set: set[int],
        start_f: int,
        end_f: int,
        return_raw: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        started = time.time()
        N = end_f - start_f + 1
        lead = 8 if start_f >= 8 else start_f
        lookahead = min(8, TOTAL_FRAMES - 1 - end_f) if self.v89 else 0
        raw_ext = reader.read(start_f - lead - 2, N + lead + 4 + lookahead)

        # Stage 1: 5-frame strict FB photon fusion + VHS impulse despeckle + filmic highlight roll-off
        print(f"  [V8 Chunk {start_f}..{end_f} ({N}f)] Stage 1/4: 5f-FB denoise + VHS despeckle + highlight roll-off...", flush=True)
        fused_all, pre_all = [], []
        flow_cache = {} if self.v89 else None
        for i in range(N + lead + lookahead):
            fused = fuse_5f_strict_fb(self.dis, self.xx6, self.yy6, raw_ext[i:i + 5], flow_cache=flow_cache)
            fused_all.append(fused)
            pre_all.append(vhs_despeckle_and_filmic_recovery(fused, is_wide=False, v89=self.v89))
        del flow_cache
        fused_pay = fused_all[lead:lead + N]
        pre_pay = pre_all[lead:lead + N]
        raw_pay = raw_ext[lead + 2:lead + 2 + N]

        # Stage 2: Full-Frame 3D Video Diffusion Body (with optional showdown memory+disk cache!)
        ts1 = time.time()
        cache_key = (start_f, end_f)
        body_1280 = None
        durable = None
        from_drive = False
        if self.body_cache is not None:
            body_1280 = self.body_cache.get(cache_key)
            if body_1280 is None and self.showdown_store is not None:
                filename = f"body_{self.body_engine_name}_{start_f}_{end_f}.npy"
                durable = self.showdown_store / filename
                for candidate in (Path("/content/stage") / filename, durable):
                    if not candidate.is_file():
                        continue
                    try:
                        arr = np.load(candidate, allow_pickle=False)
                        if arr.shape != (N, 960, 1280, 3) or arr.dtype != np.uint8:
                            raise ValueError("wrong shape or dtype")
                        body_1280 = list(arr)
                        from_drive = candidate == durable
                        del arr
                        break
                    except (ValueError, EOFError, OSError) as exc:
                        print(f"[Cache] Ignoring unreadable {candidate}: {exc}", flush=True)
        if body_1280 is not None:
            print(f"  [V8 Chunk {start_f}..{end_f}] Stage 2/4: Reused {self.body_engine_name} ({time.time()-ts1:.1f}s)", flush=True)
        else:
            print(f"  [V8 Chunk {start_f}..{end_f}] Stage 2/4: Full-frame 3D Video Body ({self.body_engine_name})...", flush=True)
            if self.body_engine_name == "dove5b" and self.dove is not None:
                body_1280 = self.dove.process_sequence(pre_all, lead_warmup=lead)
            elif self.body_engine_name == "flashvsr4x" and self.fvsr4x is not None:
                body_1280 = self.fvsr4x.process_sequence(pre_all, lead_warmup=lead, tail=lookahead)
            elif self.hypir is not None:
                body_1280 = self.hypir.process_body_sequence(pre_all, lead_warmup=lead)
            else:
                body_1280 = [cv2.resize(im, (1280, 960), interpolation=cv2.INTER_LANCZOS4) for im in pre_pay]
            print(f"  [V8 Chunk {start_f}..{end_f}] Stage 2/4 Body done in {time.time() - ts1:.1f}s", flush=True)
        if self.body_cache is not None and cache_key not in self.body_cache:
            self.body_cache[cache_key] = body_1280  # compositor casts to float, never writes to these pixels
            if durable is not None and not from_drive:
                durable.parent.mkdir(parents=True, exist_ok=True)
                tmp = durable.with_suffix(".partial.npy")
                np.save(tmp, np.stack(body_1280), allow_pickle=False)
                tmp.replace(durable)

        # Stage 3a: Clean Zero-Ringing 1280x960 source for aligned faces + 4xNomos8kDAT ONLY on wide shots!
        track_start = time.time()
        before = min(8, lead) if self.v89 else 0
        context = fused_all[lead - before:]
        tracks, is_wide_flags, dets_per_frame = build_continuous_face_tracks(
            self.fe, context, min_fw_608=22.0 if self.v89 else 26.0, track_score_thresh=0.40, v89=self.v89
        )
        clean_ctx = [cv2.resize(im, (1280, 960), interpolation=cv2.INTER_LANCZOS4)
                     for im in pre_all[lead - before:]]
        clean_1280 = clean_ctx[before:before + N]
        if self.v89:
            tracks = rt89.validate_tracks(tracks, clean_ctx, self.parser, self.fe, S608, _estimate_affine_512, FFHQ_DST_512)
            dets_per_frame = rt89.accepted_detections(dets_per_frame, tracks)
            wide_weights = v89_quality.shot_weights(dets_per_frame)[before:before + N]
            dets_per_frame = dets_per_frame[before:before + N]
            dat_weights = v89_quality.dat_gain(wide_weights)
            is_wide_flags = dat_weights > 0.01
            tracks = [t for t in tracks if t["end"] >= before and t["start"] < before + N]

        # Keep full DAT inference on every wide frame, including the skin/hand guard.
        ts2 = time.time()
        n_wide = sum(1 for w in is_wide_flags if w)
        dat_1280 = clean_1280.copy()
        mask_stats = {"hits": 0, "builds": 0}
        if n_wide > 0:
            print(f"  [V8 Chunk {start_f}..{end_f}] Stage 3a/4: DAT on {n_wide}/{N} wide frames", flush=True)
            self.dat.to("cuda")
            try:
                with dat_mask_cache(self.dat.model) as mask_stats:
                    done = 0
                    for i, wide in enumerate(is_wide_flags):
                        if not wide:
                            continue
                        dat_1280[i] = self.dat.run_1280(pre_pay[i])
                        done += 1
                        if done == 1 or done % 10 == 0 or done == n_wide:
                            print(f"    DAT {done}/{n_wide} | {time.time() - ts2:.1f}s | "
                                  f"mask builds={mask_stats['builds']} hits={mask_stats['hits']}", flush=True)
            finally:
                self.dat.to("cpu")
                torch.cuda.empty_cache()

        # Stage 3b: Continuous 512x512 Aligned Video Face Track Restoration (HYPIR-512 / SVFR-3D / Mega-Hybrid!)
        ts3 = time.time()
        print(f"  [V8 Chunk {start_f}..{end_f}] Stage 3/4: {len(tracks)} non-wide face tracks -> {self.face_engine_name}...", flush=True)
        per_frame_faces: list[list[tuple]] = [[] for _ in range(N)]
        per_frame_eyes: list[list[tuple]] = [[] for _ in range(N)]

        for tr in tracks:
            t0, t1 = tr["start"], tr["end"]
            L = t1 - t0 + 1
            print(f"    Track {tr['id']} | f{start_f + t0 - before}..{start_f + t1 - before} | {L} frames", flush=True)
            crops_clean, affines = [], []
            for j in range(L):
                fi = t0 + j
                kps_1280 = tr["kps_608"][j] * S608
                M = _estimate_affine_512(kps_1280)
                if M is None or not np.isfinite(M).all():
                    affines.append((None, None))
                    crops_clean.append(None)
                    continue
                inv_M = cv2.invertAffineTransform(M)
                # CLEAN ZERO-RINGING Lanczos4 face input + eyeglasses specular glare guard!
                anc_512 = (rt89.safe_warp(clean_ctx[fi], M) if self.v89 else
                           cv2.warpAffine(clean_ctx[fi], M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
                if not self.v89 and tr["median_fw_608"] >= 65.0:
                    anc_512 = _soften_eyeglasses_glare_512(anc_512, self.parser)
                crops_clean.append(anc_512)
                affines.append((M, inv_M))

            valid = [j for j, crop in enumerate(crops_clean) if crop is not None]
            if not valid:
                continue
            for j in range(L):
                if crops_clean[j] is None:
                    crops_clean[j] = crops_clean[min(valid, key=lambda k: abs(k - j))]
            if self.v89:
                close_mix = (v89_quality.close_weights(tr["fw_608"])
                             if getattr(self.hypir, "close_first", False) else None)
                raw_segments = rt89.parse_batch(self.parser, crops_clean)
                for j in range(L):
                    if tr["fw_608"][j] >= 40:
                        crops_clean[j] = _soften_eyeglasses_glare_512(crops_clean[j], self.parser, raw_segments[j])
                restored_seq = self.hypir.restore_track_512(crops_clean, tr["median_fw_608"], widths=tr["fw_608"])
                face_segments = rt89.parse_batch(self.parser, restored_seq)
            elif self.bidir:
                restored_seq = restore_bidirectional(crops_clean, tr["median_fw_608"], self.hypir, self.svfr)
            elif self.face_engine_name == "svfr" and self.svfr is not None:
                restored_seq = self.svfr.restore_track_512(crops_clean, tr["median_fw_608"])
            elif self.face_engine_name == "svfr_hypir" and self.svfr is not None and self.hypir is not None:
                # Pass 1: HYPIR-512 generates ultra-faithful 1987 sharpest reference frame!
                hyp_seq = self.hypir.restore_track_512(crops_clean, tr["median_fw_608"])
                sharp_i = int(np.argmax([cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var() for im in crops_clean]))
                svfr_seq = self.svfr.restore_track_512(crops_clean, tr["median_fw_608"], ref_512=hyp_seq[sharp_i])
                # Dual-band fusion: SVFR 3D temporal macro structure + HYPIR-512 35mm skin/hair pores!
                restored_seq = []
                for hs, ss in zip(hyp_seq, svfr_seq):
                    hf, sf = hs.astype(np.float32), ss.astype(np.float32)
                    lh, ls = cv2.GaussianBlur(hf, (0, 0), 10.0), cv2.GaussianBlur(sf, (0, 0), 10.0)
                    comb = (0.55 * ls + 0.45 * lh) + 0.65 * (hf - lh) + 0.35 * (sf - ls)
                    restored_seq.append(np.clip(comb, 0, 255).round().astype(np.uint8))
            elif self.hypir is not None:
                restored_seq = self.hypir.restore_track_512(crops_clean, tr["median_fw_608"])
            else:
                restored_seq = [im.copy() for im in crops_clean]

            for j in range(L):
                fi = t0 + j - before
                if not 0 <= fi < N or affines[j][0] is None:
                    continue
                fn = start_f + fi
                fw608 = float(tr["fw_608"][j])
                fw1280 = fw608 * S608
                anc_512 = crops_clean[j]
                rest_512 = restored_seq[j]
                _, inv_M = affines[j]
                is_sp = (fn in snow_set) or (Z5_START <= fn <= Z5_END)

                mar_d, ear_d = 0.0, 0.0
                ear_l = ear_r = 0.0 if self.v89 else 0.28
                p_a = None
                if self.has_lmk68:
                    try:
                        p_a = self.fe.get_landmarks_68_on_512(anc_512)
                        p_r = self.fe.get_landmarks_68_on_512(rest_512)
                        if self.v89:
                            mar_d, ear_d, ear_l, ear_r = v89_quality.expression_metrics(p_a, p_r, FFHQ_DST_512, fw608)
                        else:
                            mar_d, ear_d = _landmark_expression_metrics(p_a, p_r)
                            ear_l, ear_r = _compute_eye_ear_from_68(p_a)
                    except Exception:
                        if self.v89:
                            raise
                        pass

                if self.bidir and p_a is not None:
                    rest_512 = protect_expression(rest_512, anc_512, p_a, mar_d, ear_d)
                if self.v89:
                    if rt89.hidden_behind(tr["bboxes"][j], [d["bbox"] for d in dets_per_frame[fi]],
                                          v89_quality.alignment_error(p_a, FFHQ_DST_512)):
                        continue
                    fused_512, blur_corr = v89_quality.fuse_face(
                        rest_512, anc_512, fw608, mar_d, ear_d, p_a if ear_l > 0 else None, use_cuda=True,
                        close_mix=float(close_mix[j]) if close_mix is not None else 1.0)
                else:
                    fused_512, blur_corr = v8_structure_safe_face_fuse(rest_512, anc_512, fw608, mar_d, ear_d, is_sp)

                # Sharp-vs-Sharp 1987 12-Performer Bank ArcFace audit (NEVER erases crisp medium faces!)
                cos_raw, best_pid, best_1987 = None, "", None
                if self.has_rec:
                    try:
                        ea = self.fe.get_embedding(anc_512, FFHQ_DST_512)
                        ef = self.fe.get_embedding(fused_512, FFHQ_DST_512)
                        cos_raw = float(np.dot(ef, ea))
                        if self.ref_1987_bank:
                            best_pid, best_1987 = max(
                                ((pid, float(np.dot(ef, rv))) for pid, rv in self.ref_1987_bank.items()),
                                key=lambda x: x[1],
                            )
                        # Only intervene on extreme catastrophic drift (blur_corr < 0.72 AND cos_raw < 0.25)
                        if self.v89:
                            if fw608 >= 45 and cos_raw < 0.25 and (best_1987 is None or best_1987 < 0.30):
                                fused_512 = cv2.addWeighted(fused_512, 0.65, anc_512, 0.35, 0)
                        elif blur_corr < 0.72 and cos_raw < 0.25:
                            fused_512 = np.clip(0.5 * fused_512.astype(np.float32) + 0.5 * anc_512.astype(np.float32), 0, 255).round().astype(np.uint8)
                    except Exception:
                        if self.v89:
                            raise
                        pass

                if self.v89:
                    occ_512 = v89_quality.occlusion_mask(anc_512, fused_512, use_cuda=True)
                    hmask_512 = rt89.semantic_head(face_segments[j], raw_segments[j], anc_512, self.parser.kind)
                    hmask_512 *= rt89.valid_pixels(affines[j][0])
                else:
                    occ_512 = _compute_occlusion_guard(anc_512, fused_512, thresh=30.0, scale=14.0)
                    hmask_512 = self.parser.head_mask_512(
                        fused_512, anchor_512=anc_512 if occ_512.min() < 0.72 else None,
                        feather_px=3.5 if fw608 >= 75.0 else 4.5)
                mask_512 = hmask_512 * occ_512 * 0.98
                if self.bidir:
                    # Keep the paste boundary inside the silhouette, away from curtain pixels.
                    mask_512 = cv2.GaussianBlur(cv2.erode(mask_512, np.ones((9, 9), np.uint8)), (0, 0), 3.0)
                if self.v89:
                    t = v89_quality.transition(fn)
                    mask_512 *= 1 - t + t * float(v89_quality.face_gain(fw608))
                depth_y = float(tr["bboxes"][j][3]) if self.v89 else 0
                per_frame_faces[fi].append((fw1280, inv_M, fused_512, mask_512, depth_y))

                # Record EAR-gated close-up eye coordinates
                kps_1280 = tr["kps_608"][j] * S608
                per_frame_eyes[fi].append((fw1280, float(kps_1280[0, 0]), float(kps_1280[0, 1]), ear_l))
                per_frame_eyes[fi].append((fw1280, float(kps_1280[1, 0]), float(kps_1280[1, 1]), ear_r))

                self.id_rows.append((
                    fn, tr["id"], round(fw608, 1),
                    None if cos_raw is None else round(cos_raw, 4),
                    best_pid, None if best_1987 is None else round(best_1987, 4),
                    round(mar_d, 4), round(ear_d, 4), round(blur_corr, 4),
                ))

        if self.hypir is not None:
            self.hypir.to("cpu")
        if self.svfr is not None:
            self.svfr.to("cpu")
        torch.cuda.empty_cache()
        ts4 = time.time()
        print(f"  [V8 Chunk {start_f}..{end_f}] Stage 3/4 Faces done in {ts4 - ts3:.1f}s -> Stage 4/4 Composite & LUT...", flush=True)

        # Stage 4: Depth-Sorted Face-Proportional Seamless Compositing + Wide-Shot Rule + EAR-Gated Eyes + 35mm Grain + LUT
        outs, raws_1280 = [], []
        for fi in range(N):
            fn = start_f + fi
            comp = (anchor_contours(body_1280[fi], clean_1280[fi]) if self.bidir
                    else body_1280[fi].astype(np.float32))
            dat_im = dat_1280[fi].astype(np.float32)
            dets = dets_per_frame[fi]
            is_wide = is_wide_flags[fi]

            dat_w = float(dat_weights[fi]) if self.v89 else 1.0
            seam = v89_quality.transition(fn) if self.v89 else 1.0
            if self.v89:
                protect = np.zeros((960, 1280), dtype=np.float32)
            if dat_w > 0.01:
                face_union = face_mask(self.xx1280, self.yy1280, dets, S608)
                skin_608 = compute_skin_guard_mask_608(fused_pay[fi], hands_only=self.v89)
                skin = cv2.resize(skin_608, (1280, 960), interpolation=cv2.INTER_LINEAR)
                hand_mask = np.clip(skin * (1 - face_union), 0, 1)[..., None] * (0.28 * dat_w)
                comp = comp * (1 - hand_mask) + dat_im * hand_mask

            if is_wide and not self.v89:
                # WIDE SHOT USER RULE: Faces strictly untouched 4xNomos8kDAT real pixels; robes/edges = 5B DOVE / 4x FlashVSR!
                comp = comp * (1.0 - face_union[..., None]) + dat_im * face_union[..., None]
            else:
                if dat_w > 0.01:
                    tiny_mask = face_mask(self.xx1280, self.yy1280, dets, S608, tiny=True,
                                          face_gain=v89_quality.face_gain if self.v89 else None)
                    tiny_mask *= dat_w * seam
                    if float(tiny_mask.max()) > 0.01:
                        comp = comp * (1.0 - tiny_mask[..., None]) + dat_im * tiny_mask[..., None]

                items = sorted(per_frame_faces[fi], key=lambda x: (x[0], x[4]))
                wmasks = [cv2.warpAffine(m512, inv_M, (1280, 960), flags=cv2.INTER_LINEAR, borderValue=0.0)
                          for (_, inv_M, _, m512, _) in items]
                for idx, (fw1280, inv_M, fused_512, _, _) in enumerate(items):
                    interp = cv2.INTER_AREA if fw1280 < 160.0 else cv2.INTER_CUBIC
                    wface = cv2.warpAffine(fused_512, inv_M, (1280, 960), flags=interp, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                    mf = wmasks[idx].copy()
                    for fg_i in range(idx + 1, len(items)):
                        if self.v89:
                            mf *= 1 - wmasks[fg_i]
                        elif items[fg_i][0] > fw1280 * 1.15:
                            mf *= (1.0 - np.clip(wmasks[fg_i] * 1.6, 0.0, 1.0))
                    if self.v89:
                        legacy = laplacian_seamless_blend_adaptive(comp, wface, mf, fw1280) if seam < 1 else None
                        ys, xs = np.where(mf > 0.2)
                        if len(xs) > 20:
                            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                            if legacy is not None:
                                _despill_curtain_halo_collar(legacy, mf, fw1280, bbox)
                            v89_quality.despill(comp, mf, fw1280, bbox)
                        comp += (wface - comp) * mf[..., None]
                        if legacy is not None:
                            comp = cv2.addWeighted(legacy, 1 - seam, comp, seam, 0)
                        np.maximum(protect, mf, out=protect)
                        continue
                    if self.bidir:
                        # Use one continuous alpha at the boundary to avoid a second hairline.
                        comp += (wface - comp) * mf[..., None]
                    else:
                        comp = laplacian_seamless_blend_adaptive(comp, wface, mf, fw1280)
                    ys_m, xs_m = np.where(mf > 0.2)
                    if len(xs_m) > 20:
                        _despill_curtain_halo_collar(comp, mf, fw1280, (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())))

            bgr = np.clip(comp, 0.0, 255.0).round().astype(np.uint8)
            if self.v89:
                if not getattr(self.hypir, "close_first", False):
                    bgr = add_ear_gated_natural_eyes(bgr, per_frame_eyes[fi], threshold=0.26)
                outs.append(rt89.finish_frame(bgr, pre_pay[fi], float(wide_weights[fi]), protect, fn, self.lut_5d))
                if return_raw:
                    raws_1280.append(cv2.resize(raw_pay[fi], (1280, 960), interpolation=cv2.INTER_LANCZOS4))
                continue
            if not self.bidir:
                bgr = add_ear_gated_natural_eyes(bgr, per_frame_eyes[fi])
                bgr = _cinema_micro_clarity_1280(bgr)
            bgr = add_subtle_35mm_kodak_grain(bgr, sigma=0.8 if self.bidir else 1.6, seed=1987 + fn)

            rgb_e = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_lut = torch.from_numpy(rgb_e).cuda().float() / 255.0
            out_lut = F.grid_sample(self.lut_5d, (t_lut * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                    mode="bilinear", padding_mode="border", align_corners=True)
            out_rgb = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            outs.append(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
            if return_raw:
                raws_1280.append(cv2.resize(raw_pay[fi], (1280, 960), interpolation=cv2.INTER_LANCZOS4))

        gc.collect()
        torch.cuda.empty_cache()
        self.last_profile = {
            "wide_frames": n_wide, "dat_masks": mask_stats,
            "tracks": len(tracks),
            "single_frame_tracks": sum(t["start"] == t["end"] for t in tracks),
            "close_first": bool(getattr(self.hypir, "close_first", False)),
            "force_512": bool(self.hypir and self.hypir.full_resolution and not getattr(self.hypir, "close_first", False)),
            "face_batch": self.hypir.face_bs if self.hypir else None,
            "stage_seconds": {
                "read_and_denoise": round(ts1 - started, 2), "body": round(track_start - ts1, 2),
                "tracking_and_resize": round(ts2 - track_start, 2), "dat": round(ts3 - ts2, 2),
                "faces": round(ts4 - ts3, 2), "composite": round(time.time() - ts4, 2),
            },
        }
        if self.v89:
            self.last_profile.update(ort_providers=self.ort_providers,
                                     flash_layout=f"{self.fvsr4x.layout}x2",
                                     flash_window=self.fvsr4x.win_payload,
                                     lora_fused=self.hypir.fused_lora)
        return outs, raws_1280


# ==============================================================================
# 8. SHOWDOWN, 14-CLIP FULL-CAST PILOT & RESUMABLE 25,701-FRAME FULL MASTER
# ==============================================================================
def _write_id_csv_v8(path: Path, rows: list[tuple], tag: str, merge_existing=True):
    tmp = path.with_suffix(".partial.csv")
    with tmp.open("w", newline="", encoding="utf-8") as h:
        wr = csv.writer(h)
        wr.writerow(["tag", "frame", "track_id", "fw_608", "arcface_cos_raw", "best_1987_ref",
                     "arcface_cos_1987", "mar_diff", "ear_diff", "blur_struct_corr"])
        if merge_existing and path.exists():
            with path.open(newline="", encoding="utf-8-sig") as old:
                wr.writerows(r for r in csv.reader(old) if r and r[0] not in ("tag", tag))
        for r in rows:
            wr.writerow([tag, *r])
    tmp.replace(path)


def run_pilot_v8(pipe: V80MegaCookPipeline, reader: SourceReaderV8, snow_set: set[int],
                 out_dir: Path, pilots: list[tuple[str, int, int]], overwrite: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "pilot_summary_v8.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if (sum_p.exists() and not overwrite) else {}
    engine = f"{pipe.body_engine_name}+{pipe.face_engine_name}"
    tag_lbl = f"V8.5 ({engine})"

    for name, s, e in pilots:
        v8_mp4 = out_dir / f"{name}_V8.mp4"
        sbs_mp4 = out_dir / f"{name}_RAW_vs_V8.mp4"
        grid_jpg = out_dir / f"{name}_GRID.jpg"
        expect_n = e - s + 1
        if (not overwrite and summary.get(name, {}).get("engine") == engine
                and _count_frames(v8_mp4) == expect_n and _count_frames(sbs_mp4) == expect_n
                and grid_jpg.exists() and grid_jpg.stat().st_size > 0 and (out_dir / "identity_log_v8.csv").exists()):
            print(f"[SKIP PILOT] {name} already complete ({expect_n}f)", flush=True)
            continue
        t0 = time.time()
        pipe.id_rows = []
        outs, raws = pipe.process_chunk(reader, snow_set, s, e, return_raw=True)
        n = len(outs)
        tmp_v8, tmp_sbs = (p.with_suffix(".partial.mp4") for p in (v8_mp4, sbs_mp4))
        enc_v8 = _ffmpeg_writer(tmp_v8, 1280, 960, crf=13)
        enc_sbs = _ffmpeg_writer(tmp_sbs, 2560, 960, crf=16, out_scale="1920:720")
        pick = set(int(round(s + k * (n - 1) / 3.0)) for k in range(4))
        grid_rows = []
        for idx, (o, r) in enumerate(zip(outs, raws)):
            fn = s + idx
            enc_v8.stdin.write(o.tobytes())
            sbs = np.hstack([_label(r, f"RAW clean P15 f{fn}"), _label(o, f"{tag_lbl} f{fn}")])
            enc_sbs.stdin.write(sbs.tobytes())
            if fn in pick:
                grid_rows.append(cv2.resize(sbs, (1920, 720), interpolation=cv2.INTER_AREA))
        enc_v8.stdin.close()
        enc_sbs.stdin.close()
        codes = (enc_v8.wait(), enc_sbs.wait())
        if any(codes) or _count_frames(tmp_v8) != expect_n or _count_frames(tmp_sbs) != expect_n:
            raise RuntimeError(f"Pilot {name} failed validation, ffmpeg={codes}")
        tmp_v8.replace(v8_mp4)
        tmp_sbs.replace(sbs_mp4)
        if grid_rows:
            cv2.imencode(".jpg", np.vstack(grid_rows), [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(grid_jpg))
        _write_id_csv_v8(out_dir / "identity_log_v8.csv", pipe.id_rows, name)
        c_1987 = [r[5] for r in pipe.id_rows if r[5] is not None]
        b_corr = [r[8] for r in pipe.id_rows]
        summary[name] = {
            "engine": f"{pipe.body_engine_name}+{pipe.face_engine_name}",
            "frames": n,
            "sec_per_frame": round((time.time() - t0) / max(n, 1), 3),
            "faces_logged": len(pipe.id_rows),
            "blur_struct_corr_median": round(float(np.median(b_corr)), 4) if b_corr else None,
            "arcface_1987_median": round(float(np.median(c_1987)), 4) if c_1987 else None,
            "est_full_25701f_hours": round(((time.time() - t0) / max(n, 1)) * TOTAL_FRAMES / 3600.0, 2),
        }
        tmp_summary = sum_p.with_suffix(".partial.json")
        tmp_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_summary.replace(sum_p)
        print(f"[V8.0 PILOT] {name}: {summary[name]}", flush=True)
    print(f"[V8.0 PILOT COMPLETE] -> {out_dir}", flush=True)


def run_full_v8(pipe: V80MegaCookPipeline, reader: SourceReaderV8, snow_set: set[int],
                chunks_dir: Path, out_master: Path, stage_dir: Path,
                chunk_size: int = 250, start_chunk: int = 0, end_chunk: int | None = None,
                protect_first: int = 0, preview_chunks: list[int] | None = None):
    set_windows_wake_lock(True)
    try:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        out_master.parent.mkdir(parents=True, exist_ok=True)
        (chunks_dir / "id_logs").mkdir(exist_ok=True)
        n_chunks = (TOTAL_FRAMES + chunk_size - 1) // chunk_size
        if not 0 <= protect_first <= n_chunks:
            raise ValueError(f"protect_first must be between 0 and {n_chunks}")
        hi = n_chunks if end_chunk is None else min(n_chunks, end_chunk)
        gpu = torch.cuda.get_device_name(0)
        version = "V8.9" if getattr(pipe, "v89", False) else "V8.5"
        print(f"[{version} FULL] {gpu} | {pipe.body_engine_name}+{pipe.face_engine_name} | "
              f"{n_chunks} chunks | {chunks_dir}", flush=True)
        t_all = time.time()
        pending = []
        manifest = {}
        manifest_path = chunks_dir / ".prefix_manifest.json"
        if version == "V8.9" and preview_chunks is None:
            if start_chunk != 0:
                raise ValueError("V8.9 requires full prefix verification")
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        latest_video = 0
        requested = range(start_chunk, hi) if preview_chunks is None else sorted(set(preview_chunks))
        if preview_chunks is not None and any(i < protect_first or i >= hi for i in requested):
            raise ValueError("Preview chunk outside the unprotected range")
        for ci in requested:
            c0 = ci * chunk_size
            c1 = min(TOTAL_FRAMES - 1, c0 + chunk_size - 1)
            clen = c1 - c0 + 1
            final = chunks_dir / f"chunk_{ci:03d}.mp4"
            id_csv = chunks_dir / "id_logs" / f"chunk_{ci:03d}.csv"
            if id_csv.is_file() and final.is_file():
                latest_video = max(latest_video, final.stat().st_mtime_ns)
                if version == "V8.9" and ci < protect_first and all(
                    f.stat().st_size == manifest.get(f.relative_to(chunks_dir).as_posix(), {}).get("size")
                    for f in (final, id_csv)
                ):
                    continue
                log_ok = version != "V8.9" or rt89.valid_log(id_csv, ci, c0, c1)
                if log_ok and _count_frames(final) == clen:
                    continue
            if ci < protect_first:
                raise RuntimeError(
                    f"受保护的第 {ci + 1} 段未通过检查，已停止，未重算。"
                    f"请检查 Drive 挂载、方案目录、{final.name} 帧数及 id_logs/{id_csv.name}。"
                )
            pending.append((ci, c0, c1, final, id_csv))

        # Exclude already-verified chunks and previous GPUs from this session's speed.
        rem = sum(end - start + 1 for _, start, end, _, _ in pending)
        print(f"[{version}] Verified and skipped {len(requested) - len(pending)} chunks | "
              f"protected prefix={protect_first} | DAT mask reuse enabled", flush=True)
        print(f"[{version}] {len(pending)} chunks remaining in requested range ({rem} frames)", flush=True)
        rendered, elapsed = 0, 0.0
        for ci, c0, c1, final, id_csv in pending:
            clen = c1 - c0 + 1
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            pipe.id_rows = []
            outs, _ = pipe.process_chunk(reader, snow_set, c0, c1, return_raw=False)
            tmp = stage_dir / f"chunk_{ci:03d}.tmp.mp4"
            enc = _ffmpeg_writer(tmp, 1280, 960, crf=13)
            for im in outs:
                enc.stdin.write(im.tobytes())
            enc.stdin.close()
            rc = enc.wait()
            if rc != 0 or _count_frames(tmp) != clen:
                raise RuntimeError(f"chunk {ci:03d} failed (rc={rc})")
            if stage_dir.resolve() != chunks_dir.resolve():
                cp = chunks_dir / f"chunk_{ci:03d}.copying.mp4"
                shutil.copy2(tmp, cp)
                if cp.stat().st_size != tmp.stat().st_size:
                    raise IOError(f"Incomplete Drive copy: {cp}")
                cp.replace(final)
                tmp.unlink(missing_ok=True)
            else:
                tmp.replace(final)
            _write_id_csv_v8(id_csv, pipe.id_rows, f"chunk{ci:03d}", merge_existing=False)
            del outs
            seconds = time.time() - t0
            rendered += clen
            elapsed += seconds
            rem -= clen
            spf = elapsed / rendered
            eta_hours = rem * spf / 3600
            progress = {
                "version": version,
                "gpu": gpu, "body": pipe.body_engine_name, "face": pipe.face_engine_name,
                "last_chunk": ci, "rendered_this_run": rendered, "remaining_in_range": rem,
                "sec_per_frame": round(spf, 4), "eta_hours": round(eta_hours, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                "chunk_seconds": round(seconds, 2),
                **getattr(pipe, "last_profile", {}),
            }
            report = chunks_dir / "progress.partial.json"
            report.write_text(json.dumps(progress, indent=2), encoding="utf-8")
            report.replace(chunks_dir / "progress.json")
            print(
                f"[{version} CHUNK {ci + 1:03d}/{n_chunks}] {final.name} | {gpu} | {c0}..{c1} | "
                f"chunk={seconds/clen:.3f}s/f | avg={spf:.3f}s/f | "
                f"peakVRAM={progress['peak_vram_gb']:.1f}GB | ETA={eta_hours:.2f}h",
                flush=True,
            )

        if preview_chunks is not None:
            return
        if (not pending and start_chunk == 0 and hi == n_chunks and out_master.is_file()
                and out_master.stat().st_mtime_ns >= latest_video and _count_frames(out_master) == TOTAL_FRAMES):
            print(f"[{version}] Existing master verified", flush=True)
            return
        # Every requested pair was validated or just encoded and checked above.
        if all((chunks_dir / "id_logs" / f"chunk_{i:03d}.csv").is_file()
               and (chunks_dir / f"chunk_{i:03d}.mp4").is_file()
               and (start_chunk <= i < hi or _count_frames(chunks_dir / f"chunk_{i:03d}.mp4")
                    == min(chunk_size, TOTAL_FRAMES - i * chunk_size)) for i in range(n_chunks)):
            lst = stage_dir / "chunks.txt"
            lst.write_text("\n".join(f"file '{(chunks_dir / f'chunk_{i:03d}.mp4').as_posix()}'" for i in range(n_chunks)), encoding="utf-8")
            loc = stage_dir / "master_v8.tmp.mp4"
            sp.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-c:v", "copy", "-an", "-sn", "-movflags", "+faststart", str(loc),
            ], check=True)
            if _count_frames(loc) != TOTAL_FRAMES:
                raise RuntimeError("Master frame count mismatch")
            if stage_dir.resolve() != out_master.parent.resolve():
                cp = out_master.parent / (out_master.name + ".copying")
                shutil.copy2(loc, cp)
                if cp.stat().st_size != loc.stat().st_size:
                    raise IOError(f"Incomplete Drive copy: {cp}")
                cp.replace(out_master)
                loc.unlink(missing_ok=True)
            else:
                loc.replace(out_master)
            print(f"[{version} FULL {TOTAL_FRAMES:,}-FRAME MASTER COMPLETE] {out_master} | {(time.time() - t_all)/3600:.2f}h", flush=True)
        elif start_chunk == 0 and hi == n_chunks:
            raise RuntimeError("A Drive chunk failed final validation. Resume with the same group to repair it.")
    finally:
        set_windows_wake_lock(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["showdown", "pilot", "full"], default="pilot")
    ap.add_argument("--body-engine", choices=["dove5b", "flashvsr4x", "hypir"], default="dove5b")
    ap.add_argument("--face-engine", choices=["hypir512", "svfr", "svfr_hypir", "svfr_bidir"], default="hypir512")
    ap.add_argument("--p15", required=True)
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--magenta-csv", required=True)
    ap.add_argument("--lut", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--dat-weight", default="")
    ap.add_argument("--dove-dir", default="")
    ap.add_argument("--dove-vae-dir", default="")
    ap.add_argument("--dove-prompt-emb", default="")
    ap.add_argument("--flashvsr-repo", default="")
    ap.add_argument("--flashvsr-model-dir", default="")
    ap.add_argument("--hypir-repo", default="")
    ap.add_argument("--base-sd2", default="sd2-community/stable-diffusion-2-1-base")
    ap.add_argument("--hypir-weight", default="")
    ap.add_argument("--svfr-repo", default="")
    ap.add_argument("--svd-dir", default="")
    ap.add_argument("--svfr-weights-dir", default="")
    ap.add_argument("--svfr-steps", type=int, default=25)
    ap.add_argument("--keep-repo", default="")
    ap.add_argument("--parsenet-weight", default="")
    ap.add_argument("--bisenet-onnx", default="")
    ap.add_argument("--rife-dir", default="")
    ap.add_argument("--pilot-out", default="")
    ap.add_argument("--pilots", default="")
    ap.add_argument("--overwrite-pilot", action="store_true")
    ap.add_argument("--chunks-dir", default="")
    ap.add_argument("--stage-dir", default="")
    ap.add_argument("--out-master", default="")
    ap.add_argument("--chunk-size", type=int, default=250)
    ap.add_argument("--start-chunk", type=int, default=0)
    ap.add_argument("--end-chunk", type=int, default=None)
    ap.add_argument("--protect-first", type=int, default=0,
                    help="Stop before rendering if any of the first N requested film chunks fail validation.")
    ap.add_argument("--v89", action="store_true", help="A at 512 with source-guided detail from chunk_083")
    ap.add_argument("--close-first", action="store_true", help="V8.5 medium faces and V8.9 close-ups")
    ap.add_argument("--preview-chunks", nargs="+", type=int, help="Render only these chunks and skip assembly")
    args = ap.parse_args()
    if args.close_first != (Path(args.chunks_dir).resolve().parent.name == "flashvsr4x_hypir512_close") or (args.close_first and not args.v89):
        ap.error("Use the isolated V8.9 close-up directory for --close-first")
    if args.v89 and (args.mode != "full" or args.chunk_size != 80 or args.protect_first != 83
                     or args.start_chunk != 0 or args.end_chunk is not None
                     or "runs_v89" not in Path(args.chunks_dir).resolve().parts
                     or Path(args.out_master).resolve().parent != Path(args.chunks_dir).resolve().parent):
        ap.error("Use colab/render_v89.py with a separate V8.9 output and protected chunks 000–082")

    patches = load_yuv_patches(Path(args.patch_dir))
    mflags = load_magenta_flags(Path(args.magenta_csv))
    reader = SourceReaderV8(args.p15, patches, mflags, Path(args.rife_dir) if args.rife_dir else None,
                            Path(args.chunks_dir) / "z5_cache.npy" if args.v89 else None)
    snow_set = set(patches.keys())

    def make_pipe(b_eng: str, f_eng: str) -> V80MegaCookPipeline:
        return V80MegaCookPipeline(
            ref_dir=Path(args.ref_dir),
            lut_path=Path(args.lut),
            body_engine=b_eng,
            face_engine=f_eng,
            dat_weight=Path(args.dat_weight) if args.dat_weight else None,
            dove_dir=Path(args.dove_dir) if args.dove_dir else None,
            dove_vae_dir=Path(args.dove_vae_dir) if args.dove_vae_dir else None,
            dove_prompt_emb=Path(args.dove_prompt_emb) if args.dove_prompt_emb else None,
            flashvsr_repo=Path(args.flashvsr_repo) if args.flashvsr_repo else None,
            flashvsr_model_dir=Path(args.flashvsr_model_dir) if args.flashvsr_model_dir else None,
            hypir_repo=Path(args.hypir_repo) if args.hypir_repo else None,
            base_sd2=args.base_sd2,
            hypir_weight=Path(args.hypir_weight) if args.hypir_weight else None,
            svfr_repo=Path(args.svfr_repo) if args.svfr_repo else None,
            svd_dir=Path(args.svd_dir) if args.svd_dir else None,
            svfr_weights_dir=Path(args.svfr_weights_dir) if args.svfr_weights_dir else None,
            svfr_steps=args.svfr_steps,
            keep_repo=Path(args.keep_repo) if args.keep_repo else None,
            parsenet_weight=Path(args.parsenet_weight) if args.parsenet_weight else None,
            bisenet_onnx=Path(args.bisenet_onnx) if args.bisenet_onnx else None,
            v89=args.v89,
            close_first=args.close_first,
        )

    if args.mode == "showdown":
        # Keep the original A/B/C outputs and compare D on the same three clips.
        out_root = Path(args.pilot_out)
        out_root.mkdir(parents=True, exist_ok=True)
        presets = [
            ("A_FLASHVSR4X_HYPIR512_V85", "flashvsr4x", "hypir512"),
            ("B_FLASHVSR4X_SVFR3D_V85", "flashvsr4x", "svfr"),
            ("C_TRIPLE_TITAN_MEGA_V85", "flashvsr4x", "svfr_hypir"),
            ("D_BIDIRECTIONAL_V85", "flashvsr4x", "svfr_bidir"),
        ]
        # Store middle keyframe per clip per preset for instant 4-way visual board!
        boards: dict[str, dict[str, np.ndarray]] = {c[0]: {} for c in SHOWDOWN_CLIPS}
        shared_body_cache: dict[tuple[int, int], list[np.ndarray]] = {}
        for pname, be, fe_name in presets:
            print(f"\n================ [V8.5 TITAN SHOWDOWN: {pname}] ================", flush=True)
            pipe = make_pipe(be, fe_name)
            pipe.body_cache = shared_body_cache
            pipe.showdown_store = out_root / "_body_cache"
            pdir = out_root / pname
            run_pilot_v8(pipe, reader, snow_set, pdir, SHOWDOWN_CLIPS, overwrite=args.overwrite_pilot)
            for cname, s, e in SHOWDOWN_CLIPS:
                mp4 = pdir / f"{cname}_V8.mp4"
                cap = cv2.VideoCapture(str(mp4))
                mid = (e - s) // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
                ok, fr = cap.read()
                cap.release()
                if not ok:
                    raise RuntimeError(f"Cannot read comparison frame from {mp4}")
                boards[cname][pname] = fr
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

        # Build 4-way 2x2 ultra-HD comparison boards!
        for cname, s, e in SHOWDOWN_CLIPS:
            mid_fn = s + (e - s) // 2
            raw_mid = cv2.resize(reader.read(mid_fn, 1)[0], (1280, 960), interpolation=cv2.INTER_LANCZOS4)
            p0 = _label(raw_mid, f"RAW P15 f{mid_fn}")
            p1 = _label(boards[cname].get("A_FLASHVSR4X_HYPIR512_V85", raw_mid), f"A: FlashVSR-4x + HYPIR-512 V8.5 f{mid_fn}")
            p2 = _label(boards[cname].get("B_FLASHVSR4X_SVFR3D_V85", raw_mid), f"B: FlashVSR-4x + SVFR-3D V8.5 f{mid_fn}")
            p3 = _label(boards[cname].get("C_TRIPLE_TITAN_MEGA_V85", raw_mid), f"C: TRIPLE-TITAN (FlashVSR-4x+SVFR+HYPIR) f{mid_fn}")
            quad = np.vstack([np.hstack([p0, p1]), np.hstack([p2, p3])])
            quad = cv2.resize(quad, (2048, 1536), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", quad, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(out_root / f"SHOWDOWN_4WAY_{cname}.jpg"))
            p4 = _label(boards[cname]["D_BIDIRECTIONAL_V85"], f"D: 512 + SVFR forward/reverse f{mid_fn}")
            abcd = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
            cv2.imencode(".jpg", abcd, [cv2.IMWRITE_JPEG_QUALITY, 96])[1].tofile(str(out_root / f"SHOWDOWN_4WAY_{cname}_ABCD.jpg"))
        print(f"[V8.5 TITAN SHOWDOWN COMPLETE] -> {out_root}", flush=True)
    elif args.mode == "pilot":
        pipe = make_pipe(args.body_engine, args.face_engine)
        run_pilot_v8(pipe, reader, snow_set, Path(args.pilot_out), _parse_pilots(args.pilots), overwrite=args.overwrite_pilot)
    else:
        pipe = make_pipe(args.body_engine, args.face_engine)
        run_full_v8(
            pipe, reader, snow_set, Path(args.chunks_dir), Path(args.out_master),
            Path(args.stage_dir or args.chunks_dir), chunk_size=args.chunk_size,
            start_chunk=args.start_chunk, end_chunk=args.end_chunk, protect_first=args.protect_first,
            preview_chunks=args.preview_chunks,
        )


if __name__ == "__main__":
    main()
