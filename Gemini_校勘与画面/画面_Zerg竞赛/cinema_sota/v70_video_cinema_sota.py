"""
V7.0 TRUE VIDEO CINEMA SOTA ENGINE — Built for Google Colab A100 (40GB / 80GB) & L4 (24GB)
===========================================================================================
100x Architectural Leap over Single-Image V4 / V5 / V6:

  Stage 0  [Golden Clean Native 608x456 Decode]
           PyAV native yuv420p -> 590f top magenta bar repair -> exact crop/spline36 ->
           Snow Zones 1-4 raw YUV patches -> STRICT yuv420p chromashift(1,1,-4,-4) -> 608x456 bt709.
  Stage 1  [Neural RIFE v4.26/v4.25 Raw-Domain Snow Zone 5 Bridge (15:31, f23269..23286)]
           Interpolates 18 missing frames in RAW 608x456 domain BEFORE any AI restoration
           (never morphs two AI-mutated endpoints!), entering Stages 2 & 3 seamlessly!
  Stage 2  [Native 3D Video DiT Super-Resolution: FlashVSR-v1.1 FULL (Wan2.1 1.3B + Wan2.1 VAE)]
           True 3D Locality-Constrained Sparse Temporal Attention -> ultra-crisp woven silk robes,
           sleeves, fingers, drum, sanxian, velvet green curtain, wide-shot silhouette separation,
           with ZERO single-frame shimmer, ZERO center-cropping (exact 1280x1024 -> 1280x960),
           8-frame causal warmup overlap across chunks, local wavelet color lock, and
           non-face skin/finger deterministic 4xNomos8kDAT guard (prevents extra/melted fingers!).
  Stage 3  [True Temporal Video Face Track Restoration: KEEP (ECCV 2024 Kalman Video Face SR)]
           Covers EVERY non-wide performer (ALL medium shots + ALL close-ups, fw >= 36px@608)!
           - Multi-performer continuous face tracking (cut-aware + ArcFace re-id + occlusion bridge)
           - Temporally Gaussian-smoothed 5-pt FFHQ 512x512 alignment (zero face jitter)
           - Input extracted from crisp deterministic 4xNomos8kDAT (NOT blurry Lanczos / NOT FlashVSR faces)
           - KEEP Kalman recurrent feature propagation + GMFlow + Cross-Frame Attention + size-adaptive CFT
           - V7 3-Guard Zero-Deformation Lock (fixes V6's blurry ratio-veto bug!):
               1) 68-pt Landmark Expression Guard (1k3d68.onnx MAR/EAR -> protects open mouth f23300!)
               2) Polarity-Safe Dual-Band Frequency Lock (anchors macro shape, preserves 80-96% crisp hair/pores!)
               3) Dual-Anchor ArcFace Identity Gate (w600k_r50.onnx vs real DAT + 1987 12-performer bank!)
           - Back-to-front depth-sorted ParseNet/BiSeNet semantic paste-back + Macro LAB Occlusion Guard
             (protects waving sleeve f17480!) + Foreground Face Shield + Guided Curtain Halo Despill!
           - Wide shots (is_wide or fw < 36px@608): faces strictly untouched 4xNomos8kDAT real pixels
             while clothes/edges get full FlashVSR-v1.1 FULL clarity (honors user's explicit rule!).
  Stage 4  [Cinema Finishing & Broadcast Master Lock]
           Subtle close-up natural eye micro-contrast + authentic 35mm Kodak film grain + pure 65^3 LUT ->
           Broadcast H.264 1280x960 25/1 fps 25,701f SAR 1:1 DAR 4:3 yuv420p bt709 TV (-an -sn).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import subprocess as sp
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import spandrel
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from v44_master_engine import (  # noqa: E402
    add_soulful_eyes_closeup_only,
    add_subtle_35mm_kodak_grain,
    compute_skin_guard_mask_608,
    load_cube_lut_torch_standalone,
    load_magenta_flags,
    load_yuv_patches,
    read_clean_p15_range_608,
    set_windows_wake_lock,
    universal_filmic_highlight_recovery,
)


def fuse_5f_strict_fb(dis, xx, yy, f5: list[np.ndarray], flow_cache=None) -> np.ndarray:
    """5-frame occlusion-safe forward-backward gated temporal photon fusion (t-2..t+2) — zero ghosting!"""
    ref = f5[2].astype(np.float32)
    ref_g = cv2.cvtColor(f5[2], cv2.COLOR_BGR2GRAY)
    ws = (0.10, 0.20, 0.40, 0.20, 0.10)
    acc = ref * ws[2]
    wsum = np.full((456, 608, 1), ws[2], dtype=np.float32)
    if flow_cache is not None:
        # Adjacent five-frame windows share both directions of a pair. The input
        # arrays belong to this chunk, so their IDs stay valid inside the window.
        live = {id(im) for im in f5}
        for key in list(flow_cache):
            if key[0] not in live or key[1] not in live:
                del flow_cache[key]
    for idx in (0, 1, 3, 4):
        fr = f5[idx]
        fg = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if float(np.abs(fg.astype(np.float32) - ref_g.astype(np.float32)).mean()) > (36.0 if flow_cache is not None else 18.0):
            continue
        key = (id(f5[2]), id(fr))
        if flow_cache is not None and key in flow_cache:
            f_fwd, f_bwd = flow_cache[key], flow_cache[key[::-1]]
        else:
            f_fwd = dis.calc(ref_g, fg, None)
            f_bwd = dis.calc(fg, ref_g, None)
            if flow_cache is not None:
                flow_cache[key], flow_cache[key[::-1]] = f_fwd, f_bwd
        mx = np.clip(xx + f_fwd[..., 0], 0, 607)
        my = np.clip(yy + f_fwd[..., 1], 0, 455)
        bwd_w = cv2.remap(f_bwd, mx, my, cv2.INTER_LINEAR)
        fb_err = np.hypot(f_fwd[..., 0] + bwd_w[..., 0], f_fwd[..., 1] + bwd_w[..., 1])[..., None]
        warped = cv2.remap(
            fr.astype(np.float32), xx + f_fwd[..., 0], yy + f_fwd[..., 1],
            cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
        )
        diff = np.abs(warped - ref).mean(axis=2, keepdims=True)
        gate = np.exp(-((fb_err / 0.60) ** 2)) * np.exp(-((diff / 4.5) ** 2))
        wt = ws[idx] * gate
        acc += warped * wt
        wsum += wt
    return np.clip(acc / np.maximum(wsum, 1e-5), 0, 255).round().astype(np.uint8)

TOTAL_FRAMES = 25701
S608 = 1280.0 / 608.0  # == 960 / 456
Z5_START, Z5_END = 23269, 23286

# 14 comprehensive pilot review clips covering ALL 12 performers + every user-flagged problem shot!
DEFAULT_PILOTS = [
    ("01_zone5_1531_lizhongshan", 23240, 23340),   # 15:31 RIFE Snow Zone 5 + f23300 open mouth + Liu Baoguang rising
    ("02_lizhongshan_closeup", 23340, 23440),      # Approved f23375 benchmark + zero hair shadow
    ("03_chengxuewen_white", 10800, 10925),        # Cheng Xuewen white robe + Zhang Xuekai + Hu Yumin + Gu Linduo
    ("04_after_chengxuewen", 11200, 11325),        # User-flagged "after Cheng Xuewen" overexposed zoom-in
    ("05_wangfuren_medium", 1700, 1800),           # Wang Furen medium shot (Chaqu Tou)
    ("06_wangfuren_closeup", 2575, 2675),          # Wang Furen REAL close-up (t=105s, fixed from wide f15500!)
    ("07_zhangxuekai_medium", 6325, 6425),         # Zhang Xuekai near-medium (Luojiangyuan)
    ("08_hejianfeng_medium", 9950, 10050),         # He Jianfeng black robe & silver hair (Dieduanqiao)
    ("09_pangguisheng_medium", 12200, 12300),      # Pang Guisheng (Jinqian Lianhualao)
    ("10_gaoyin_medium", 12900, 13000),            # Gao Yin + Li Zhongshan behind
    ("11_gaojialan_medium", 13950, 14050),         # Gao Jialan (Liuqingniang)
    ("12_huyumin_sleeve", 17430, 17530),           # Hu Yumin waving sleeve + fingers + occluded Gu Linduo + Liu Baoguang
    ("13_lijian_closeup", 22070, 22170),           # Approved f22120 Li Ji'an glasses + Pang Guisheng behind + Liu Baoguang
    ("14_wide_eight_immortals", 1400, 1500),       # Wide shot all 12 performers: faces untouched DAT, robes FlashVSR
]

FFHQ_DST_512 = np.array([
    [192.98138, 239.94708],
    [318.90277, 240.19360],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
], dtype=np.float32)


# ==============================================================================
# 1. COMPATIBILITY SHIMS FOR MODERN PYTORCH 2.5/2.6 + DIFFUSERS 0.3x + TORCHVISION
# ==============================================================================
def _install_keep_shims(keep_repo: Path | str | None = None) -> None:
    """
    Make jnjaby/KEEP (written for Python 3.8 + diffusers==0.11.0 + torchvision<0.17) run cleanly on
    modern Colab (Python 3.13 + PyTorch 2.6 + diffusers 0.3x + torchvision 0.2x) with ZERO C++/nvcc build!
      1) Python 3.13 removed `re.T` (unused accidental import `from re import T` in keep_arch.py)
      2) Python 3.12/3.13 removed `distutils` (`from distutils.version import LooseVersion` in arch_util.py)
      3) torchvision >= 0.17 removed `torchvision.transforms.functional_tensor`
      4) diffusers >= 0.25 renamed `CrossAttention` -> `Attention`
      5) Bypass eager `basicsr/__init__.py` & `basicsr/ops/dcn` (avoids nvcc C++ compile + lmdb/lpips deps!)
    """
    import logging
    import re
    import torchvision.transforms.functional as tvf

    # 1) Python 3.13 `re.T` compat
    if not hasattr(re, "T"):
        re.T = 0

    # 2) Python 3.12/3.13 `distutils.version.LooseVersion` compat
    if "distutils.version" not in sys.modules:
        try:
            import distutils.version  # noqa: F401
        except ImportError:
            from packaging.version import Version as _PkgVer

            class _LooseVersion:
                def __init__(self, vstring: str = "0"):
                    self.vstring = str(vstring)
                    try:
                        self._v = _PkgVer(self.vstring.split("+")[0])
                    except Exception:
                        self._v = _PkgVer("0.0.0")

                def __lt__(self, other): return self._v < _LooseVersion(other)._v
                def __le__(self, other): return self._v <= _LooseVersion(other)._v
                def __eq__(self, other): return self._v == _LooseVersion(other)._v
                def __ne__(self, other): return self._v != _LooseVersion(other)._v
                def __gt__(self, other): return self._v > _LooseVersion(other)._v
                def __ge__(self, other): return self._v >= _LooseVersion(other)._v
                def __str__(self): return self.vstring

            d_mod = types.ModuleType("distutils")
            dv_mod = types.ModuleType("distutils.version")
            dv_mod.LooseVersion = _LooseVersion
            dv_mod.StrictVersion = _LooseVersion
            d_mod.version = dv_mod
            sys.modules["distutils"] = d_mod
            sys.modules["distutils.version"] = dv_mod

    # 3) torchvision >= 0.17 `functional_tensor` compat
    if "torchvision.transforms.functional_tensor" not in sys.modules:
        mod = types.ModuleType("torchvision.transforms.functional_tensor")
        mod.rgb_to_grayscale = tvf.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = mod

    # 4) Bypass eager `basicsr/__init__.py` & `basicsr/ops/dcn` C++ extension compile (KEEP never uses DCN!)
    if keep_repo is None and Path("/content/KEEP").is_dir():
        keep_repo = Path("/content/KEEP")
    if keep_repo is not None:
        kr = Path(keep_repo)
        if (kr / "basicsr").is_dir() and "basicsr.archs.keep_arch" not in sys.modules:
            def _reg_pkg(name: str, path_dir: Path):
                m = types.ModuleType(name)
                m.__path__ = [str(path_dir)]
                m.__package__ = name
                sys.modules[name] = m
                return m

            _reg_pkg("basicsr", kr / "basicsr")
            _reg_pkg("basicsr.archs", kr / "basicsr" / "archs")
            u_mod = _reg_pkg("basicsr.utils", kr / "basicsr" / "utils")
            u_mod.get_root_logger = lambda logger_name="basicsr", **kw: logging.getLogger(logger_name)
            _reg_pkg("basicsr.ops", kr / "basicsr" / "ops")
            dcn_mod = _reg_pkg("basicsr.ops.dcn", kr / "basicsr" / "ops" / "dcn")
            dcn_mod.ModulatedDeformConvPack = nn.Module
            dcn_mod.modulated_deform_conv = None
        if (kr / "facelib").is_dir() and "facelib.parsing.parsenet" not in sys.modules:
            for name, pdir in [("facelib", kr / "facelib"), ("facelib.parsing", kr / "facelib" / "parsing")]:
                m = types.ModuleType(name)
                m.__path__ = [str(pdir)]
                m.__package__ = name
                sys.modules[name] = m

    # 5) diffusers >= 0.25 `CrossAttention` compat
    import diffusers.models.attention as dma

    if not hasattr(dma, "CrossAttention"):
        class LegacyCrossAttention(nn.Module):
            """Exact state-dict & API drop-in replacement for diffusers==0.11.0 CrossAttention."""

            def __init__(
                self,
                query_dim: int,
                cross_attention_dim: int | None = None,
                heads: int = 8,
                dim_head: int = 64,
                dropout: float = 0.0,
                bias: bool = False,
                upcast_attention: bool = False,
                upcast_softmax: bool = False,
                added_kv_proj_dim: int | None = None,
                norm_num_groups: int | None = None,
            ):
                super().__init__()
                inner_dim = dim_head * heads
                cross_attention_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
                self.upcast_attention = upcast_attention
                self.upcast_softmax = upcast_softmax
                self.scale = dim_head ** -0.5
                self.heads = heads
                self.added_kv_proj_dim = added_kv_proj_dim
                self._slice_size = None
                self._use_memory_efficient_attention_xformers = False
                self.group_norm = (
                    nn.GroupNorm(num_channels=query_dim, num_groups=norm_num_groups, eps=1e-5, affine=True)
                    if norm_num_groups is not None
                    else None
                )
                self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
                self.to_k = nn.Linear(cross_attention_dim, inner_dim, bias=bias)
                self.to_v = nn.Linear(cross_attention_dim, inner_dim, bias=bias)
                self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim), nn.Dropout(dropout)])

            def reshape_heads_to_batch_dim(self, tensor: torch.Tensor) -> torch.Tensor:
                b, seq_len, dim = tensor.shape
                h = self.heads
                tensor = tensor.reshape(b, seq_len, h, dim // h)
                return tensor.permute(0, 2, 1, 3).reshape(b * h, seq_len, dim // h)

            def reshape_batch_dim_to_heads(self, tensor: torch.Tensor) -> torch.Tensor:
                bh, seq_len, dim = tensor.shape
                h = self.heads
                tensor = tensor.reshape(bh // h, h, seq_len, dim)
                return tensor.permute(0, 2, 1, 3).reshape(bh // h, seq_len, dim * h)

            def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                           attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                bh, sq, d = query.shape
                h = self.heads
                q = query.reshape(bh // h, h, sq, d)
                k = key.reshape(bh // h, h, key.shape[1], d)
                v = value.reshape(bh // h, h, value.shape[1], d)
                attn_bias = None
                if attention_mask is not None:
                    attn_bias = attention_mask.reshape(bh // h, h, sq, key.shape[1]).to(dtype=q.dtype)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scale)
                return out.permute(0, 2, 1, 3).reshape(bh // h, sq, h * d)

            def forward(self, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                        attention_mask: torch.Tensor | None = None) -> torch.Tensor:
                if self.group_norm is not None:
                    hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
                q = self.reshape_heads_to_batch_dim(self.to_q(hidden_states))
                enc = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
                k = self.reshape_heads_to_batch_dim(self.to_k(enc))
                v = self.reshape_heads_to_batch_dim(self.to_v(enc))
                out = self._attention(q, k, v, attention_mask)
                out = self.to_out[0](out)
                out = self.to_out[1](out)
                return out

        dma.CrossAttention = LegacyCrossAttention


def _torch_load_compat(path: str | Path, map_location="cpu"):
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=map_location)


# ==============================================================================
# 2. STAGE 1: NEURAL RIFE v4.26 / v4.25 RAW-DOMAIN 608x456 SNOW ZONE 5 BRIDGE
# ==============================================================================
def _bridge_dis_raw_608(a: np.ndarray, b: np.ndarray, n: int) -> list[np.ndarray]:
    fa, fb = a.astype(np.float32), b.astype(np.float32)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    f_ab = cv2.GaussianBlur(dis.calc(ga, gb, None), (0, 0), 3.0)
    f_ba = cv2.GaussianBlur(dis.calc(gb, ga, None), (0, 0), 3.0)
    yy, xx = np.mgrid[:456, :608].astype(np.float32)
    outs = []
    for k in range(1, n + 1):
        t = k / float(n + 1)
        wa = cv2.remap(fa, xx + t * f_ba[..., 0], yy + t * f_ba[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.remap(fb, xx + (1.0 - t) * f_ab[..., 0], yy + (1.0 - t) * f_ab[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        al = float(np.clip((t - 0.12) / 0.76, 0.0, 1.0))
        al = al * al * (3.0 - 2.0 * al)
        outs.append(np.clip(wa * (1.0 - al) + wb * al, 0, 255).round().astype(np.uint8))
    return outs


@torch.no_grad()
def bridge_zone5_raw_608(a: np.ndarray, b: np.ndarray, n: int, rife_dir: Path | None = None) -> list[np.ndarray]:
    """Bridge Snow Zone 5 (f23269..23286) in RAW 608x456 domain via Practical-RIFE v4.25/v4.26 (DIS fallback)."""
    if rife_dir and rife_dir.exists():
        try:
            # Locate folder containing RIFE_HDv3.py & flownet.pkl (root or train_log/)
            cand_dirs = [rife_dir, rife_dir / "train_log"] + [p.parent for p in rife_dir.rglob("flownet.pkl")]
            model_dir = next((d for d in cand_dirs if (d / "flownet.pkl").exists()), None)
            if model_dir is not None:
                for p in (str(rife_dir), str(model_dir), str(model_dir.parent)):
                    if p not in sys.path:
                        sys.path.insert(0, p)
                # Ensure torch.load inside RIFE handles PyTorch 2.6 weights_only default
                orig_load = torch.load
                torch.load = lambda *args, **kw: orig_load(*args, **{**kw, "weights_only": False})
                try:
                    try:
                        from train_log.RIFE_HDv3 import Model as RifeModel
                    except Exception:
                        from RIFE_HDv3 import Model as RifeModel
                    model = RifeModel()
                    model.load_model(str(model_dir), -1)
                finally:
                    torch.load = orig_load
                model.eval()
                model.device()
                # Reflect-pad 608x456 -> 640x512 (exact multiple of 64!)
                h, w = a.shape[:2]
                ph, pw = ((h - 1) // 64 + 1) * 64, ((w - 1) // 64 + 1) * 64
                pa = cv2.copyMakeBorder(a, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101)
                pb = cv2.copyMakeBorder(b, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101)
                ta = torch.from_numpy(pa[..., ::-1].copy()).float().permute(2, 0, 1).unsqueeze(0).cuda() / 255.0
                tb = torch.from_numpy(pb[..., ::-1].copy()).float().permute(2, 0, 1).unsqueeze(0).cuda() / 255.0
                outs = []
                for k in range(1, n + 1):
                    t = k / float(n + 1)
                    mid = model.inference(ta, tb, timestep=t)
                    rgb = (mid[0, :, :h, :w].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                    outs.append(rgb[..., ::-1].copy())
                del model, ta, tb
                torch.cuda.empty_cache()
                print(f"[V7.0 ZONE 5] Bridged {n} raw 608x456 frames via Practical-RIFE ({model_dir})!", flush=True)
                return outs
        except Exception as e:
            print(f"[V7.0 ZONE 5] RIFE load/run warning ({e}); falling back to smooth DIS flow.", flush=True)
    print(f"[V7.0 ZONE 5] Bridging {n} raw 608x456 frames via bidirectional DIS optical flow.", flush=True)
    return _bridge_dis_raw_608(a, b, n)


class SourceReaderV7:
    """Clean P15 608x456 reader with RAW-domain RIFE Zone-5 bridge substitution."""

    def __init__(self, p15: str, patches: dict, mflags: dict, rife_dir: Path | None = None):
        self.p15, self.patches, self.mflags, self.rife_dir = p15, patches, mflags, rife_dir
        self._bridge: list[np.ndarray] | None = None

    def bridge(self) -> list[np.ndarray]:
        if self._bridge is None:
            a = read_clean_p15_range_608(self.p15, Z5_START - 1, 1, self.patches, self.mflags)[0]
            b = read_clean_p15_range_608(self.p15, Z5_END + 1, 1, self.patches, self.mflags)[0]
            self._bridge = bridge_zone5_raw_608(a, b, Z5_END - Z5_START + 1, self.rife_dir)
        return self._bridge

    def read(self, start: int, count: int) -> list[np.ndarray]:
        buf = read_clean_p15_range_608(self.p15, start, count, self.patches, self.mflags)
        for i in range(count):
            fn = int(np.clip(start + i, 0, TOTAL_FRAMES - 1))
            if Z5_START <= fn <= Z5_END:
                buf[i] = self.bridge()[fn - Z5_START].copy()
        return buf


# ==============================================================================
# 3. STAGE 2: FLASHVSR-v1.1 FULL (WAN2.1 1.3B 3D VIDEO DIT + WAN2.1 VAE)
# ==============================================================================
def wavelet_color_lock_np(rest_f32: np.ndarray, ref_f32: np.ndarray, sigma: float = 22.0) -> np.ndarray:
    return np.clip(
        (rest_f32 - cv2.GaussianBlur(rest_f32, (0, 0), sigma)) + cv2.GaussianBlur(ref_f32, (0, 0), sigma),
        0.0, 255.0,
    )


class FlashVSRFullEngine:
    """
    Exact ZERO-CROP 1280x960 FlashVSR-v1.1 3D Video DiT Engine:
      - Reflect-pads 1280x960 -> 1280x1024 (exact x128!), runs FlashVSR-v1.1 full (Wan2.1 VAE) or tiny,
        crops exact [32:992, :] -> 1280x960, applies local wavelet color lock!
      - Processes arbitrary sequences in causal overlapping sliding windows (8-frame warmup) -> ZERO seams!
      - Auto VRAM scaling: untiled on A100 (>=36GB), 2x2 cosine-feathered tiled DiT on L4/<=24GB!
    """

    def __init__(self, flashvsr_repo: Path, model_dir: Path, mode: str = "full"):
        self.repo = flashvsr_repo
        self.model_dir = model_dir
        self.mode = mode  # "full" (Wan2.1 VAE) or "tiny" (TCDecoder)
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        self.use_tiled_dit = (self.vram_gb < 36.0)
        # Always use generous VAE tiling (zero seams, 3x lower peak VRAM/RAM on 60+ frame 1280x1024 windows!)
        self.use_tiled_vae = True
        self.vae_tile = (64, 64) if self.vram_gb >= 70.0 else ((48, 48) if self.vram_gb >= 36.0 else (34, 34))
        self.vae_stride = (32, 32) if self.vram_gb >= 70.0 else ((24, 24) if self.vram_gb >= 36.0 else (18, 16))
        # Window payload size (excluding 8f warmup): tuned for rock-solid speed & RAM safety
        self.win_payload = 53 if self.vram_gb >= 70.0 else (45 if self.vram_gb >= 36.0 else 29)
        self.pipe = None

    def _ensure_loaded(self):
        if self.pipe is not None:
            return
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))
        from src import FlashVSRFullPipeline, FlashVSRTinyPipeline, ModelManager
        from src.models import wan_video_dit
        from src.models.TCDecoder import build_tcdecoder
        from src.models.utils import Causal_LQ4x_Proj

        # Auto-select sparse_sageattn (Triton, preinstalled on Colab A100) unless block_sparse_attn wheel exists
        wan_video_dit.USE_BLOCK_ATTN = bool(getattr(wan_video_dit, "BLOCK_ATTN_AVAILABLE", False))

        ckpt = str(self.model_dir / "diffusion_pytorch_model_streaming_dmd.safetensors")
        vae = str(self.model_dir / "Wan2.1_VAE.pth")
        lq = str(self.model_dir / "LQ_proj_in.ckpt")
        tcd = str(self.model_dir / "TCDecoder.ckpt")
        # posi_prompt.pth lives in repo/models/ or model_dir/
        prompt = self.model_dir / "posi_prompt.pth"
        if not prompt.exists():
            prompt = self.repo / "models" / "posi_prompt.pth"
        assert Path(ckpt).exists() and Path(lq).exists() and prompt.exists(), f"Incomplete FlashVSR weights in {self.model_dir}"

        t0 = time.time()
        print(f"[V7.0 FlashVSR-v1.1] Loading mode={self.mode} | tiled_dit={self.use_tiled_dit} | tiled_vae={self.use_tiled_vae} | win={self.win_payload}f ...", flush=True)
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
        print(f"[V7.0 FlashVSR-v1.1] Ready in {time.time() - t0:.1f}s!", flush=True)

    def offload(self):
        if self.pipe is not None:
            try:
                self.pipe.offload_model(keep_vae=False)
            except Exception:
                pass
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _run_window(self, frames_608: list[np.ndarray]) -> list[np.ndarray]:
        self._ensure_loaded()
        N = len(frames_608)
        N_pad = 21 if N < 21 else ((N - 5 + 7) // 8) * 8 + 5
        F_tot = N_pad + 4  # exact 8k+1 -> outputs exact N_pad frames!

        seq = []
        for i in range(F_tot):
            im = frames_608[min(i, N - 1)]
            up = cv2.resize(im, (1280, 960), interpolation=cv2.INTER_LANCZOS4)
            pad = cv2.copyMakeBorder(up, 32, 32, 0, 0, cv2.BORDER_REFLECT_101)  # 1024x1280
            rgb = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            seq.append(torch.from_numpy(rgb * 2.0 - 1.0).permute(2, 0, 1).to(torch.bfloat16))
        lq_full = torch.stack(seq, dim=1).unsqueeze(0)  # (1, 3, F_tot, 1024, 1280)

        if not self.use_tiled_dit:
            out_c = self.pipe(
                prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0,
                tiled=self.use_tiled_vae, tile_size=self.vae_tile, tile_stride=self.vae_stride,
                LQ_video=lq_full.cuda(), num_frames=F_tot, height=1024, width=1280,
                is_full_block=False, if_buffer=True, topk_ratio=2.0 * 768 * 1280 / (1024 * 1280),
                kv_ratio=3.0, local_range=11, color_fix=False, unload_dit=(self.vram_gb < 55.0),
            )
            vid = ((out_c[:, :N].float().permute(1, 2, 3, 0).cpu() + 1.0) * 0.5).clamp(0, 1).numpy()
            del out_c
            gc.collect()
        else:
            xs = [(0, 768), (512, 1280)]
            ys = [(0, 640), (384, 1024)]
            canvas = np.zeros((N, 1024, 1280, 3), dtype=np.float32)
            wsum = np.zeros((N, 1024, 1280, 1), dtype=np.float32)
            for y0, y1 in ys:
                for x0, x1 in xs:
                    th, tw = y1 - y0, x1 - x0
                    lq_t = lq_full[:, :, :, y0:y1, x0:x1].cuda()
                    out_t = self.pipe(
                        prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0,
                        tiled=True, tile_size=(34, 34), tile_stride=(18, 16),
                        LQ_video=lq_t, num_frames=F_tot, height=th, width=tw,
                        is_full_block=False, if_buffer=True, topk_ratio=2.0 * 768 * 1280 / (th * tw),
                        kv_ratio=3.0, local_range=11, color_fix=False, unload_dit=True,
                    )
                    tile_np = ((out_t[:, :N].float().permute(1, 2, 3, 0).cpu() + 1.0) * 0.5).clamp(0, 1).numpy()
                    del lq_t, out_t
                    torch.cuda.empty_cache()
                    wy = np.ones(th, dtype=np.float32)
                    wx = np.ones(tw, dtype=np.float32)
                    ov = 128
                    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ov, dtype=np.float32))
                    if y0 > 0:
                        wy[:ov] = ramp
                    if y1 < 1024:
                        wy[-ov:] = ramp[::-1]
                    if x0 > 0:
                        wx[:ov] = ramp
                    if x1 < 1280:
                        wx[-ov:] = ramp[::-1]
                    m = (wy[:, None] * wx[None, :])[None, ..., None]
                    canvas[:, y0:y1, x0:x1, :] += tile_np * m
                    wsum[:, y0:y1, x0:x1, :] += m
            vid = canvas / np.maximum(wsum, 1e-5)

        del lq_full
        torch.cuda.empty_cache()

        outs = []
        for i in range(N):
            crop = (vid[i, 32:992, :, :] * 255.0).astype(np.float32)
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            ref_up = cv2.resize(frames_608[i], (1280, 960), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            outs.append(wavelet_color_lock_np(bgr, ref_up, sigma=22.0).round().astype(np.uint8))
        return outs

    def process_sequence(self, frames_608: list[np.ndarray], lead_warmup: int = 0) -> list[np.ndarray]:
        """Process a full chunk in sliding causal overlapping windows; strips `lead_warmup` prefix frames."""
        total = len(frames_608)
        payload = total - lead_warmup
        results: list[np.ndarray] = []
        pos = lead_warmup
        while pos < total:
            w_end = min(total, pos + self.win_payload)
            w_pre = min(8, pos)  # 8 real causal warmup frames before every window!
            sub_in = frames_608[pos - w_pre:w_end]
            sub_out = self._run_window(sub_in)
            results.extend(sub_out[w_pre:])
            pos = w_end
        assert len(results) == payload
        return results


# ==============================================================================
# 4. DETERMINISTIC 4xNomos8kDAT ANCHOR ENGINE
# ==============================================================================
def _make_cosine_feather_2d(h: int, w: int, ov: int) -> torch.Tensor:
    wy = torch.ones(h, dtype=torch.float32)
    wx = torch.ones(w, dtype=torch.float32)
    ramp = (0.5 - 0.5 * torch.cos(torch.linspace(0.0, float(np.pi), ov))).clamp(min=0.05)
    wy[:ov] = ramp
    wy[-ov:] = ramp.flip(0)
    wx[:ov] = ramp
    wx[-ov:] = ramp.flip(0)
    return (wy[:, None] * wx[None, :])[None, None]


class DeterministicDATEngine:
    def __init__(self, dat_weight: Path | None):
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        self.model = None
        self.feather = None
        if dat_weight and dat_weight.exists():
            print(f"[V7.0 DAT Anchor] Loading 4xNomos8kDAT: {dat_weight}", flush=True)
            self.model = spandrel.ModelLoader().load_from_file(str(dat_weight)).cpu().eval()
            self.tile = 384 if self.vram_gb >= 36.0 else 256
            self.ov = 32
            self.feather = _make_cosine_feather_2d(self.tile * 4, self.tile * 4, self.ov * 4)

    def to(self, device: str):
        if self.model is not None:
            self.model.to(device)
            if self.feather is not None:
                self.feather = self.feather.to(device)

    @torch.no_grad()
    def run_1280(self, bgr_608: np.ndarray) -> np.ndarray:
        if self.model is None:
            up = cv2.resize(bgr_608, (1280, 960), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
            return np.clip(up + 0.25 * np.clip(up - cv2.GaussianBlur(up, (0, 0), 1.3), -14, 14), 0, 255).round().astype(np.uint8)
        rgb = cv2.cvtColor(bgr_608, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
        _, _, h, w = t.shape
        ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
        t_pad = F.pad(t, (0, pw, 0, ph), mode="reflect")
        if getattr(self, "v89", False):
            sr4 = self._tiles_v89(t_pad)
        else:
            sr4 = self._tiles_legacy(t_pad)
        sr4 = sr4[:, :, :h * 4, :w * 4]
        sr1280 = F.interpolate(sr4, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        return cv2.cvtColor((sr1280[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

    def _tiles_v89(self, t_pad):
        """Use identical tile boundaries on L4 and A100. Reduce only batch size on OOM."""
        if t_pad.shape != (1, 3, 480, 608):
            raise ValueError(f"Expected reflected 608×480 RGB input, got {tuple(t_pad.shape)}")
        th, tw, overlap = 256, 320, 32
        origins = [(0, 0), (288, 0), (0, 224), (288, 224)]
        if self.feather is None or self.feather.shape[-2:] != (th * 4, tw * 4):
            self.feather = _make_cosine_feather_2d(th * 4, tw * 4, overlap * 4).to(t_pad.device)
        out = t_pad.new_zeros((1, 3, 480 * 4, 608 * 4), dtype=torch.float32)
        wsum = torch.zeros_like(out[:, :1])
        tiles = torch.cat([t_pad[:, :, y:y + th, x:x + tw] for x, y in origins])
        i = 0
        batch = getattr(self, "_dat_batch", 4)
        while i < len(origins):
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=t_pad.is_cuda):
                    # Spandrel can return an inference tensor, so clamp out of place.
                    pred = self.model(tiles[i:i + batch]).float().clamp(0, 1)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
                self._dat_batch = batch
                print(f"[V8.9 DAT] Retrying the same tiles at batch size {batch}", flush=True)
            else:
                for j, (x, y) in enumerate(origins[i:i + batch]):
                    sy, sx = slice(4 * y, 4 * (y + th)), slice(4 * x, 4 * (x + tw))
                    out[:, :, sy, sx].addcmul_(pred[j:j + 1], self.feather)
                    wsum[:, :, sy, sx] += self.feather
                del pred
                i += batch
                continue
            # Release the failed forward pass after leaving the exception handler.
            torch.cuda.empty_cache()
        return out.div_(wsum.clamp_min_(1e-5))

    def _tiles_legacy(self, t_pad):
        _, c, hp, wp = t_pad.shape
        tile, step = self.tile, self.tile - self.ov
        ys = sorted(set(list(range(0, max(1, hp - tile + 1), step)) + [max(0, hp - tile)]))
        xs = sorted(set(list(range(0, max(1, wp - tile + 1), step)) + [max(0, wp - tile)]))
        out = torch.zeros((1, c, hp * 4, wp * 4), device="cuda", dtype=torch.float32)
        wsum = torch.zeros((1, 1, hp * 4, wp * 4), device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for y0 in ys:
                for x0 in xs:
                    th, tw = min(tile, hp - y0), min(tile, wp - x0)
                    po = self.model(t_pad[:, :, y0:y0 + th, x0:x0 + tw]).float().clamp(0.0, 1.0)
                    fe = self.feather[..., :th * 4, :tw * 4]
                    out[:, :, y0 * 4:(y0 + th) * 4, x0 * 4:(x0 + tw) * 4] += po * fe
                    wsum[:, :, y0 * 4:(y0 + th) * 4, x0 * 4:(x0 + tw) * 4] += fe
        return out / wsum.clamp(min=1e-5)


# ==============================================================================
# 5. UNIFIED 19-CLASS SEMANTIC HEAD+HAIR+GLASSES PARSER (ParseNet GPU / BiSeNet ONNX)
# ==============================================================================
class UnifiedFaceParser:
    """
    Semantic 19-class head/face/hair/glasses/ear parser supporting:
      1) KEEP facelib ParseNet (`parsing_parsenet.pth` on PyTorch GPU) — exact CelebA-PSFRGAN indices:
         1..15 = skin/nose/glasses/eyes/brows/ears/mouth/lips/hair/hat/earring; 17 = neck; 0 = bg; 18 = cloth.
      2) BiSeNet-ResNet34 ONNX (`bisenet_resnet_34.onnx`) — CelebAMask indices:
         1..13, 17, 18 = face/hair/glasses; 14 = neck; 0 = bg; 16 = cloth.
      3) Fallback smooth anatomical superellipse if neither weight exists.
    """

    def __init__(self, keep_repo: Path | None = None, parsenet_weight: Path | None = None,
                 bisenet_onnx: Path | None = None):
        self.kind = "ellipse"
        self.net = None
        self.ort_sess = None
        if keep_repo and parsenet_weight and parsenet_weight.exists():
            try:
                _install_keep_shims(keep_repo)
                if str(keep_repo) not in sys.path:
                    sys.path.insert(0, str(keep_repo))
                from facelib.parsing.parsenet import ParseNet

                net = ParseNet(in_size=512, out_size=512, parsing_ch=19)
                sd = _torch_load_compat(parsenet_weight, map_location="cpu")
                net.load_state_dict(sd, strict=True)
                self.net = net.eval().cuda()
                self.kind = "parsenet"
                print(f"[V7.0 FaceParser] Loaded ParseNet GPU ({parsenet_weight.name})", flush=True)
                return
            except Exception as e:
                print(f"[V7.0 FaceParser] ParseNet load warning ({e}); trying BiSeNet ONNX...", flush=True)

        if bisenet_onnx and bisenet_onnx.exists():
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.ort_sess = ort.InferenceSession(str(bisenet_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            self.ort_in = self.ort_sess.get_inputs()[0].name
            self.kind = "bisenet_onnx"
            print(f"[V7.0 FaceParser] Loaded BiSeNet ONNX ({bisenet_onnx.name})", flush=True)

    @torch.no_grad()
    def _parse_seg_512(self, bgr_512: np.ndarray) -> tuple[np.ndarray | None, tuple, int, int]:
        if self.kind == "ellipse":
            return None, (), -1, -1
        if self.kind == "parsenet":
            rgb = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy((rgb - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0).cuda()
            out = self.net(t)[0]
            seg = out.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
            return seg, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), 17, 18
        rgb = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
        inp = (np.transpose(rgb, (2, 0, 1))[None] - mean) / std
        out = self.ort_sess.run(None, {self.ort_in: inp})[0]
        seg = np.argmax(out[0], axis=0).astype(np.uint8)
        return seg, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18), 14, 16

    @torch.no_grad()
    def head_mask_512(self, bgr_512: np.ndarray, anchor_512: np.ndarray | None = None, feather_px: float = 5.5) -> np.ndarray:
        seg, head_classes, neck_cls, cloth_cls = self._parse_seg_512(bgr_512)
        if seg is None:
            yy, xx = np.mgrid[:512, :512].astype(np.float32)
            d = ((np.abs(xx - 256.0) / 185.0) ** 2.6 + (np.abs(yy - 266.0) / 212.0) ** 2.6) ** (1.0 / 2.6)
            return cv2.GaussianBlur(np.clip((1.0 - d) * 4.5 + 0.5, 0.0, 1.0), (0, 0), 14.0).astype(np.float32)

        head_bin = np.isin(seg, head_classes).astype(np.uint8)
        neck_bin = ((seg == neck_cls) & (np.arange(512)[:, None] < 435)).astype(np.uint8)
        head_bin = cv2.morphologyEx(head_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        head_dil = cv2.dilate(head_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

        border = np.ones((512, 512), dtype=np.float32)
        border[:14, :] = border[-14:, :] = border[:, :14] = border[:, -14:] = 0.0
        border = cv2.GaussianBlur(border, (0, 0), 7.0)

        head_f = head_dil.astype(np.float32)
        if neck_bin.any():
            head_f = np.maximum(head_f, cv2.GaussianBlur(neck_bin.astype(np.float32), (0, 0), 9.0) * 0.55)
        mask = np.clip(cv2.GaussianBlur(head_f, (0, 0), feather_px) * border, 0.0, 1.0).astype(np.float32)

        # Raw-anchor foreground cloth exclusion (prevents restored chin/cheek bleeding onto waving sleeves!)
        if anchor_512 is not None and cloth_cls >= 0:
            seg_raw, _, _, _ = self._parse_seg_512(anchor_512)
            if seg_raw is not None:
                raw_cloth = (seg_raw == cloth_cls).astype(np.float32)
                if float(raw_cloth.sum()) > 1200.0:
                    cloth_soft = cv2.GaussianBlur(cv2.dilate(raw_cloth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 5.0)
                    mask = mask * (1.0 - 0.92 * np.clip(cloth_soft, 0.0, 1.0))
        return mask.astype(np.float32)


# ==============================================================================
# 6. STAGE 3: KEEP (ECCV 2024 KALMAN TEMPORAL VIDEO FACE SR) + CODEFORMER FALLBACK
# ==============================================================================
class KeepVideoFaceRestorer:
    """
    True Temporal Video Face Super-Resolution Engine:
      - Primary (Colab A100): jnjaby/KEEP (ECCV 2024) — Kalman recurrent feature propagation +
        GMFlow optical flow + Cross-Frame Attention + Controllable Feature Transformation (net.cond)!
      - Automatic Fallback (local/offline): Adaptive CodeFormer (same VQGAN+Transformer family).
    """

    def __init__(self, keep_repo: Path | None, keep_weight: Path | None, gmflow_weight: Path | None,
                 codeformer_weight: Path | None = None):
        self.kind = "none"
        self.model = None
        self.vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        # Safe FP32 GMFlow+VQGAN batch length (keeps peak VRAM < 8GB on L4 and < 14GB on A100!)
        self.max_len = 14 if self.vram_gb >= 36.0 else 8

        if keep_repo and keep_weight and keep_weight.exists() and gmflow_weight and gmflow_weight.exists():
            _install_keep_shims(keep_repo)
            if str(keep_repo) not in sys.path:
                sys.path.insert(0, str(keep_repo))
            # Patch torch.load inside gmflow_arch for PyTorch 2.6 weights_only default
            orig_load = torch.load
            torch.load = lambda *args, **kw: orig_load(*args, **{**kw, "weights_only": False})
            try:
                from basicsr.archs.keep_arch import KEEP

                net = KEEP(
                    img_size=512, emb_dim=256, dim_embd=512, n_head=8, n_layers=9,
                    codebook_size=1024, cft_list=["16", "32", "64"],
                    kalman_attn_head_dim=48, num_uncertainty_layers=3,
                    cfa_list=["16", "32"], cfa_nhead=4, cfa_dim=256, cond=1.0,
                    flownet_path=str(gmflow_weight),
                )
                ckpt = _torch_load_compat(keep_weight, map_location="cpu")
                sd = ckpt["params_ema"] if "params_ema" in ckpt else ckpt
                net.load_state_dict(sd, strict=True)
            finally:
                torch.load = orig_load
            self.model = net.eval().cpu()
            self.kind = "keep"
            print(f"[V7.0 VideoFace] Loaded KEEP ECCV-2024 Kalman Video Face SR ({keep_weight.name}) | max_len={self.max_len}", flush=True)
            return

        if codeformer_weight and codeformer_weight.exists():
            try:
                import spandrel_extra_arches
                try:
                    spandrel.MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)
                except Exception:
                    pass
            except Exception:
                pass
            desc = spandrel.ModelLoader(device="cpu").load_from_file(str(codeformer_weight))
            self.model = desc.model.eval().cpu()
            self.kind = "codeformer"
            print(f"[V7.0 VideoFace] Loaded Adaptive CodeFormer fallback ({codeformer_weight.name})", flush=True)

    def to(self, device: str):
        if self.model is not None:
            self.model.to(device)

    @torch.no_grad()
    def restore_track_512(self, track_bgr_512: list[np.ndarray], median_fw_608: float) -> list[np.ndarray]:
        """Restore a continuous aligned 512x512 face track [T] with temporal Kalman propagation & overlap blend."""
        T = len(track_bgr_512)
        if self.model is None or T == 0:
            return [im.copy() for im in track_bgr_512]

        if self.kind == "keep":
            # Smooth controllable fidelity (CFT net.cond): medium(40px)->0.70, closeup(>=90px)->0.92
            cond_w = float(np.clip(0.68 + 0.24 * ((median_fw_608 - 38.0) / 55.0), 0.65, 0.94))
            self.model.cond = cond_w
            # Stack (1, T, 3, 512, 512) RGB in [-1, 1]
            arr = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0 for im in track_bgr_512], axis=0)
            seq_t = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0)  # (1, T, 3, 512, 512)

            if T == 1:
                x = seq_t[:, [0, 0]].cuda()
                out = self.model(x, need_upscale=False)[:, 0:1].float().cpu()
                rgb = ((out[0, 0].permute(1, 2, 0).clamp(-1, 1).numpy() + 1.0) * 127.5).round().astype(np.uint8)
                return [cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)]

            # Overlapping temporal windows (overlap=2f with linear crossfade -> ZERO window boundary jump!)
            ov = 2
            stride = max(2, self.max_len - ov)
            acc = np.zeros((T, 512, 512, 3), dtype=np.float32)
            wsum = np.zeros((T, 1, 1, 1), dtype=np.float32)
            s = 0
            while s < T:
                e = min(T, s + self.max_len)
                if e - s == 1 and s > 0:
                    s = max(0, e - 2)
                chunk_gpu = seq_t[:, s:e].cuda()
                out_gpu = self.model(chunk_gpu, need_upscale=False).float().clamp(-1.0, 1.0)
                out_np = ((out_gpu[0].permute(0, 2, 3, 1).cpu().numpy() + 1.0) * 127.5)  # (L, 512, 512, 3) RGB
                L = e - s
                wt = np.ones((L, 1, 1, 1), dtype=np.float32)
                if s > 0 and L > ov:
                    wt[:ov, 0, 0, 0] = np.linspace(0.25, 1.0, ov, dtype=np.float32)
                if e < T and L > ov:
                    wt[-ov:, 0, 0, 0] = np.linspace(1.0, 0.25, ov, dtype=np.float32)
                acc[s:e] += out_np * wt
                wsum[s:e] += wt
                del chunk_gpu, out_gpu
                torch.cuda.empty_cache()
                if e >= T:
                    break
                s += stride
            res_rgb = np.clip(acc / np.maximum(wsum, 1e-5), 0.0, 255.0).round().astype(np.uint8)
            return [cv2.cvtColor(res_rgb[i], cv2.COLOR_RGB2BGR) for i in range(T)]

        # CodeFormer fallback (adaptive fidelity w)
        w_cf = float(np.clip(0.50 + 0.25 * ((median_fw_608 - 38.0) / 55.0), 0.48, 0.76))
        outs = []
        for im in track_bgr_512:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t_in = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda() - 0.5) / 0.5
            with torch.amp.autocast("cuda", dtype=torch.float16):
                try:
                    o = self.model(t_in, weight=w_cf, adain=True)
                except TypeError:
                    o = self.model(t_in, w=w_cf, adain=True)
                if isinstance(o, (tuple, list)):
                    o = o[0]
            o_u8 = np.clip(np.round((o[0].float().clamp(-1, 1).permute(1, 2, 0).cpu().numpy() * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
            outs.append(cv2.cvtColor(o_u8, cv2.COLOR_RGB2BGR))
        return outs


# ==============================================================================
# 7. CONTINUOUS MULTI-PERFORMER FACE TRACK BUILDER + V7 3-GUARD LOCK + COMPOSITOR
# ==============================================================================
def _luma(x: np.ndarray) -> np.ndarray:
    return 0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2]


def _estimate_affine_512(kps_1280: np.ndarray) -> np.ndarray:
    M, _ = cv2.estimateAffinePartial2D(kps_1280.astype(np.float32), FFHQ_DST_512, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(kps_1280.astype(np.float32), FFHQ_DST_512)
    return M


def _landmark_expression_metrics(pts_a: np.ndarray, pts_b: np.ndarray) -> tuple[float, float]:
    def mar(p):
        w = np.linalg.norm(p[54] - p[48]) + 1e-5
        h = 0.5 * (np.linalg.norm(p[51] - p[57]) + np.linalg.norm(p[62] - p[66]))
        return float(h / w)
    def ear(p):
        el = (np.linalg.norm(p[37] - p[41]) + np.linalg.norm(p[38] - p[40])) / (2.0 * np.linalg.norm(p[36] - p[39]) + 1e-5)
        er = (np.linalg.norm(p[43] - p[47]) + np.linalg.norm(p[44] - p[46])) / (2.0 * np.linalg.norm(p[42] - p[45]) + 1e-5)
        return float(0.5 * (el + er))
    return abs(mar(pts_a) - mar(pts_b)), abs(ear(pts_a) - ear(pts_b))


def v7_polarity_safe_face_fuse(rest_512: np.ndarray, anchor_512: np.ndarray, fw_608: float,
                               mar_diff: float = 0.0, ear_diff: float = 0.0,
                               is_snow_zone: bool = False) -> tuple[np.ndarray, float]:
    """
    V7 Polarity-Safe Dual-Band Frequency Fusion (fixes V6's blurry energy-ratio veto!):
      - Macro band (sigma=14px@512): softly locks macro shading, cheek/jaw shape, mouth-cavity depth to real DAT pixels.
      - Fine detail band (<14px@512): keeps 80-96% of KEEP's crisp temporally-propagated hair/eyelash/skin pores;
        ONLY damps opposite-polarity contradictions (NCC < 0.02 where raw has strong gradient) & expression drift!
    """
    r = rest_512.astype(np.float32)
    a = anchor_512.astype(np.float32)
    sigma = 14.0
    lr = cv2.GaussianBlur(r, (0, 0), sigma)
    la = cv2.GaussianBlur(a, (0, 0), sigma)
    hr = r - lr
    ha = a - la

    expr_pen = float(np.clip(max(0.0, mar_diff - 0.04) * 3.0 + max(0.0, ear_diff - 0.03) * 2.0, 0.0, 0.65))
    macro_anchor_w = float(np.clip(0.48 + 0.35 * expr_pen + (0.12 if is_snow_zone else 0.0), 0.45, 0.90))
    l_fused = la * macro_anchor_w + lr * (1.0 - macro_anchor_w)

    yr = cv2.GaussianBlur(_luma(hr), (0, 0), 1.2)
    ya = cv2.GaussianBlur(_luma(ha), (0, 0), 1.2)
    s2 = 9.0
    er = cv2.GaussianBlur(yr * yr, (0, 0), s2)
    ea = cv2.GaussianBlur(ya * ya, (0, 0), s2)
    cc = cv2.GaussianBlur(yr * ya, (0, 0), s2)
    ncc = cc / np.sqrt(er * ea + 1e-3)

    has_real_struct = np.clip((np.sqrt(ea) - 4.5) / 8.0, 0.0, 1.0)
    contradict = np.clip((0.02 - ncc) / 0.40, 0.0, 1.0) * has_real_struct

    base_gain = float(np.clip(0.82 + 0.14 * ((fw_608 - 38.0) / 55.0), 0.80, 0.96)) * (1.0 - 0.50 * expr_pen)
    if is_snow_zone:
        base_gain *= 0.85
    w = cv2.GaussianBlur((base_gain * (1.0 - 0.75 * contradict)).astype(np.float32), (0, 0), 2.0)
    hp_fused = ha * (1.0 - w[..., None]) + hr * w[..., None]
    fused = np.clip(l_fused + hp_fused, 0.0, 255.0).round().astype(np.uint8)
    return fused, float(w.mean())


def _match_lab_color_natural(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray,
                             strength: float = 0.82, face_size_px: float = 120.0) -> np.ndarray:
    m = mask > 0.35
    if int(np.sum(m)) < 100:
        return src_bgr
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = s_lab.copy()
    for c in range(3):
        sm, ss = float(s_lab[..., c][m].mean()), float(s_lab[..., c][m].std()) + 1e-5
        rm, rs = float(r_lab[..., c][m].mean()), float(r_lab[..., c][m].std()) + 1e-5
        if c == 1 and face_size_px < 100.0:
            rm = max(rm, 133.0)
        sc = float(np.clip(rs / ss, 0.90, 1.14) if c == 0 else np.clip(rs / ss, 0.74, 1.12))
        matched = (s_lab[..., c] - sm) * sc + rm
        out[..., c] = (1.0 - strength) * s_lab[..., c] + strength * matched
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _compute_occlusion_guard(orig_512: np.ndarray, rest_512: np.ndarray,
                             thresh: float = 24.0, scale: float = 14.0) -> np.ndarray:
    """
    Macro LAB Bidirectional Occluder Guard (zero bright-glare speck holes!):
      1) Protects dark/cool foreground cloth (e.g., Hu Yumin navy sleeve over Gu Linduo at f17480)
      2) Protects bright/cool white-lavender foreground cloth (e.g., Cheng Xuewen white sleeve over Hu Yumin at f11250)
    """
    o_lab = cv2.cvtColor(cv2.GaussianBlur(orig_512, (0, 0), 20.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(cv2.GaussianBlur(rest_512, (0, 0), 20.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    # Dark/cool or green occluder
    dl_dark = np.maximum(0.0, r_lab[..., 0] - o_lab[..., 0])
    db_cool = np.maximum(0.0, r_lab[..., 2] - o_lab[..., 2]) * 1.65
    da_green = np.maximum(0.0, r_lab[..., 1] - o_lab[..., 1]) * 1.45
    # Bright cool-white/lavender sleeve occluder (high L AND noticeably cooler/less warm than skin!)
    cool_shift = np.clip((r_lab[..., 2] - o_lab[..., 2] - 4.0) / 10.0, 0.0, 1.0)
    dl_white_sleeve = np.maximum(0.0, o_lab[..., 0] - r_lab[..., 0] - 14.0) * (0.45 + 1.35 * cool_shift)
    diff = np.sqrt(dl_dark * dl_dark + db_cool * db_cool + da_green * da_green + dl_white_sleeve * dl_white_sleeve)
    guard = np.exp(-0.5 * (np.maximum(0.0, diff - thresh) / max(scale, 1.0)) ** 2)
    return np.clip(cv2.GaussianBlur(guard.astype(np.float32), (0, 0), 9.0), 0.0, 1.0)


def _despill_curtain_halo_collar(comp: np.ndarray, head_alpha: np.ndarray, face_px: float, roi_xyxy: tuple) -> None:
    """Clean 2..10px muddy beige-green VHS halo immediately outside head silhouette against teal-green curtain."""
    x0, y0, x1, y1 = roi_xyxy
    H, W = comp.shape[:2]
    pad = max(14, int(round(face_px * 0.22)))
    rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return
    patch = comp[ry0:ry1, rx0:rx1]
    ap = head_alpha[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(np.clip(patch, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    b_ch, g_ch, r_ch = patch[..., 0], patch[..., 1], patch[..., 2]
    is_curt = (hsv[..., 0] >= 68) & (hsv[..., 0] <= 104) & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 55) & (g_ch > r_ch + 20.0) & (ap < 0.08)
    if int(is_curt.sum()) < 40:
        return
    cr = int(np.clip(round(face_px * 0.075), 4, 11))
    hc = (ap > 0.35).astype(np.uint8)
    dil = cv2.dilate(hc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cr + 1, 2 * cr + 1)), iterations=1)
    collar = (dil > 0) & (ap < 0.55)
    if not np.any(collar):
        return
    cmf = is_curt.astype(np.float32)
    sx, sy = max(7.0, cr * 1.35), max(3.5, cr * 0.55)
    wb = cv2.GaussianBlur(cmf, (0, 0), sigmaX=sx, sigmaY=sy)
    cref = np.stack([cv2.GaussianBlur(patch[..., c] * cmf, (0, 0), sigmaX=sx, sigmaY=sy) / np.maximum(wb, 1e-4) for c in range(3)], axis=-1)
    ys_h = np.where(hc > 0)[0]
    if len(ys_h) == 0:
        return
    y_bot = int(np.percentile(ys_h, 88))
    above_sh = np.clip((y_bot - np.arange(patch.shape[0])[:, None]) / max(8.0, face_px * 0.12), 0.0, 1.0)
    not_dark = ~((b_ch > g_ch + 8.0) & (g_ch < 130.0))
    not_white = ~((r_ch > 165.0) & (g_ch > 165.0) & (b_ch > 165.0) & (np.abs(g_ch - r_ch) < 22.0))
    prox = np.clip((wb - 0.18) / 0.35, 0.0, 1.0)
    cf = cv2.GaussianBlur((collar.astype(np.float32) * (1.0 - np.clip(ap * 1.8, 0.0, 1.0))), (0, 0), 1.6)
    alpha = np.clip(cf * prox * above_sh * not_dark.astype(np.float32) * not_white.astype(np.float32) * 0.78, 0.0, 0.72)[..., None]
    patch[:] = patch * (1.0 - alpha) + cref * alpha


def _v89_phase(prev: np.ndarray, gray: np.ndarray):
    h, w = gray.shape
    size = (w // 2, h // 2)
    a, b = (cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)
            for g in (prev, gray))
    (x, y), response = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(size, cv2.CV_32F))
    return 2.0 * x, 2.0 * y, response


def _v89_pan_shift(prev: np.ndarray, gray: np.ndarray, mad: float, phase=None) -> tuple[float, float] | None:
    """Accept camera motion only if aligning the actual overlap explains the change."""
    if mad <= 2.5:
        return None
    h, w = gray.shape
    dx, dy, response = phase or _v89_phase(prev, gray)
    if not (response >= 0.42 and 0.25 <= np.hypot(dx, dy) <= 48.0):
        return None
    # Compare only the shared field of view. A single moving actor or curtain
    # must not explain a large change on just one side of the image.
    x0, x1 = max(0, int(np.ceil(dx))), min(w, w + int(np.floor(dx)))
    y0, y1 = max(0, int(np.ceil(dy))), min(h, h + int(np.floor(dy)))
    if (x1 - x0) * (y1 - y0) < 0.5 * w * h:
        return None
    aligned = cv2.warpAffine(prev, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h))
    target = gray[y0:y1, x0:x1]
    err = cv2.absdiff(aligned[y0:y1, x0:x1], target)
    if cv2.mean(err)[0] >= min(14.5 if response >= 0.78 else 12.0, 0.62 * mad):
        return None
    if mad > 12.0:
        baseline = cv2.absdiff(prev[y0:y1, x0:x1], target)
        mid = target.shape[1] // 2
        for side in (slice(None, mid), slice(mid, None)):
            if cv2.mean(err[:, side])[0] >= 0.8 * cv2.mean(baseline[:, side])[0]:
                return None
    return dx, dy


def _v89_same_shot(prev, current, phase):
    """A moving actor can invalidate a global shift without causing a scene change."""
    dx, dy, response = phase
    if not (response >= 0.55 and 0.25 <= np.hypot(dx, dy) <= 48.0):
        return False
    # A coherent phase peak is insufficient on repeating curtains. Confirm that
    # the broad layout and color distribution are both nearly unchanged.
    a, b = (cv2.resize(im, (19, 14), interpolation=cv2.INTER_AREA) for im in (prev, current))
    if np.mean(cv2.absdiff(a, b)) >= 12.0:
        return False
    h1, h2 = (cv2.calcHist([im], [0, 1, 2], None, [12] * 3, [0, 256] * 3)
              for im in (prev, current))
    return cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA) < 0.14


def _v89_skin(im, bbox):
    h, w = im.shape[:2]
    x1, y1, x2, y2 = map(round, bbox)
    roi = im[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if x2 <= 0 or y2 <= 0 or not roi.size:
        return False
    if np.percentile(cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)[:, :, 1], 85) >= 134:
        return True
    _, a, b, _ = cv2.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2Lab))
    return a >= 123 and b >= 126


def _v89_matches(active, dets, camera, t):
    """One-to-one assignment over the tracks that existed before this frame."""
    from scipy.optimize import linear_sum_assignment

    if not active or not dets:
        return {}
    cost = np.full((len(dets), len(active)), 1e6)
    for j, tr in enumerate(active):
        left, top, right, bottom = tr["last_bbox"]
        old_width = right - left
        dx, dy = camera[t] - camera[tr["last_t"]]
        cx, cy = (left + right) / 2 + dx, (top + bottom) / 2 + dy
        for i, det in enumerate(dets):
            x1, y1, x2, y2 = map(float, det["bbox"])
            fw = x2 - x1
            distance = np.hypot((x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy)
            if abs(fw - old_width) <= 0.45 * old_width and distance < max(36.0, 0.75 * fw):
                cost[i, j] = distance
    rows, cols = linear_sum_assignment(cost)
    return {i: j for i, j in zip(rows, cols) if cost[i, j] < 1e6}


def build_continuous_face_tracks(
    fe,
    frames_608: list[np.ndarray],
    min_fw_608: float = 26.0,
    track_score_thresh: float = 0.42,
    *,
    v89: bool = False,
) -> tuple[list[dict], list[bool], list[list[dict]]]:
    """
    Detect all faces across a chunk and link EVERY non-wide performer into smooth continuous tracks:
      - Calibrated empirically on 1987《八仙庆寿》:
          * True wide shots (f1450, f15500): 9-15 faces with max_fw <= 20.5px @608 -> faces untouched DAT!
          * Medium-wide group (f1750 Wang Furen): max_fw=37.0px, others 27-30px -> ALL cleanly restored!
          * track_score_thresh=0.42 eliminates hand/fist/cuff false positives (e.g., f11250 fist scored 0.19-0.21)!
      - Splits on hard cuts (mean_abs_diff > 20.0) or wide shots.
      - V8.9 verifies apparent cuts against measured pan and smooths in camera-relative coordinates.
      - V8.9 interpolates at most three missing frames between detections.
      - Applies bidirectional Gaussian smoothing (sigma=1.5) to each track's 5-pt landmarks -> ZERO jitter!
    """
    N = len(frames_608)
    is_wide_flags: list[bool] = []
    dets_per_frame: list[list[dict]] = []
    tracks: list[dict] = []
    active: list[dict] = []
    prev_gray = None
    camera = np.zeros((N, 2), dtype=np.float32) if v89 else None
    max_step = 4 if v89 else 6

    for t in range(N):
        im = frames_608[t]
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        mad = (float(np.abs(g.astype(np.float32) - prev_gray.astype(np.float32)).mean())
               if prev_gray is not None else 0.0)
        is_cut = mad > 20.0
        if v89 and t:
            phase = _v89_phase(prev_gray, g) if mad > 2.5 else None
            shift = _v89_pan_shift(prev_gray, g, mad, phase)
            if is_cut:
                is_cut = shift is None and not _v89_same_shot(frames_608[t - 1], im, phase)
            camera[t] = camera[t - 1] + (shift or (0, 0))
        prev_gray = g
        if is_cut:
            active = []

        dets_all = fe.detect(im, score_thresh=0.22, multiscale=True)
        if v89:
            dets_all = [d for d in dets_all if float(d["score"]) >= 0.25 and _v89_skin(im, d["bbox"])]
            dets_conf = [d for d in dets_all if float(d["score"]) >= 0.40]
        else:
            dets_conf = [d for d in dets_all if float(d["score"]) >= 0.35]
        dets_per_frame.append(dets_conf)
        widths = [float(d["bbox"][2] - d["bbox"][0]) for d in dets_conf]
        max_fw = max(widths) if widths else 0.0
        med_fw = float(np.median(widths)) if widths else 0.0
        # Calibrated: true wide shots have >=6 faces & max_fw < 25.5px; medium Wang Furen (f1750) has max_fw=37px!
        is_wide = (len(dets_conf) >= 6 and max_fw < 25.5) or (len(dets_conf) >= 8 and med_fw < 22.0)
        if v89 and max_fw >= min_fw_608:
            # A foreground soloist should not vanish when the eighth extra appears.
            is_wide = False
        is_wide_flags.append(is_wide)
        if is_wide:
            active = []
            continue

        valid_dets = [d for d in dets_all if (v89 or float(d["score"]) >= track_score_thresh)
                      and (d["bbox"][2] - d["bbox"][0]) >= min_fw_608]
        if v89:
            active = [tr for tr in active if t - tr["last_t"] <= max_step]
            matches = _v89_matches(active, valid_dets, camera, t)
        used_tr = set()
        for i, d in enumerate(valid_dets):
            bx = [float(v) for v in d["bbox"]]
            if v89:
                best_i = matches.get(i, -1)
                if best_i < 0 and float(d["score"]) < 0.40:
                    continue
            else:
                fw = bx[2] - bx[0]
                cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                best_i, best_dist = -1, 1e9
                for ai, tr in enumerate(active):
                    if ai in used_tr or t - tr["last_t"] > max_step:
                        continue
                    lb = tr["last_bbox"]
                    lcx, lcy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
                    lfw = lb[2] - lb[0]
                    if abs(fw - lfw) / max(lfw, 1.0) > 0.45:
                        continue
                    dist = float(np.hypot(cx - lcx, cy - lcy))
                    if dist < max(36.0, fw * 0.75) and dist < best_dist:
                        best_dist, best_i = dist, ai
            if best_i >= 0:
                used_tr.add(best_i)
                tr = active[best_i]
                tr["obs"][t] = (bx, np.asarray(d["kps"], dtype=np.float32))
                tr["last_t"] = t
                tr["last_bbox"] = bx
            else:
                tr = {"id": len(tracks), "obs": {t: (bx, np.asarray(d["kps"], dtype=np.float32))},
                      "last_t": t, "last_bbox": bx}
                tracks.append(tr)
                active.append(tr)
            if v89:
                tr["max_score"] = max(tr.get("max_score", 0.0), float(d["score"]))
        if not v89:
            active = [tr for tr in active if t - tr["last_t"] <= max_step]

    # Interpolate brief gaps & Gaussian-smooth 5-point landmarks per track!
    final_tracks = []
    for tr in tracks:
        ts = sorted(tr["obs"].keys())
        if v89 and len(ts) <= 1 and tr["max_score"] < 0.65:
            continue
        t0, t1 = ts[0], ts[-1]
        L = t1 - t0 + 1
        kps_seq = np.zeros((L, 5, 2), dtype=np.float32)
        fw_seq = np.zeros((L,), dtype=np.float32)
        obs_arr = np.array(ts, dtype=np.float32) - t0
        obs_kps = np.stack([tr["obs"][t][1] for t in ts], axis=0)
        if v89:
            obs_kps -= camera[ts, None, :]
        obs_fw = np.array([tr["obs"][t][0][2] - tr["obs"][t][0][0] for t in ts], dtype=np.float32)
        grid = np.arange(L, dtype=np.float32)
        fw_seq = np.interp(grid, obs_arr, obs_fw).astype(np.float32)
        for j in range(5):
            for c in range(2):
                kps_seq[:, j, c] = np.interp(grid, obs_arr, obs_kps[:, j, c])
        if L >= 5:
            kps_seq = gaussian_filter1d(kps_seq, sigma=1.5, axis=0, mode="nearest")
            fw_seq = gaussian_filter1d(fw_seq, sigma=1.5, axis=0, mode="nearest")
        if v89:
            kps_seq += camera[t0:t1 + 1, None, :]
        final_tracks.append({
            "id": tr["id"],
            "start": t0,
            "end": t1,
            "kps_608": kps_seq,
            "fw_608": fw_seq,
            "median_fw_608": float(np.median(fw_seq)),
        })
        if v89:
            boxes = np.asarray([tr["obs"][t][0] for t in ts], dtype=np.float32)
            offsets = np.tile(camera[t0:t1 + 1], (1, 2))
            boxes -= offsets[np.asarray(ts) - t0]
            interp = np.column_stack([np.interp(grid, obs_arr, c) for c in boxes.T])
            final_tracks[-1]["bboxes"] = interp.astype(np.float32) + offsets
    return final_tracks, is_wide_flags, dets_per_frame


# ==============================================================================
# 8. MASTER V7.0 ORCHESTRATOR PIPELINE
# ==============================================================================
class V70VideoCinemaPipeline:
    def __init__(
        self,
        ref_dir: Path,
        lut_path: Path,
        dat_weight: Path | None,
        flashvsr_repo: Path | None,
        flashvsr_model_dir: Path | None,
        flashvsr_mode: str,
        keep_repo: Path | None,
        keep_weight: Path | None,
        gmflow_weight: Path | None,
        parsenet_weight: Path | None,
        bisenet_onnx: Path | None,
        codeformer_weight: Path | None,
    ):
        if str(ref_dir) not in sys.path:
            sys.path.insert(0, str(ref_dir))
        from face_engine import FaceEngine

        self.fe = FaceEngine(use_cuda=False)
        self.has_rec = self.fe.rec_sess is not None
        self.has_lmk68 = self.fe.lmk68_sess is not None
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

        self.fvsr = (
            FlashVSRFullEngine(flashvsr_repo, flashvsr_model_dir, mode=flashvsr_mode)
            if (flashvsr_repo and flashvsr_model_dir and flashvsr_model_dir.exists())
            else None
        )
        self.dat = DeterministicDATEngine(dat_weight)
        self.face_restorer = KeepVideoFaceRestorer(keep_repo, keep_weight, gmflow_weight, codeformer_weight)
        self.parser = UnifiedFaceParser(keep_repo, parsenet_weight, bisenet_onnx)
        self.id_rows: list[tuple] = []
        print(
            f"[V7.0 READY] FlashVSR={'ON(' + flashvsr_mode + ')' if self.fvsr else 'OFF(DAT body)'} | "
            f"VideoFace={self.face_restorer.kind} | Parser={self.parser.kind} | "
            f"ArcFace={'ON' if self.has_rec else 'OFF'} | Lmk68={'ON' if self.has_lmk68 else 'OFF'} | "
            f"1987Bank={len(self.ref_1987_bank)} performers",
            flush=True,
        )

    @torch.no_grad()
    def process_chunk(
        self,
        reader: SourceReaderV7,
        snow_set: set[int],
        start_f: int,
        end_f: int,
        return_raw: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Process contiguous chunk [start_f..end_f] inclusive with causal warmup and continuous face tracks."""
        N = end_f - start_f + 1
        lead = 8 if start_f >= 8 else start_f
        # Read [start_f - lead - 2 .. end_f + 2] for 5-frame FB photon fusion across lead + payload!
        raw_ext = reader.read(start_f - lead - 2, N + lead + 4)

        # 1) 5-frame strict FB photon fusion + filmic highlight pre-recovery
        ts0 = time.time()
        print(f"  [Chunk {start_f}..{end_f} ({N}f)] Stage 1/4: 5-frame FB denoise + highlight recovery...", flush=True)
        fused_all: list[np.ndarray] = []
        pre_all: list[np.ndarray] = []
        for i in range(N + lead):
            fused = fuse_5f_strict_fb(self.dis, self.xx6, self.yy6, raw_ext[i:i + 5])
            fused_all.append(fused)
            pre_all.append(universal_filmic_highlight_recovery(fused, is_wide=False))

        fused_pay = fused_all[lead:]
        pre_pay = pre_all[lead:]
        raw_pay = raw_ext[lead + 2:lead + 2 + N]

        # 2) Stage 2: Native 3D Video DiT Super-Resolution (FlashVSR-v1.1 FULL) -> offload cleanly!
        if self.fvsr is not None:
            ts1 = time.time()
            print(f"  [Chunk {start_f}..{end_f}] Stage 2/4: FlashVSR-v1.1 ({self.fvsr.mode})...", flush=True)
            body_1280 = self.fvsr.process_sequence(pre_all, lead_warmup=lead)
            self.fvsr.offload()
            print(f"  [Chunk {start_f}..{end_f}] Stage 2/4 FlashVSR done in {time.time() - ts1:.1f}s", flush=True)
        else:
            body_1280 = None

        # 3) Deterministic 4xNomos8kDAT Real-Pixel Anchor on payload frames
        ts2 = time.time()
        print(f"  [Chunk {start_f}..{end_f}] Stage 3a/4: 4xNomos8kDAT anchor ({N}f)...", flush=True)
        self.dat.to("cuda")
        dat_1280 = [self.dat.run_1280(im) for im in pre_pay]
        self.dat.to("cpu")
        torch.cuda.empty_cache()
        print(f"  [Chunk {start_f}..{end_f}] Stage 3a/4 DAT done in {time.time() - ts2:.1f}s", flush=True)

        if body_1280 is None:
            body_1280 = [im.copy() for im in dat_1280]

        # 4) Build continuous smooth multi-performer face tracks across the chunk!
        ts3 = time.time()
        tracks, is_wide_flags, dets_per_frame = build_continuous_face_tracks(self.fe, fused_pay, min_fw_608=26.0, track_score_thresh=0.42)
        print(f"  [Chunk {start_f}..{end_f}] Stage 3b/4: {len(tracks)} continuous face tracks -> KEEP + 3-Guard Lock...", flush=True)

        # 5) Stage 3: KEEP Temporal Video Face Restoration per track + V7 3-Guard Lock!
        # Store per-frame face paste candidates: frame_idx -> list of (fw1280, inv_M, matched_512, mask_512)
        per_frame_faces: list[list[tuple]] = [[] for _ in range(N)]
        if tracks:
            self.face_restorer.to("cuda")
            for tr in tracks:
                t0, t1 = tr["start"], tr["end"]
                L = t1 - t0 + 1
                crops_anchor: list[np.ndarray] = []
                affines: list[tuple[np.ndarray, np.ndarray]] = []
                for j in range(L):
                    fi = t0 + j
                    kps_1280 = tr["kps_608"][j] * S608
                    M = _estimate_affine_512(kps_1280)
                    inv_M = cv2.invertAffineTransform(M)
                    anc_512 = cv2.warpAffine(
                        np.clip(dat_1280[fi], 0, 255).astype(np.uint8), M, (512, 512),
                        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
                    )
                    crops_anchor.append(anc_512)
                    affines.append((M, inv_M))

                restored_seq = self.face_restorer.restore_track_512(crops_anchor, tr["median_fw_608"])

                for j in range(L):
                    fi = t0 + j
                    fn = start_f + fi
                    fw608 = float(tr["fw_608"][j])
                    fw1280 = fw608 * S608
                    anc_512 = crops_anchor[j]
                    rest_512 = restored_seq[j]
                    _, inv_M = affines[j]
                    is_sp = (fn in snow_set) or (Z5_START <= fn <= Z5_END)

                    # Guard 1: 68-point landmark expression check (MAR & EAR)
                    mar_d, ear_d = 0.0, 0.0
                    if self.has_lmk68:
                        try:
                            mar_d, ear_d = _landmark_expression_metrics(
                                self.fe.get_landmarks_68_on_512(anc_512),
                                self.fe.get_landmarks_68_on_512(rest_512),
                            )
                        except Exception:
                            pass

                    # Guard 2: Polarity-Safe Dual-Band Frequency Fusion (sharp + zero deformation!)
                    fused_512, w_mean = v7_polarity_safe_face_fuse(rest_512, anc_512, fw608, mar_d, ear_d, is_sp)

                    # Guard 3: Dual-Reference ArcFace Identity Gate (vs real DAT anchor + 1987 Performer Bank!)
                    cos_raw, best_pid, best_1987 = None, "", None
                    id_gate = 1.0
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
                            id_gate = float(np.clip((cos_raw - 0.42) / 0.26, 0.0, 1.0))
                            if id_gate < 0.999:
                                fused_512 = np.clip(
                                    fused_512.astype(np.float32) * id_gate + anc_512.astype(np.float32) * (1.0 - id_gate),
                                    0.0, 255.0,
                                ).round().astype(np.uint8)
                        except Exception:
                            pass

                    # Semantic head+hair+glasses parsing mask (triggers raw-cloth parse only when occlusion suspected!)
                    occ_512 = _compute_occlusion_guard(anc_512, fused_512, thresh=22.0, scale=13.0)
                    need_raw_cloth = float(occ_512.min()) < 0.88
                    hmask_512 = self.parser.head_mask_512(
                        fused_512, anchor_512=(anc_512 if need_raw_cloth else None), feather_px=5.5
                    )
                    matched_512 = _match_lab_color_natural(fused_512, anc_512, hmask_512, strength=0.82, face_size_px=fw1280)
                    occ_512 = _compute_occlusion_guard(anc_512, matched_512, thresh=22.0, scale=13.0)
                    mask_512 = hmask_512 * occ_512 * 0.96
                    per_frame_faces[fi].append((fw1280, inv_M, matched_512, mask_512))

                    self.id_rows.append((
                        fn, tr["id"], round(fw608, 1),
                        None if cos_raw is None else round(cos_raw, 4),
                        best_pid, None if best_1987 is None else round(best_1987, 4),
                        round(mar_d, 4), round(ear_d, 4), round(id_gate, 3), round(w_mean, 3),
                    ))
            self.face_restorer.to("cpu")
            torch.cuda.empty_cache()
        print(f"  [Chunk {start_f}..{end_f}] Stage 3b/4 KEEP+Lock done in {time.time() - ts3:.1f}s -> Stage 4/4 Composite & LUT...", flush=True)

        # 6) Per-frame Depth-Sorted Compositing + Non-Face Hand/Finger Guard + Wide-Shot Rule + Cinema Finishing!
        outs: list[np.ndarray] = []
        raws_1280: list[np.ndarray] = []
        for fi in range(N):
            fn = start_f + fi
            comp = body_1280[fi].astype(np.float32)
            dat_im = dat_1280[fi].astype(np.float32)
            dets = dets_per_frame[fi]
            is_wide = is_wide_flags[fi]

            # Build union mask of all detected face boxes
            face_union = np.zeros((960, 1280), dtype=np.float32)
            for d in dets:
                x1, y1, x2, y2 = [float(v) * S608 for v in d["bbox"]]
                cx, cy = 0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1)
                rx, ry = max((x2 - x1) * 0.78, 18.0), max((y2 - y1) * 0.88, 22.0)
                dist = np.hypot((self.xx1280 - cx) / rx, (self.yy1280 - cy) / ry)
                face_union = np.maximum(face_union, cv2.GaussianBlur(np.clip((1.22 - dist) / 0.32, 0.0, 1.0), (0, 0), 3.0))

            # Non-Face Hands & Fingers Real-Structure Guard (prevents FlashVSR from melting/inventing fingers!)
            skin_608 = compute_skin_guard_mask_608(fused_pay[fi])
            skin_1280 = cv2.resize(skin_608, (1280, 960), interpolation=cv2.INTER_LINEAR)
            hand_mask = np.clip(skin_1280 * (1.0 - face_union), 0.0, 1.0)[..., None] * 0.34
            comp = comp * (1.0 - hand_mask) + dat_im * hand_mask

            if is_wide:
                # WIDE SHOT USER RULE: Faces stay 100% deterministic 4xNomos8kDAT real pixels; robes/edges = FlashVSR!
                comp = comp * (1.0 - face_union[..., None]) + dat_im * face_union[..., None]
            else:
                # Any tiny background face (<26px@608) in a non-wide shot also safely uses DAT instead of FlashVSR!
                tiny_mask = np.zeros((960, 1280), dtype=np.float32)
                for d in dets:
                    if (d["bbox"][2] - d["bbox"][0]) < 26.0 or float(d["score"]) < 0.42:
                        x1, y1, x2, y2 = [float(v) * S608 for v in d["bbox"]]
                        cx, cy = 0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1)
                        rx, ry = max((x2 - x1) * 0.75, 16.0), max((y2 - y1) * 0.85, 20.0)
                        dist = np.hypot((self.xx1280 - cx) / rx, (self.yy1280 - cy) / ry)
                        tiny_mask = np.maximum(tiny_mask, cv2.GaussianBlur(np.clip((1.22 - dist) / 0.32, 0.0, 1.0), (0, 0), 3.0))
                if float(tiny_mask.max()) > 0.01:
                    comp = comp * (1.0 - tiny_mask[..., None]) + dat_im * tiny_mask[..., None]

                # Back-to-front depth-sorted semantic paste-back of ALL KEEP-restored medium & close-up faces!
                items = sorted(per_frame_faces[fi], key=lambda x: x[0])
                wmasks = [cv2.warpAffine(m512, inv_M, (1280, 960), flags=cv2.INTER_LINEAR, borderValue=0.0)
                          for (_, inv_M, _, m512) in items]
                for idx, (fw1280, inv_M, matched_512, _) in enumerate(items):
                    interp = cv2.INTER_AREA if fw1280 < 160.0 else cv2.INTER_CUBIC
                    rest_full = cv2.warpAffine(matched_512, inv_M, (1280, 960), flags=interp, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                    mf = wmasks[idx].copy()
                    # Foreground shield: larger foreground head shields itself from smaller background face behind it!
                    for fg_i in range(idx + 1, len(items)):
                        if items[fg_i][0] > fw1280 * 1.15:
                            mf *= (1.0 - np.clip(wmasks[fg_i] * 1.6, 0.0, 1.0))
                    comp = comp * (1.0 - mf[..., None]) + rest_full * mf[..., None]
                    ys_m, xs_m = np.where(mf > 0.2)
                    if len(xs_m) > 20:
                        _despill_curtain_halo_collar(comp, mf, fw1280, (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())))

            # Stage 4: Subtle close-up eye clarity + 35mm Kodak grain + pure 65^3 faithful bright-curtain LUT!
            bgr = np.clip(comp, 0.0, 255.0).round().astype(np.uint8)
            dets_1280 = [{"bbox": [float(v) * S608 for v in d["bbox"]],
                          "kps": [[float(kx) * S608, float(ky) * S608] for kx, ky in d["kps"]]} for d in dets]
            bgr = add_soulful_eyes_closeup_only(bgr, dets_1280)
            bgr = add_subtle_35mm_kodak_grain(bgr, sigma=1.6, seed=1987 + fn)

            rgb_e = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_lut = torch.from_numpy(rgb_e).float().cuda() / 255.0
            out_lut = F.grid_sample(self.lut_5d, (t_lut * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                    mode="bilinear", padding_mode="border", align_corners=True)
            out_rgb = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            outs.append(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
            if return_raw:
                raws_1280.append(cv2.resize(raw_pay[fi], (1280, 960), interpolation=cv2.INTER_LANCZOS4))

        gc.collect()
        torch.cuda.empty_cache()
        return outs, raws_1280


# ==============================================================================
# 9. ENCODING, PILOT QA & RESUMABLE 25,701-FRAME FULL MASTER RUNNERS
# ==============================================================================
def _ffmpeg_writer(path: Path, w: int, h: int, crf: int = 13, out_scale: str | None = None):
    vf = "scale=out_color_matrix=bt709:out_range=limited,setsar=1,format=yuv420p"
    if out_scale:
        vf = f"scale={out_scale}:flags=lanczos," + vf
    return sp.Popen([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
        "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", str(path),
    ], stdin=sp.PIPE)


def _count_frames(mp4: Path) -> int:
    if not mp4.exists() or mp4.stat().st_size < 10_000:
        return -1
    try:
        return int(sp.check_output([
            "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", str(mp4),
        ], text=True).strip())
    except Exception:
        return -1


def _label(im: np.ndarray, text: str) -> np.ndarray:
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 36), (12, 16, 22), -1)
    cv2.putText(im, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (120, 255, 210), 2)
    return im


def _write_id_csv(path: Path, rows: list[tuple], tag: str):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as h:
        wr = csv.writer(h)
        if new:
            wr.writerow(["tag", "frame", "track_id", "fw_608", "arcface_cos_raw", "best_1987_ref",
                         "arcface_cos_1987", "mar_diff", "ear_diff", "id_gate", "detail_gain"])
        for r in rows:
            wr.writerow([tag, *r])


def run_pilot(pipe: V70VideoCinemaPipeline, reader: SourceReaderV7, snow_set: set[int],
              out_dir: Path, pilots: list[tuple[str, int, int]]):
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_p = out_dir / "pilot_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
    for name, s, e in pilots:
        v7_mp4 = out_dir / f"{name}_V7.mp4"
        sbs_mp4 = out_dir / f"{name}_RAW_vs_V7.mp4"
        grid_jpg = out_dir / f"{name}_GRID.jpg"
        expect_n = e - s + 1
        if _count_frames(v7_mp4) == expect_n and grid_jpg.exists():
            print(f"[SKIP PILOT] {name} already complete ({expect_n}f)", flush=True)
            continue
        t0 = time.time()
        pipe.id_rows = []
        outs, raws = pipe.process_chunk(reader, snow_set, s, e, return_raw=True)
        n = len(outs)
        enc_v7 = _ffmpeg_writer(v7_mp4, 1280, 960, crf=14)
        enc_sbs = _ffmpeg_writer(sbs_mp4, 2560, 960, crf=17, out_scale="1920:720")
        pick = set(int(round(s + k * (n - 1) / 3.0)) for k in range(4))
        grid_rows = []
        for idx, (o, r) in enumerate(zip(outs, raws)):
            fn = s + idx
            enc_v7.stdin.write(o.tobytes())
            sbs = np.hstack([_label(r, f"RAW clean P15 (Lanczos) f{fn}"), _label(o, f"V7.0 Video SOTA (FlashVSR+KEEP) f{fn}")])
            enc_sbs.stdin.write(sbs.tobytes())
            if fn in pick:
                grid_rows.append(cv2.resize(sbs, (1600, 600), interpolation=cv2.INTER_AREA))
        for enc in (enc_v7, enc_sbs):
            enc.stdin.close()
            enc.wait()
        if grid_rows:
            cv2.imencode(".jpg", np.vstack(grid_rows), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(out_dir / f"{name}_GRID.jpg"))
        _write_id_csv(out_dir / "identity_log_v7.csv", pipe.id_rows, name)
        c_raw = [r[3] for r in pipe.id_rows if r[3] is not None]
        m_dif = [r[6] for r in pipe.id_rows]
        gates = [r[8] for r in pipe.id_rows]
        summary[name] = {
            "frames": n,
            "sec_per_frame": round((time.time() - t0) / max(n, 1), 3),
            "faces_logged": len(pipe.id_rows),
            "arcface_cos_raw_min": round(min(c_raw), 4) if c_raw else None,
            "arcface_cos_raw_median": round(float(np.median(c_raw)), 4) if c_raw else None,
            "mar_diff_median": round(float(np.median(m_dif)), 4) if m_dif else None,
            "id_gate_median": round(float(np.median(gates)), 3) if gates else None,
            "est_full_25701f_hours": round(((time.time() - t0) / max(n, 1)) * TOTAL_FRAMES / 3600.0, 2),
        }
        # Persist summary incrementally after every single pilot clip (disconnect-proof!)
        sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[V7.0 PILOT] {name}: {summary[name]}", flush=True)
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V7.0 PILOT COMPLETE] -> {out_dir}", flush=True)


def run_full(pipe: V70VideoCinemaPipeline, reader: SourceReaderV7, snow_set: set[int],
             chunks_dir: Path, out_master: Path, stage_dir: Path,
             chunk_size: int = 250, start_chunk: int = 0, end_chunk: int | None = None):
    set_windows_wake_lock(True)
    try:
        chunks_dir.mkdir(parents=True, exist_ok=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        out_master.parent.mkdir(parents=True, exist_ok=True)
        (chunks_dir / "id_logs").mkdir(exist_ok=True)
        n_chunks = (TOTAL_FRAMES + chunk_size - 1) // chunk_size
        hi = n_chunks if end_chunk is None else min(n_chunks, end_chunk)
        t_all = time.time()
        for ci in range(start_chunk, hi):
            c0 = ci * chunk_size
            c1 = min(TOTAL_FRAMES - 1, c0 + chunk_size - 1)
            clen = c1 - c0 + 1
            final = chunks_dir / f"chunk_{ci:03d}.mp4"
            if _count_frames(final) == clen:
                print(f"[SKIP] chunk {ci:03d}/{n_chunks} ({c0}..{c1}) already valid", flush=True)
                continue
            t0 = time.time()
            pipe.id_rows = []
            outs, _ = pipe.process_chunk(reader, snow_set, c0, c1, return_raw=False)
            tmp = stage_dir / f"chunk_{ci:03d}.tmp.mp4"
            enc = _ffmpeg_writer(tmp, 1280, 960, crf=13)
            for im in outs:
                enc.stdin.write(im.tobytes())
            enc.stdin.close()
            rc = enc.wait()
            assert rc == 0 and _count_frames(tmp) == clen, f"chunk {ci:03d} failed (rc={rc})"
            if stage_dir.resolve() != chunks_dir.resolve():
                cp = chunks_dir / f"chunk_{ci:03d}.copying.mp4"
                shutil.copy2(tmp, cp)
                cp.replace(final)
                tmp.unlink(missing_ok=True)
            else:
                tmp.replace(final)
            _write_id_csv(chunks_dir / "id_logs" / f"chunk_{ci:03d}.csv", pipe.id_rows, f"chunk{ci:03d}")
            spf = (time.time() - t0) / clen
            rem = max(0, min(TOTAL_FRAMES, hi * chunk_size) - (c1 + 1))
            print(f"[V7.0 CHUNK {ci + 1:03d}/{n_chunks}] {c0}..{c1} | {spf:.3f}s/f | peakVRAM={torch.cuda.max_memory_allocated()/1e9:.1f}GB | ETA={rem*spf/3600:.2f}h", flush=True)

        if all(_count_frames(chunks_dir / f"chunk_{i:03d}.mp4") == min(chunk_size, TOTAL_FRAMES - i * chunk_size) for i in range(n_chunks)):
            lst = stage_dir / "chunks.txt"
            lst.write_text("\n".join(f"file '{(chunks_dir / f'chunk_{i:03d}.mp4').as_posix()}'" for i in range(n_chunks)), encoding="utf-8")
            loc = stage_dir / "master_v7.tmp.mp4"
            sp.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-c:v", "copy", "-an", "-sn", "-movflags", "+faststart", str(loc),
            ], check=True)
            assert _count_frames(loc) == TOTAL_FRAMES, "Master frame count mismatch!"
            if stage_dir.resolve() != out_master.parent.resolve():
                cp = out_master.parent / (out_master.name + ".copying")
                shutil.copy2(loc, cp)
                cp.replace(out_master)
                loc.unlink(missing_ok=True)
            else:
                loc.replace(out_master)
            print(f"[V7.0 FULL 25,701-FRAME MASTER COMPLETE] {out_master} | {(time.time() - t_all)/3600:.2f}h", flush=True)
    finally:
        set_windows_wake_lock(False)


def _parse_pilots(s: str):
    if not s:
        return DEFAULT_PILOTS
    out = []
    for part in s.split(","):
        name, a, b = part.split(":")
        out.append((name, int(a), int(b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--p15", required=True)
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--magenta-csv", required=True)
    ap.add_argument("--lut", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--dat-weight", default="")
    ap.add_argument("--flashvsr-repo", default="")
    ap.add_argument("--flashvsr-model-dir", default="")
    ap.add_argument("--flashvsr-mode", choices=["full", "tiny", "off"], default="full")
    ap.add_argument("--keep-repo", default="")
    ap.add_argument("--keep-weight", default="")
    ap.add_argument("--gmflow-weight", default="")
    ap.add_argument("--parsenet-weight", default="")
    ap.add_argument("--bisenet-onnx", default="")
    ap.add_argument("--codeformer-weight", default="")
    ap.add_argument("--rife-dir", default="")
    ap.add_argument("--pilot-out", default="")
    ap.add_argument("--pilots", default="", help="name:start:end,... (default: 14 full-cast review clips)")
    ap.add_argument("--chunks-dir", default="")
    ap.add_argument("--stage-dir", default="")
    ap.add_argument("--out-master", default="")
    ap.add_argument("--chunk-size", type=int, default=250)
    ap.add_argument("--start-chunk", type=int, default=0)
    ap.add_argument("--end-chunk", type=int, default=None)
    args = ap.parse_args()

    patches = load_yuv_patches(Path(args.patch_dir))
    mflags = load_magenta_flags(Path(args.magenta_csv))
    reader = SourceReaderV7(args.p15, patches, mflags, Path(args.rife_dir) if args.rife_dir else None)
    pipe = V70VideoCinemaPipeline(
        ref_dir=Path(args.ref_dir),
        lut_path=Path(args.lut),
        dat_weight=Path(args.dat_weight) if args.dat_weight else None,
        flashvsr_repo=Path(args.flashvsr_repo) if (args.flashvsr_repo and args.flashvsr_mode != "off") else None,
        flashvsr_model_dir=Path(args.flashvsr_model_dir) if (args.flashvsr_model_dir and args.flashvsr_mode != "off") else None,
        flashvsr_mode="full" if args.flashvsr_mode == "full" else "tiny",
        keep_repo=Path(args.keep_repo) if args.keep_repo else None,
        keep_weight=Path(args.keep_weight) if args.keep_weight else None,
        gmflow_weight=Path(args.gmflow_weight) if args.gmflow_weight else None,
        parsenet_weight=Path(args.parsenet_weight) if args.parsenet_weight else None,
        bisenet_onnx=Path(args.bisenet_onnx) if args.bisenet_onnx else None,
        codeformer_weight=Path(args.codeformer_weight) if args.codeformer_weight else None,
    )
    snow_set = set(patches.keys())
    if args.mode == "pilot":
        run_pilot(pipe, reader, snow_set, Path(args.pilot_out), _parse_pilots(args.pilots))
    else:
        run_full(
            pipe, reader, snow_set, Path(args.chunks_dir), Path(args.out_master),
            Path(args.stage_dir or args.chunks_dir), chunk_size=args.chunk_size,
            start_chunk=args.start_chunk, end_chunk=args.end_chunk,
        )


if __name__ == "__main__":
    main()
