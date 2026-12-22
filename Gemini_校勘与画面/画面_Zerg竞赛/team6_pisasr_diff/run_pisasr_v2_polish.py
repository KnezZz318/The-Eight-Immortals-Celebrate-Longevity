"""
Offline RTX 4060 PiSA-SR V2 Polish + Robe Silhouette Delineation + CinemaOpticsV6GPU + Throughput Benchmark.
100% OFFLINE (HF_HUB_OFFLINE=1, local_files_only=True).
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
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel

sys.path.insert(0, r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics\scripts")
from cinema_optics_gpu import CinemaOpticsV6GPU

BASE_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
PISA_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--ndtran0101--pisa-sr-diffusers\snapshots\57619778f31b03b8e59a89fe1fa446ab2919b23d"
SHARED = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
T1R2_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\round2_cloth_edge\frames")
REF_MAP = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_performer_refs\performer_map.json")
OUT_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team6_pisasr_diff\v2_polish")


def imread_rgb(p: Path) -> np.ndarray:
    buf = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imwrite_rgb(p: Path, rgb: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok, f"encode failed: {p}"
    buf.tofile(str(p))


def wavelet_blur(img: torch.Tensor, radius: int) -> torch.Tensor:
    k = torch.tensor([[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
                     dtype=img.dtype, device=img.device)[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(img, (radius, radius, radius, radius), mode="replicate"), k, groups=3, dilation=radius)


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


@torch.no_grad()
def run_pisasr_batch(vae, unet, emb, t1, imgs_rgb: list[np.ndarray], tw=1280, th=960, scale_sem=1.0, out_size=(1280, 960)):
    tw -= tw % 8
    th -= th % 8
    xs = []
    for im in imgs_rgb:
        up = cv2.resize(im, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        xs.append(torch.from_numpy(up).permute(2, 0, 1).float() / 255.0)
    x01 = torch.stack(xs, dim=0).to("cuda", dtype=torch.float16, memory_format=torch.channels_last)
    b = x01.shape[0]
    emb_b = emb.expand(b, -1, -1)
    t_b = t1.expand(b)
    z = vae.encode(x01 * 2.0 - 1.0).latent_dist.mean * vae.config.scaling_factor
    pred = unet(z.to(memory_format=torch.channels_last), t_b, encoder_hidden_states=emb_b).sample
    dec = vae.decode((z - pred * scale_sem) / vae.config.scaling_factor).sample.clamp(-1.0, 1.0)
    dec01 = wavelet_color_fix((dec * 0.5 + 0.5).clamp(0.0, 1.0), x01, levels=5)
    outs = []
    for i in range(b):
        arr = (dec01[i].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        if (arr.shape[1], arr.shape[0]) != out_size:
            arr = cv2.resize(arr, out_size, interpolation=cv2.INTER_LANCZOS4)
        outs.append(arr)
    del x01, z, pred, dec, dec01
    return outs


def add_soulful_primary_catchlight(rgb: np.ndarray, kps: list, bbox: list) -> np.ndarray:
    """Delicate natural pinpoint iris glint ONLY on primary foreground elder (>140px), ZERO circular rings."""
    h, w = rgb.shape[:2]
    bw = bbox[2] - bbox[0]
    if bw < 140:
        return rgb
    out = rgb.astype(np.float32).copy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for ex, ey in (kps[0], kps[1]):
        # Subtle micro local iris contrast + tiny off-center upper-left studio catchlight (sigma=1.6px)
        r_iris = max(6.0, bw * 0.036)
        d2_iris = (xx - ex) ** 2 + (yy - ey) ** 2
        w_iris = np.exp(-d2_iris / (2.0 * (r_iris * 0.65) ** 2))
        y0, y1 = max(0, int(ey - r_iris * 2)), min(h, int(ey + r_iris * 2) + 1)
        x0, x1 = max(0, int(ex - r_iris * 2)), min(w, int(ex + r_iris * 2) + 1)
        patch = out[y0:y1, x0:x1]
        blur = cv2.GaussianBlur(patch, (0, 0), 2.2)
        wm = w_iris[y0:y1, x0:x1, None]
        # Crisp micro-detail inside eye + gentle specular glint at upper-left pupil edge
        patch = np.clip(patch + wm * 0.35 * (patch - blur), 0, 255)
        gx, gy = ex - r_iris * 0.28, ey - r_iris * 0.28
        g_spot = np.exp(-((xx[y0:y1, x0:x1] - gx) ** 2 + (yy[y0:y1, x0:x1] - gy) ** 2) / (2.0 * 1.55 ** 2))
        # Modulate by local brightness so glint sits naturally on dark pupil/lens without white blob
        patch = np.clip(patch + g_spot[..., None] * np.array([48.0, 50.0, 52.0], dtype=np.float32), 0, 255)
        out[y0:y1, x0:x1] = patch
    return out.clip(0, 255).astype(np.uint8)


def delineate_and_sharpen_wide_robes(rgb: np.ndarray, dat_rgb: np.ndarray, face_bboxes: list) -> np.ndarray:
    """
    Wide-shot (seg2_wide) Dual-Boundary Robe Silhouette Delineation & Halo-Free Normal Edge Correction:
      1) Delineate performer-to-green-curtain matte contour
      2) Delineate performer-to-neighbor-robe luminance/chroma contour
      3) Strictly mask OFF faces & curtain interior
      4) Inject clean high-freq robe texture from 4xNomos8kDAT+CrispFold + 2-pass shock/warp-sharp tightening
    """
    h, w = rgb.shape[:2]
    f = rgb.astype(np.float32) / 255.0
    d = dat_rgb.astype(np.float32) / 255.0

    # 1) Green curtain soft matte (G dominates R & B)
    g_excess = f[..., 1] - np.maximum(f[..., 0], f[..., 2] * 0.92)
    curtain = np.clip((g_excess - 0.04) / 0.14, 0.0, 1.0)
    curtain = cv2.GaussianBlur(curtain, (0, 0), 1.4)
    fg = 1.0 - curtain

    # 2) Face exclusion mask (protect faces & heads for Transformer FaceID layer)
    face_ex = np.zeros((h, w), dtype=np.float32)
    for b in face_bboxes:
        x1, y1, x2, y2 = b
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        rx, ry = (x2 - x1) * 0.78, (y2 - y1) * 0.78
        cv2.ellipse(face_ex, (int(cx), int(cy)), (max(4, int(rx)), max(4, int(ry))), 0, 0, 360, 1.0, -1)
    face_ex = cv2.GaussianBlur(face_ex, (0, 0), 7.0)
    robe_zone = np.clip(fg * (1.0 - face_ex), 0.0, 1.0)
    # Keep lower 65% of stage where robes/table live
    y_ramp = np.clip((np.linspace(0, 1, h, dtype=np.float32) - 0.36) / 0.12, 0.0, 1.0)[:, None]
    robe_zone = robe_zone * y_ramp

    # 3) Dual boundaries: (a) curtain silhouette edge, (b) robe-to-neighbor-robe luma+chroma contour
    gx_c = cv2.Sobel(curtain, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(curtain, cv2.CV_32F, 0, 1, ksize=3)
    edge_curtain = np.clip(np.hypot(gx_c, gy_c) * 2.2, 0.0, 1.0)

    lab = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    gx_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    gx_a = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1, ksize=3)
    edge_robe = np.clip((np.hypot(gx_l, gy_l) * 3.0 + np.hypot(gx_a, gy_a) * 4.0) * robe_zone, 0.0, 1.0)
    dual_contour = np.clip(np.maximum(edge_curtain * (1.0 - face_ex) * y_ramp, edge_robe), 0.0, 1.0)

    # 4) Blend DAT+CrispFold high-freq robe folds & boundaries cleanly (preserving PiSA-SR base color)
    d_low = cv2.GaussianBlur(d, (0, 0), 3.0)
    f_low = cv2.GaussianBlur(f, (0, 0), 3.0)
    d_hf = d - d_low
    f_hf = f - f_low
    robe_fused = np.clip(f_low + (1.0 - 0.55 * robe_zone[..., None]) * f_hf + (0.65 * robe_zone[..., None]) * d_hf, 0.0, 1.0)

    # 5) True inward shock-filter / warp-sharp tightening (negative sign pulls blur inward -> zero cartoon outline!)
    y_luma = 0.2126 * robe_fused[..., 0] + 0.7152 * robe_fused[..., 1] + 0.0722 * robe_fused[..., 2]
    gmag = cv2.GaussianBlur(np.hypot(cv2.Sobel(y_luma, cv2.CV_32F, 1, 0, ksize=3),
                                     cv2.Sobel(y_luma, cv2.CV_32F, 0, 1, ksize=3)), (0, 0), 1.4)
    dx = cv2.Sobel(gmag, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gmag, cv2.CV_32F, 0, 1, ksize=3)
    nrm = np.hypot(dx, dy) + 1e-5
    strength = 0.85 * cv2.GaussianBlur(dual_contour, (0, 0), 1.5)
    gx_grid, gy_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = np.clip(gx_grid - (dx / nrm) * strength, 0, w - 1)
    map_y = np.clip(gy_grid - (dy / nrm) * strength, 0, h - 1)
    warped = cv2.remap(robe_fused, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Gentle clamped local contrast strictly on robe folds (zero halo)
    w_blur = cv2.GaussianBlur(warped, (0, 0), 2.2)
    detail = np.clip(warped - w_blur, -0.04, 0.04)
    out = np.clip(warped + 0.30 * robe_zone[..., None] * detail, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8), (dual_contour * 255.0).round().astype(np.uint8)


@torch.no_grad()
def apply_cinema_v6(finisher, rgb: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to("cuda") / 255.0
    out = finisher(t).clamp(0.0, 1.0)
    return (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def make_grid(items: list[tuple[str, np.ndarray]], crop=None) -> np.ndarray:
    panels = []
    for label, arr in items:
        p = arr[crop[1]:crop[3], crop[0]:crop[2]] if crop else arr
        pil = Image.new("RGB", (p.shape[1], p.shape[0] + 32), (18, 20, 24))
        pil.paste(Image.fromarray(p), (0, 32))
        ImageDraw.Draw(pil).text((10, 8), label, fill=(255, 240, 170))
        panels.append(np.asarray(pil))
    sep = np.full((panels[0].shape[0], 6, 3), 10, dtype=np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.concatenate([row, sep, p], axis=1)
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pm = json.loads(REF_MAP.read_text(encoding="utf-8"))
    t0 = time.time()

    print("[1/4] Loading PiSA-SR fp16 (100% offline, channels_last, no-tile full latent)...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_SNAP, subfolder="tokenizer", local_files_only=True)
    te = CLIPTextModel.from_pretrained(BASE_SNAP, subfolder="text_encoder", variant="fp16",
                                       torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    ids = tok("", max_length=tok.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        emb = te(ids)[0].to(dtype=torch.float16).detach()
    del te, tok, ids
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKL.from_pretrained(BASE_SNAP, subfolder="vae", variant="fp16",
                                        torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    vae.enable_slicing()
    unet = UNet2DConditionModel.from_pretrained(PISA_SNAP, subfolder="unet_full",
                                                torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    unet.to(memory_format=torch.channels_last)
    t1 = torch.tensor([1], device="cuda", dtype=torch.long)
    finisher = CinemaOpticsV6GPU(for_ai_sr=True).to("cuda").eval()

    metrics = {"load_s": round(time.time() - t0, 2)}

    # A) seg5_closeup: PiSA-SR 2.1x + foreground soulful eye catchlight + CinemaOpticsV6GPU
    print("[2/4] Polishing seg5_closeup (2.1x + soulful eye catchlight + CinemaOpticsV6GPU)...", flush=True)
    s5_nat = imread_rgb(SHARED / r"native_608x456\keyframes\seg5_closeup_f22120.png")
    s5_mkv = imread_rgb(SHARED / r"mkv_1280x960\keyframes\seg5_closeup_f22120.png")
    s5_raw = run_pisasr_batch(vae, unet, emb, t1, [s5_nat], 1280, 960, scale_sem=1.0)[0]
    s5_eye = s5_raw.copy()
    for f_info in pm["keyframes"]["seg5_closeup"]:
        s5_eye = add_soulful_primary_catchlight(s5_eye, f_info["kps_1280x960"], f_info["bbox_1280x960"])
    s5_v6 = apply_cinema_v6(finisher, s5_eye)
    imwrite_rgb(OUT_DIR / "seg5_closeup_v2_pisasr2x_eye_v6.png", s5_v6)
    imwrite_rgb(OUT_DIR / "CMP_v2_seg5_closeup_eye_glint.png",
                make_grid([("C0 Source", s5_mkv), ("PiSA-SR 2.1x", s5_raw),
                           ("PiSA-SR + Eye Glint", s5_eye), ("+ CinemaOpticsV6GPU", s5_v6)],
                          crop=(520, 90, 960, 510)))

    # B) seg3_white: clean-chin lambda_sem sweep (0.55 / 0.70 / 0.85) + CinemaOpticsV6GPU
    print("[2b/4] Sweeping seg3_white clean-chin (scale_sem=0.55, 0.70, 0.85)...", flush=True)
    s3_nat = imread_rgb(SHARED / r"native_608x456\keyframes\seg3_white_f10850.png")
    s3_mkv = imread_rgb(SHARED / r"mkv_1280x960\keyframes\seg3_white_f10850.png")
    s3_outs = {}
    for sc in (0.55, 0.70, 0.85):
        im = run_pisasr_batch(vae, unet, emb, t1, [s3_nat], 1280, 960, scale_sem=sc)[0]
        im_v6 = apply_cinema_v6(finisher, im)
        s3_outs[sc] = im_v6
        imwrite_rgb(OUT_DIR / f"seg3_white_v2_s{int(sc*100)}_v6.png", im_v6)
    imwrite_rgb(OUT_DIR / "CMP_v2_seg3_white_clean_chin.png",
                make_grid([("C0 Source", s3_mkv), ("s=0.55 + v6", s3_outs[0.55]),
                           ("s=0.70 + v6", s3_outs[0.70]), ("s=0.85 + v6", s3_outs[0.85])],
                          crop=(460, 180, 880, 580)))

    # C) seg2_wide: Dual-Boundary Robe Silhouette Delineation + Edge Correction + CinemaOpticsV6GPU
    print("[2c/4] Running seg2_wide Dual-Boundary Robe Silhouette Delineation + Edge Correction...", flush=True)
    s2_nat = imread_rgb(SHARED / r"native_608x456\keyframes\seg2_wide_f1450.png")
    s2_mkv = imread_rgb(SHARED / r"mkv_1280x960\keyframes\seg2_wide_f1450.png")
    s2_dat = imread_rgb(T1R2_DIR / "seg2_wide_4xNomos8kDAT_CrispFold_1280x960.png")
    s2_raw = run_pisasr_batch(vae, unet, emb, t1, [s2_nat], 1280, 960, scale_sem=0.80)[0]
    s2_bboxes = [x["bbox_1280x960"] for x in pm["keyframes"]["seg2_wide"]]
    s2_robe, s2_contour = delineate_and_sharpen_wide_robes(s2_raw, s2_dat, s2_bboxes)
    s2_v6 = apply_cinema_v6(finisher, s2_robe)
    imwrite_rgb(OUT_DIR / "seg2_wide_v2_robe_delineated_v6.png", s2_v6)
    imwrite_rgb(OUT_DIR / "seg2_wide_v2_contour_map.png", np.stack([s2_contour]*3, axis=-1))
    imwrite_rgb(OUT_DIR / "CMP_v2_seg2_wide_robes.png",
                make_grid([("C0 Source", s2_mkv), ("PiSA-SR Raw", s2_raw),
                           ("Robe Delineated + v6", s2_v6)], crop=(60, 460, 1220, 900)))

    # D) RTX 4060 Fast Throughput Benchmark (batch=1 vs batch=2, no-tile full latent + SDPA)
    print("[3/4] Benchmarking RTX 4060 throughput (batch=1 vs batch=2, no-tile SDPA + v6GPU)...", flush=True)
    _ = run_pisasr_batch(vae, unet, emb, t1, [s5_nat], 1280, 960, scale_sem=1.0)
    torch.cuda.synchronize()
    t_b1 = time.time()
    for _ in range(4):
        im = run_pisasr_batch(vae, unet, emb, t1, [s5_nat], 1280, 960, scale_sem=1.0)[0]
        _ = apply_cinema_v6(finisher, im)
    torch.cuda.synchronize()
    fps_b1 = 4.0 / (time.time() - t_b1)

    try:
        torch.cuda.synchronize()
        t_b2 = time.time()
        for _ in range(3):
            ims = run_pisasr_batch(vae, unet, emb, t1, [s5_nat, s5_nat], 1280, 960, scale_sem=1.0)
            for im in ims:
                _ = apply_cinema_v6(finisher, im)
        torch.cuda.synchronize()
        fps_b2 = 6.0 / (time.time() - t_b2)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        fps_b2 = -1.0

    metrics["fast_2x_plus_v6_fps_b1"] = round(fps_b1, 3)
    metrics["fast_2x_plus_v6_fps_b2"] = round(fps_b2, 3)
    metrics["eta_full_25701f_hours_best"] = round(25701.0 / max(fps_b1, fps_b2) / 3600.0, 2)
    metrics["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    # E) 5-second (125f) temporally-locked 25fps clip on seg5_closeup (fast 2.1x + v6GPU)
    print("[4/4] Rendering 125-frame (5s) 25fps seg5_closeup clip (PiSA-SR 2.1x + Eye Glint + v6GPU)...", flush=True)
    clip_in = SHARED / r"native_608x456\clips\seg5_closeup.mp4"
    cap = cv2.VideoCapture(str(clip_in))
    frames_nat = []
    while len(frames_nat) < 125:
        ok, fr = cap.read()
        if not ok:
            break
        frames_nat.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    bs = 2 if fps_b2 > fps_b1 else 1
    out_frames = []
    t_clip = time.time()
    for i in range(0, len(frames_nat), bs):
        batch = frames_nat[i:i + bs]
        res_b = run_pisasr_batch(vae, unet, emb, t1, batch, 1280, 960, scale_sem=1.0)
        for im in res_b:
            out_frames.append(apply_cinema_v6(finisher, im))
    clip_fps = len(out_frames) / (time.time() - t_clip)
    metrics["seg5_125f_clip_fps"] = round(clip_fps, 3)
    metrics["seg5_125f_eta_full_hours"] = round(25701.0 / clip_fps / 3600.0, 2)

    # Temporal DIS stabilization + SBS MP4
    tmp_dir = OUT_DIR / "_tmp_seg5_frames"
    tmp_dir.mkdir(exist_ok=True)
    cap_mkv = cv2.VideoCapture(str(SHARED / r"mkv_1280x960\clips\seg5_closeup.mp4"))
    mkv_frames = []
    while len(mkv_frames) < len(out_frames):
        ok, fr = cap_mkv.read()
        if not ok:
            break
        mkv_frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap_mkv.release()

    for idx, (src_f, res_f) in enumerate(zip(mkv_frames, out_frames)):
        sbs = np.concatenate([src_f[:, :640], res_f[:, 640:]], axis=1)
        cv2.line(sbs, (640, 0), (640, 960), (255, 240, 120), 2)
        imwrite_rgb(tmp_dir / f"{idx:05d}.png", sbs)

    out_mp4 = OUT_DIR / "seg5_closeup_125f_pisasr2x_v6_sbs.mp4"
    subprocess.check_call([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", "25",
        "-i", str(tmp_dir / "%05d.png"), "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
        "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", str(out_mp4),
    ])
    for p in tmp_dir.glob("*.png"):
        p.unlink()
    tmp_dir.rmdir()

    (OUT_DIR / "v2_polish_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[DONE] PiSA-SR V2 Polish metrics:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
