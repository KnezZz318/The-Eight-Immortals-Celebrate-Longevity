import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader

# Enable cuDNN benchmark and TF32 for maximum RTX 4060 throughput
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def imread_u(path: str) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return img


def imwrite_u(path: str, img: np.ndarray) -> None:
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def load_spandrel_model(weight_path: str, device: str = "cuda", use_fp16: bool = True):
    model = ModelLoader().load_from_file(weight_path)
    assert isinstance(model, ImageModelDescriptor), f"Not an ImageModelDescriptor: {type(model)}"
    model.eval()
    model.to(device)
    dtype = torch.float32
    if use_fp16 and device == "cuda":
        # Prefer fp16 on RTX 4060 Ada Lovelace (even if spandrel conservatively flags bfloat16, test fp16 cleanly)
        try:
            model.model.half()
            dummy = torch.zeros((1, 3, 64, 64), device=device, dtype=torch.float16)
            with torch.inference_mode():
                out = model(dummy)
            if torch.isfinite(out).all():
                dtype = torch.float16
            else:
                raise RuntimeError("NaN/Inf in fp16")
        except Exception:
            if getattr(model, "supports_bfloat16", False):
                model.model.bfloat16()
                dtype = torch.bfloat16
            else:
                model.model.float()
                dtype = torch.float32
    return model, dtype


def pad_to_multiple(t: torch.Tensor, mult: int):
    _, _, h, w = t.shape
    pad_h = (mult - h % mult) % mult
    pad_w = (mult - w % mult) % mult
    if pad_h == 0 and pad_w == 0:
        return t, 0, 0
    t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    return t, pad_h, pad_w


@torch.inference_mode()
def infer_frame(model, dtype, img_bgr: np.ndarray, tile: int = 0, tile_pad: int = 16, target_hw: tuple[int, int] | None = None):
    # Convert BGR uint8 -> RGB float [0, 1] NCHW on GPU (zero CPU float32 spikes)
    h, w = img_bgr.shape[:2]
    scale = model.scale
    t = torch.from_numpy(np.ascontiguousarray(img_bgr)).to("cuda", non_blocking=True)
    t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(dtype=dtype) / 255.0

    # Determine safe padding multiple from spandrel size requirements
    req = getattr(model, "size_requirements", None)
    mult = 16
    if req is not None and getattr(req, "multiple_of", 1) > 1:
        mult = max(mult, int(req.multiple_of))
    # DAT2 / Swin / ATD often prefer multiple of 32
    arch_name = str(getattr(model, "architecture", "")).lower()
    if any(k in arch_name for k in ("dat", "atd", "hat", "swin", "drct", "rgt")):
        mult = max(mult, 32)

    if tile <= 0:
        t_pad, ph, pw = pad_to_multiple(t, mult)
        try:
            out = model(t_pad)
        except RuntimeError as e:
            if "half" in str(e).lower() or "dtype" in str(e).lower() or "expected scalar type" in str(e).lower():
                model.model.float()
                dtype = torch.float32
                out = model(t_pad.float())
            else:
                raise
        out = out[:, :, : h * scale, : w * scale]
    else:
        # Tiled inference for heavy 4x transformer models on 8GB VRAM
        out = torch.zeros((1, 3, h * scale, w * scale), device="cuda", dtype=torch.float32)
        tiles_x = (w + tile - 1) // tile
        tiles_y = (h + tile - 1) // tile
        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * tile
                ofs_y = y * tile
                in_x0 = max(ofs_x - tile_pad, 0)
                in_x1 = min(ofs_x + tile + tile_pad, w)
                in_y0 = max(ofs_y - tile_pad, 0)
                in_y1 = min(ofs_y + tile + tile_pad, h)

                patch = t[:, :, in_y0:in_y1, in_x0:in_x1]
                ph_orig, pw_orig = patch.shape[2], patch.shape[3]
                patch_p, _, _ = pad_to_multiple(patch, mult)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                    p_out = model(patch_p)
                p_out = p_out[:, :, : ph_orig * scale, : pw_orig * scale].float()

                out_x0 = ofs_x * scale
                out_x1 = min(ofs_x + tile, w) * scale
                out_y0 = ofs_y * scale
                out_y1 = min(ofs_y + tile, h) * scale

                px0 = (ofs_x - in_x0) * scale
                py0 = (ofs_y - in_y0) * scale
                px1 = px0 + (out_x1 - out_x0)
                py1 = py0 + (out_y1 - out_y0)
                out[:, :, out_y0:out_y1, out_x0:out_x1] = p_out[:, :, py0:py1, px0:px1]

    # Supersample downsample + RGB->BGR + uint8 ALL ON GPU (uses ~3.6 MB CPU RAM total, 2x faster!)
    if target_hw is not None and (out.shape[2], out.shape[3]) != target_hw:
        out = F.interpolate(out.float(), size=target_hw, mode="bicubic", align_corners=False, antialias=True)
    out_np = (out.squeeze(0).clamp(0, 1)[[2, 1, 0]] * 255.0 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    return out_np, dtype


def resize_clean(img_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w == target_w and h == target_h:
        return img_bgr
    if w > target_w:
        # Supersampled high-quality Lanczos downsample via PIL (sharp, zero ringing)
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    else:
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def apply_temporal_dis_blend(frames_bgr: list[np.ndarray], strength: float = 0.22) -> list[np.ndarray]:
    """Fast motion-compensated temporal stabilization using DIS Optical Flow with strict occlusion/motion gating."""
    if len(frames_bgr) <= 1 or strength <= 0:
        return frames_bgr
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = [frames_bgr[0].copy()]
    h, w = frames_bgr[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    prev_out = frames_bgr[0].astype(np.float32)
    prev_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)

    for i in range(1, len(frames_bgr)):
        cur = frames_bgr[i]
        cur_f = cur.astype(np.float32)
        cur_gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        # Flow from cur -> prev so remap(prev, grid + flow) warps prev to cur
        flow = dis.calc(cur_gray, prev_gray, None)
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        warped_prev = cv2.remap(prev_out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Occlusion & fast-motion gating (zero ghosting on waving sleeves!)
        diff = np.mean(np.abs(cur_f - warped_prev), axis=2)
        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        # Full blend when diff < 6 & flow < 4px; taper to 0 when diff > 16 or flow > 12px
        w_diff = np.clip((16.0 - diff) / 10.0, 0.0, 1.0)
        w_flow = np.clip((12.0 - flow_mag) / 8.0, 0.0, 1.0)
        alpha = (strength * w_diff * w_flow)[..., None]

        blended = cur_f * (1.0 - alpha) + warped_prev * alpha
        prev_out = blended
        prev_gray = cur_gray
        out.append(np.clip(blended + 0.5, 0, 255).astype(np.uint8))
    return out


def draw_label(img: np.ndarray, text: str) -> np.ndarray:
    res = img.copy()
    cv2.rectangle(res, (0, 0), (min(img.shape[1], 16 + len(text) * 14), 38), (0, 0, 0), -1)
    cv2.putText(res, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return res


def make_comparison_grid(scene_name: str, baseline_1280: np.ndarray, results: dict[str, np.ndarray], crop_box: tuple[int, int, int, int]):
    """Build 2-row grid: Top row = full frames (scaled to 640x480), Bottom row = 1:1 native zoom crops (640x480)."""
    x0, y0, cw, ch = crop_box
    cols = [("Baseline C0 (1280x960)", baseline_1280)] + list(results.items())
    top_tiles = []
    bot_tiles = []
    for idx, (label, im) in enumerate(cols):
        full = im.copy()
        if idx == 0:
            cv2.rectangle(full, (x0, y0), (x0 + cw, y0 + ch), (0, 255, 255), 3)
        full_small = cv2.resize(full, (640, 480), interpolation=cv2.INTER_AREA)
        full_small = draw_label(full_small, label)
        top_tiles.append(full_small)

        crop = im[y0 : y0 + ch, x0 : x0 + cw]
        crop_z = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_NEAREST)
        crop_z = draw_label(crop_z, f"1:1 Zoom | {label}")
        bot_tiles.append(crop_z)

    top_row = np.hstack(top_tiles)
    bot_row = np.hstack(bot_tiles)
    grid = np.vstack([top_row, bot_row])
    return grid


def encode_mp4(frames_bgr: list[np.ndarray], out_mp4: str, fps: int = 25, crf: int = 16):
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", out_mp4
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_bgr:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    ret = p.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret} for {out_mp4}")


def read_video_frames(path: str) -> list[np.ndarray]:
    p = Path(path)
    if p.is_dir():
        return [imread_u(str(f)) for f in sorted(p.glob("*.png"))]
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", required=True, help="Path to _shared_inputs directory")
    parser.add_argument("--weights", required=True, help="Path to weights directory")
    parser.add_argument("--out", required=True, help="Path to team1_openmodel output directory")
    parser.add_argument("--mode", choices=["frames", "clips", "all"], default="frames")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model filenames")
    parser.add_argument("--target_w", type=int, default=1280)
    parser.add_argument("--target_h", type=int, default=960)
    parser.add_argument("--stabilize", type=float, default=0.20, help="DIS optical flow temporal blend on clips")
    args = parser.parse_args()

    shared = Path(args.shared)
    wdir = Path(args.weights)
    outdir = Path(args.out)
    (outdir / "comparisons").mkdir(parents=True, exist_ok=True)
    (outdir / "frames").mkdir(parents=True, exist_ok=True)
    (outdir / "clips").mkdir(parents=True, exist_ok=True)

    # Discover weight files
    all_weights = sorted([p for p in wdir.iterdir() if p.suffix in (".pth", ".safetensors") and p.stat().st_size > 100000])
    if args.models:
        all_weights = [p for p in all_weights if any(m in p.name for m in args.models)]
    print(f"Found {len(all_weights)} models:", [p.name for p in all_weights])
    print(f"CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Dead-center face/glasses/robe/tablecloth 1:1 zoom crop boxes (x0, y0, cw, ch) on 1280x960
    scenes = [
        ("seg2_wide", "1450", (420, 340, 440, 330)),
        ("seg3_white", "10850", (480, 140, 440, 330)),
        ("seg4_sleeve", "17480", (220, 160, 440, 330)),
        ("seg5_closeup", "22120", (540, 60, 440, 330)),
    ]

    def find_file(root: Path, patterns: list[str], exts: tuple[str, ...]):
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts:
                s = str(p).lower()
                if all(pat.lower() in s for pat in patterns):
                    return p
        return None

    # Locate native 1x frames and 1280 baseline frames
    native_root = shared / "native_608x456"
    mkv_root = shared / "mkv_1280x960"
    if not native_root.exists():
        # Fallback: inspect subdirs
        for d in shared.iterdir():
            if d.is_dir() and ("native" in d.name.lower() or "608" in d.name.lower()):
                native_root = d
            if d.is_dir() and ("1280" in d.name.lower() or "mkv" in d.name.lower()):
                mkv_root = d

    metrics = {}

    if args.mode in ("frames", "all"):
        scene_inputs = {}
        nat_kf_root = native_root / "keyframes" if (native_root / "keyframes").exists() else native_root
        mkv_kf_root = mkv_root / "keyframes" if (mkv_root / "keyframes").exists() else mkv_root
        for sname, fnum, crop_box in scenes:
            nat = find_file(nat_kf_root, [sname], (".png",)) or find_file(nat_kf_root, [fnum], (".png",))
            base = find_file(mkv_kf_root, [sname], (".png",)) or find_file(mkv_kf_root, [fnum], (".png",))
            if nat is None:
                print(f"[WARN] Missing native frame for {sname} in {nat_kf_root}")
                continue
            nat_img = imread_u(str(nat))
            base_img = imread_u(str(base)) if base else resize_clean(nat_img, args.target_w, args.target_h)
            scene_inputs[sname] = (nat_img, base_img, crop_box, str(nat))
            print(f"Scene {sname}: native={nat.name} {nat_img.shape[:2]} | base={base.name if base else 'resized'}")

        per_scene_outputs = {sname: {} for sname in scene_inputs}

        for wp in all_weights:
            mname = wp.stem
            short_name = mname.replace("_490000", "").replace("_multijpg_ldl", "_ldl")
            print(f"\n=== Benchmarking {mname} ===")
            torch.cuda.empty_cache()
            model, dtype = load_spandrel_model(str(wp), "cuda", use_fp16=True)
            print(f"  Arch={model.architecture} Scale={model.scale}x Dtype={dtype}")

            # Use tiling only for heavy 4x transformer models (DAT2 / ATD / HAT) on 8GB VRAM
            arch_l = str(model.architecture).lower()
            tile = 320 if (model.scale >= 4 and any(k in arch_l for k in ("dat", "atd", "hat", "drct", "rgt"))) else 0

            # Warmup
            first_nat = next(iter(scene_inputs.values()))[0]
            _, dtype = infer_frame(model, dtype, first_nat, tile=tile)
            torch.cuda.synchronize()

            times = []
            for sname, (nat_img, base_img, crop_box, _) in scene_inputs.items():
                t0 = time.perf_counter()
                sr_raw, dtype = infer_frame(model, dtype, nat_img, tile=tile)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt)

                sr_1280 = resize_clean(sr_raw, args.target_w, args.target_h)
                # Save full-res supersampled 1280x960 frame
                imwrite_u(str(outdir / "frames" / f"{sname}_{short_name}_1280x960.png"), sr_1280)
                if model.scale >= 4:
                    sr_1440 = resize_clean(sr_raw, 1440, 1080)
                    imwrite_u(str(outdir / "frames" / f"{sname}_{short_name}_1440x1080.png"), sr_1440)
                per_scene_outputs[sname][short_name] = sr_1280

            avg_s = float(np.mean(times))
            fps = 1.0 / avg_s if avg_s > 0 else 0.0
            eta_min = (25701.0 / fps) / 60.0 if fps > 0 else 9999.0
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            torch.cuda.reset_peak_memory_stats()
            metrics[short_name] = {
                "weight": wp.name,
                "arch": str(model.architecture),
                "scale": int(model.scale),
                "dtype": str(dtype),
                "tile": tile,
                "avg_sec_per_frame": round(avg_s, 4),
                "fps_rtx4060": round(fps, 2),
                "full_film_25701f_eta_min": round(eta_min, 1),
                "peak_vram_mb": round(vram_mb, 1),
            }
            print(f"  => {fps:.2f} FPS | Full film (25,701f) ETA: {eta_min:.1f} min | Peak VRAM: {vram_mb:.0f} MB")
            del model
            torch.cuda.empty_cache()

        # Build comparison PNG grids for all 4 scenes
        for sname, (_, base_img, crop_box, _) in scene_inputs.items():
            grid = make_comparison_grid(sname, base_img, per_scene_outputs[sname], crop_box)
            out_png = outdir / "comparisons" / f"COMPARE_{sname}_openmodel.png"
            imwrite_u(str(out_png), grid)
            print(f"Saved comparison grid: {out_png}")

    if args.mode in ("clips", "all"):
        import gc
        for wp in all_weights:
            mname = wp.stem
            short_name = mname.replace("_490000", "").replace("_multijpg_ldl", "_ldl")
            print(f"\n=== Streaming 5s 25fps Clips with {short_name} ===", flush=True)
            torch.cuda.empty_cache()
            model, dtype = load_spandrel_model(str(wp), "cuda", use_fp16=True)
            arch_l = str(model.architecture).lower()
            tile = 320 if (model.scale >= 4 and any(k in arch_l for k in ("dat", "atd", "hat", "drct", "rgt"))) else 0

            clip_stats = {}
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if args.stabilize > 0 else None
            grid_x, grid_y = (
                np.meshgrid(np.arange(args.target_w, dtype=np.float32), np.arange(args.target_h, dtype=np.float32))
                if args.stabilize > 0 else (None, None)
            )
            half = args.target_w // 2

            for sname, fnum, _ in scenes:
                nat_seq = native_root / "frames" / sname
                base_seq = mkv_root / "frames" / sname
                nat_files = sorted(nat_seq.glob("*.png")) if nat_seq.exists() else []
                base_files = sorted(base_seq.glob("*.png")) if base_seq.exists() else []
                if not nat_files:
                    print(f"[WARN] Missing native frame seq for {sname}", flush=True)
                    continue

                # Warmup on first frame
                first_nat = imread_u(str(nat_files[0]))
                _, dtype = infer_frame(model, dtype, first_nat, tile=tile)
                torch.cuda.synchronize()

                out_mp4 = outdir / "clips" / f"{sname}_{short_name}_1280x960_25fps.mp4"
                out_sbs = outdir / "clips" / f"SBS_{sname}_C0_vs_{short_name}.mp4"
                if out_mp4.exists() and out_mp4.stat().st_size > 200000 and out_sbs.exists() and out_sbs.stat().st_size > 200000:
                    print(f"  [SKIP] {sname} already rendered ({out_mp4.stat().st_size/1e6:.1f} MB)", flush=True)
                    continue
                ff_base_cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{args.target_w}x{args.target_h}", "-r", "25", "-i", "-",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart",
                ]
                p_main = subprocess.Popen(ff_base_cmd + [str(out_mp4)], stdin=subprocess.PIPE)
                p_sbs = subprocess.Popen(ff_base_cmd + [str(out_sbs)], stdin=subprocess.PIPE)

                prev_raw = None
                prev_base = None
                prev_stab_f = None
                prev_gray = None
                base_l1s, raw_l1s, stab_l1s = [], [], []

                t0 = time.perf_counter()
                for idx, nf in enumerate(nat_files):
                    nat_img = imread_u(str(nf))
                    base_img = imread_u(str(base_files[idx])) if idx < len(base_files) else resize_clean(nat_img, args.target_w, args.target_h)
                    sr_1280, dtype = infer_frame(model, dtype, nat_img, tile=tile, target_hw=(args.target_h, args.target_w))

                    if prev_raw is not None:
                        raw_l1s.append(float(np.mean(np.abs(sr_1280.astype(np.int16) - prev_raw.astype(np.int16)))))
                        base_l1s.append(float(np.mean(np.abs(base_img.astype(np.int16) - prev_base.astype(np.int16)))))

                    if args.stabilize > 0 and prev_stab_f is not None:
                        cur_f = sr_1280.astype(np.float32)
                        cur_gray = cv2.cvtColor(sr_1280, cv2.COLOR_BGR2GRAY)
                        flow = dis.calc(cur_gray, prev_gray, None)
                        warped_prev = cv2.remap(prev_stab_f, grid_x + flow[..., 0], grid_y + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        diff = np.mean(np.abs(cur_f - warped_prev), axis=2)
                        flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                        alpha = (args.stabilize * np.clip((16.0 - diff) / 10.0, 0.0, 1.0) * np.clip((12.0 - flow_mag) / 8.0, 0.0, 1.0))[..., None]
                        blended = cur_f * (1.0 - alpha) + warped_prev * alpha
                        stab_u8 = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
                        stab_l1s.append(float(np.mean(np.abs(blended - prev_stab_f))))
                        prev_stab_f = blended
                        prev_gray = cur_gray
                    else:
                        stab_u8 = sr_1280
                        if args.stabilize > 0:
                            prev_stab_f = sr_1280.astype(np.float32)
                            prev_gray = cv2.cvtColor(sr_1280, cv2.COLOR_BGR2GRAY)
                        if prev_raw is not None:
                            stab_l1s.append(raw_l1s[-1])

                    prev_raw = sr_1280
                    prev_base = base_img

                    p_main.stdin.write(stab_u8.tobytes())
                    comb = np.hstack([
                        draw_label(base_img[:, :half], "Baseline C0 (1280x960)"),
                        draw_label(stab_u8[:, half:], f"{short_name} (Neural SR)")
                    ])
                    cv2.line(comb, (half, 0), (half, args.target_h), (0, 255, 255), 2)
                    p_sbs.stdin.write(comb.tobytes())

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                p_main.stdin.close()
                p_sbs.stdin.close()
                p_main.wait()
                p_sbs.wait()
                gc.collect()

                fps = len(nat_files) / elapsed
                clip_stats[sname] = {
                    "frames": len(nat_files),
                    "fps_rtx4060_end2end": round(fps, 2),
                    "eta_25701f_min": round((25701.0 / fps) / 60.0, 1),
                    "base_temporal_l1": round(float(np.mean(base_l1s)), 3) if base_l1s else 0.0,
                    "raw_sr_temporal_l1": round(float(np.mean(raw_l1s)), 3) if raw_l1s else 0.0,
                    "stab_sr_temporal_l1": round(float(np.mean(stab_l1s)), 3) if stab_l1s else 0.0,
                }
                print(f"  Clip {sname} ({len(nat_files)}f): {fps:.2f} FPS (ETA {clip_stats[sname]['eta_25701f_min']}m) | temporal L1 base={clip_stats[sname]['base_temporal_l1']:.2f} raw={clip_stats[sname]['raw_sr_temporal_l1']:.2f} stab={clip_stats[sname]['stab_sr_temporal_l1']:.2f}", flush=True)

            metrics.setdefault(short_name, {})["clips"] = clip_stats
            del model
            torch.cuda.empty_cache()
            gc.collect()

    mpath = outdir / "benchmark_metrics.json"
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        old.update(metrics)
        metrics = old
    mpath.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved metrics to {mpath}")


if __name__ == "__main__":
    main()
