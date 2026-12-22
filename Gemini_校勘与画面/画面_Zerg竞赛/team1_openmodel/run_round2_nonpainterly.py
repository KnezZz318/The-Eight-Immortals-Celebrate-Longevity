import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from spandrel import ImageModelDescriptor, ModelLoader

torch.backends.cudnn.benchmark = False  # Avoid slow autotuner hang on DAT/RRDB
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def imread_u(path: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path: str, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"encode fail: {path}")
    buf.tofile(str(path))


def load_model(weight_path: str):
    print(f"  [load] {Path(weight_path).name}...", flush=True)
    m = ModelLoader().load_from_file(weight_path)
    assert isinstance(m, ImageModelDescriptor)
    m.eval().to("cuda")
    if getattr(m, "supports_half", True):
        m.model.half()
        dtype = torch.float16
    elif getattr(m, "supports_bfloat16", False):
        m.model.bfloat16()
        dtype = torch.bfloat16
    else:
        m.model.float()
        dtype = torch.float32
    print(f"  [loaded] arch={type(m.model).__name__} scale={m.scale}x dtype={dtype}", flush=True)
    return m, dtype


def pad_mult(t: torch.Tensor, mult: int):
    _, _, h, w = t.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return t
    return F.pad(t, (0, pw, 0, ph), mode="reflect")


@torch.inference_mode()
def infer_tiled_gpu(model, dtype, img_bgr: np.ndarray, tile: int, target_hw: tuple[int, int]):
    h, w = img_bgr.shape[:2]
    scale = model.scale
    t = torch.from_numpy(np.ascontiguousarray(img_bgr)).to("cuda", non_blocking=True)
    t = t[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).to(dtype=dtype) / 255.0

    mult = 32 if scale >= 4 else 16
    if tile <= 0:
        tp = pad_mult(t, mult)
        out = model(tp)[:, :, : h * scale, : w * scale]
    else:
        pad = 24
        out = torch.zeros((1, 3, h * scale, w * scale), device="cuda", dtype=torch.float32)
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                ix0, iy0 = max(0, x - pad), max(0, y - pad)
                ix1, iy1 = min(w, x + tile + pad), min(h, y + tile + pad)
                patch = t[:, :, iy0:iy1, ix0:ix1]
                ph, pw = patch.shape[2], patch.shape[3]
                p_out = model(pad_mult(patch, mult))[:, :, : ph * scale, : pw * scale].float()
                ox0, oy0 = x * scale, y * scale
                ox1, oy1 = min(w, x + tile) * scale, min(h, y + tile) * scale
                px0, py0 = (x - ix0) * scale, (y - iy0) * scale
                out[:, :, oy0:oy1, ox0:ox1] = p_out[:, :, py0 : py0 + (oy1 - oy0), px0 : px0 + (ox1 - ox0)]

    if (out.shape[2], out.shape[3]) != target_hw:
        out = F.interpolate(out.float(), size=target_hw, mode="bicubic", align_corners=False, antialias=True)
    out_np = (out.squeeze(0).clamp(0, 1)[[2, 1, 0]] * 255.0 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    return out_np


def crisp_edge_and_robe_fold(img_bgr: np.ndarray) -> np.ndarray:
    """
    Zero-ringing, non-painterly silhouette edge tightening + silk robe fold (褶皱) micro-contrast.
    Strictly Y-channel only -> 100% authentic robe hues & bright green curtain luminance preserved!
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y = ycrcb[:, :, 0]
    blur_fine = cv2.GaussianBlur(y, (0, 0), 1.0)
    detail_fine = np.clip(y - blur_fine, -14.0, 14.0)
    blur_med = cv2.GaussianBlur(y, (0, 0), 3.0)
    detail_med = np.clip(blur_fine - blur_med, -12.0, 12.0)
    luma_weight = np.clip((y - 12.0) / 30.0, 0.0, 1.0) * np.clip((248.0 - y) / 28.0, 0.0, 1.0)
    ycrcb[:, :, 0] = np.clip(y + luma_weight * (0.55 * detail_fine + 0.45 * detail_med), 0.0, 255.0)
    return cv2.cvtColor(np.clip(ycrcb + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def draw_label(img: np.ndarray, text: str) -> np.ndarray:
    res = img.copy()
    cv2.rectangle(res, (0, 0), (min(img.shape[1], 16 + len(text) * 14), 38), (0, 0, 0), -1)
    cv2.putText(res, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
    return res


def main():
    shared = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
    wdir = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\weights")
    outdir = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\round2_cloth_edge")
    (outdir / "frames").mkdir(parents=True, exist_ok=True)
    (outdir / "comparisons").mkdir(parents=True, exist_ok=True)

    scenes = [
        ("seg2_wide", "seg2_wide_f1450.png", (420, 340, 440, 330)),
        ("seg3_white", "seg3_white_f10850.png", (480, 140, 440, 330)),
        ("seg4_sleeve", "seg4_sleeve_f17480.png", (220, 160, 440, 330)),
        ("seg5_closeup", "seg5_closeup_f22120.png", (540, 60, 440, 330)),
    ]

    inputs = {}
    for sname, fname, crop in scenes:
        nat = imread_u(str(shared / "native_608x456" / "keyframes" / fname))
        base = imread_u(str(shared / "mkv_1280x960" / "keyframes" / fname))
        inputs[sname] = (nat, base, crop)

    results = {sname: {} for sname, _, _ in scenes}
    stats = {}

    for label, wfile, tile in [
        ("4x_NMKD-Siax_200k", "4x_NMKD-Siax_200k.pth", 320),
        ("4xNomos8kDAT", "4xNomos8kDAT.safetensors", 256),
    ]:
        torch.cuda.empty_cache()
        m, dtype = load_model(str(wdir / wfile))
        # Warmup
        _ = infer_tiled_gpu(m, dtype, inputs["seg5_closeup"][0], tile=tile, target_hw=(960, 1280))
        torch.cuda.synchronize()

        ts = []
        for sname, (nat, base, _) in inputs.items():
            t0 = time.perf_counter()
            sr_1280 = infer_tiled_gpu(m, dtype, nat, tile=tile, target_hw=(960, 1280))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            ts.append(dt)
            results[sname][label] = sr_1280
            imwrite_u(str(outdir / "frames" / f"{sname}_{label}_1280x960.png"), sr_1280)
            crisp_1280 = crisp_edge_and_robe_fold(sr_1280)
            results[sname][f"{label}+CrispFold"] = crisp_1280
            imwrite_u(str(outdir / "frames" / f"{sname}_{label}_CrispFold_1280x960.png"), crisp_1280)
            print(f"    {label} {sname}: {dt:.2f}s", flush=True)

        avg_s = float(np.mean(ts))
        fps = 1.0 / avg_s
        vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()
        stats[label] = {
            "dtype": str(dtype),
            "fps_rtx4060": round(fps, 2),
            "eta_25701f_min": round((25701.0 / fps) / 60.0, 1),
            "peak_vram_mb": round(vram, 1),
        }
        print(f"  => {label}: {fps:.2f} FPS | ETA {stats[label]['eta_25701f_min']}m | VRAM {vram:.0f} MB", flush=True)
        del m
        torch.cuda.empty_cache()
        gc.collect()

    # Build 4-col comparison grids: C0 | 4x_NMKD-Siax_200k | 4xNomos8kDAT | 4x_NMKD-Siax+CrispFold
    for sname, (_, base, (x0, y0, cw, ch)) in inputs.items():
        cols = [
            ("Baseline C0", base),
            ("4x_NMKD-Siax_200k", results[sname]["4x_NMKD-Siax_200k"]),
            ("4xNomos8kDAT", results[sname]["4xNomos8kDAT"]),
            ("4xNomos8kDAT+CrispFold", results[sname]["4xNomos8kDAT+CrispFold"]),
        ]
        top, bot = [], []
        for idx, (lbl, im) in enumerate(cols):
            f = im.copy()
            if idx == 0:
                cv2.rectangle(f, (x0, y0), (x0 + cw, y0 + ch), (0, 255, 255), 3)
            top.append(draw_label(cv2.resize(f, (640, 480), interpolation=cv2.INTER_AREA), lbl))
            crop = im[y0 : y0 + ch, x0 : x0 + cw]
            bot.append(draw_label(cv2.resize(crop, (640, 480), interpolation=cv2.INTER_NEAREST), f"1:1 Zoom | {lbl}"))
        grid = np.vstack([np.hstack(top), np.hstack(bot)])
        out_p = outdir / "comparisons" / f"R2_COMPARE_{sname}_cloth_edge.png"
        imwrite_u(str(out_p), grid)
        print(f"Saved {out_p}", flush=True)

    (outdir / "round2_metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
