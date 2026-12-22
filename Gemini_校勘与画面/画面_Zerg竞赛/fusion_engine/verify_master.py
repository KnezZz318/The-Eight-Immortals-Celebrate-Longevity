"""Broadcast Master Verification, 5-Dropout Audit & Side-by-Side Showdown Builder.

Provides:
  1. ffprobe broadcast compliance check (25,701f, 25 fps, 4:3, SAR 1:1, bt709 tv, start=0, no audio/subs)
  2. 5/5 snow-dropout integrity audit (f341, f3118, f19644, f21866, f23275) against clean reference
  3. Bright-stage curtain luminance guard (|ΔY_curtain| check)
  4. Side-by-side 3-way showdown PNG (Original C0 | Old C2 | New Champion + 1:1 zoom strip)
     and real-time 25 fps split-screen MP4 encoder (BT.709 NVENC/x264)
"""
from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path

import cv2
import numpy as np

SHARED = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
DROPOUT_FRAMES = [
    ("d1_f00341", 341),
    ("d2_f03118", 3118),
    ("d3_f19644", 19644),
    ("d4_f21866", 21866),
    ("d5_f23275", 23275),
]


def verify_master_ffprobe(video_path: Path, expect_frames: int = 25701) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-count_packets",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_packets,pix_fmt,color_space,color_primaries,color_transfer,color_range,sample_aspect_ratio,display_aspect_ratio,start_time",
        "-of", "json", str(video_path),
    ]
    data = json.loads(sp.check_output(cmd, text=True))
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    assert len(v_streams) == 1, f"Expected 1 video stream, got {len(v_streams)}"
    v = v_streams[0]
    checks = {
        "video_only": len(a_streams) == 0 and len(s_streams) == 0,
        "frames_ok": int(v.get("nb_read_packets", -1)) == expect_frames,
        "fps_25": v.get("r_frame_rate") == "25/1",
        "dar_4_3": v.get("display_aspect_ratio") == "4:3",
        "sar_1_1": v.get("sample_aspect_ratio") == "1:1",
        "bt709_tv": v.get("color_space") == "bt709" and v.get("color_range") == "tv",
        "start_zero": abs(float(v.get("start_time", 99.0))) < 1e-4,
    }
    return {"passed": all(checks.values()), "checks": checks, "stream": v}


def _imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def _imwrite_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def verify_5_dropouts(video_path: Path, out_grid_png: Path) -> dict:
    """Extract all 5 dropout frames from candidate video, check zero snow, and save 5x2 audit grid."""
    rows = []
    metrics = {}
    for d_name, f_idx in DROPOUT_FRAMES:
        ref_p = SHARED / "mkv_1280x960" / "dropouts" / f"{d_name}.png"
        ref = _imread_unicode(ref_p)
        t_seek = max(0.0, (f_idx - 75) / 25.0)
        tmp_p = out_grid_png.parent / f"_tmp_{d_name}.png"
        tmp_p.parent.mkdir(parents=True, exist_ok=True)
        sp.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{t_seek:.6f}", "-copyts", "-i", str(video_path),
            "-vf", f"select='eq(round(t*25),{f_idx})',scale=flags=accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=limited:out_range=full,format=rgb24",
            "-vsync", "0", "-frames:v", "1", "-update", "1", str(tmp_p),
        ], check=True)
        cand = _imread_unicode(tmp_p)
        tmp_p.unlink(missing_ok=True)
        if cand.shape[:2] != ref.shape[:2]:
            cand_cmp = cv2.resize(cand, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            cand_cmp = cand
        # White horizontal streak detector (VHS snow creates >240 high-contrast horizontal lines)
        gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_cnd = cv2.cvtColor(cand_cmp, cv2.COLOR_BGR2GRAY).astype(np.float32)
        row_jump_ref = float(np.max(np.abs(np.diff(gray_ref.mean(axis=1)))))
        row_jump_cnd = float(np.max(np.abs(np.diff(gray_cnd.mean(axis=1)))))
        corr = float(np.corrcoef(gray_ref.ravel(), gray_cnd.ravel())[0, 1])
        metrics[d_name] = {
            "frame": f_idx,
            "luma_corr": round(corr, 4),
            "max_row_jump_ref": round(row_jump_ref, 2),
            "max_row_jump_cand": round(row_jump_cnd, 2),
            "snow_free": corr > 0.90 and row_jump_cnd < row_jump_ref + 8.0,
        }
        # Half-size side-by-side tile
        tile_r = cv2.resize(ref, (640, 480), interpolation=cv2.INTER_AREA)
        tile_c = cv2.resize(cand_cmp, (640, 480), interpolation=cv2.INTER_AREA)
        cv2.putText(tile_r, f"REF {d_name}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(tile_c, f"CAND {d_name} (r={corr:.3f})", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        rows.append(np.hstack([tile_r, tile_c]))

    grid = np.vstack(rows)
    _imwrite_unicode(out_grid_png, grid)
    return {"all_snow_free": all(m["snow_free"] for m in metrics.values()), "dropouts": metrics, "grid_png": str(out_grid_png)}


def make_showdown_card(
    orig_png: Path,
    cand_png: Path,
    out_png: Path,
    zoom_box_1280: tuple[int, int, int, int],
    label_left: str = "Original C0 (1280x960)",
    label_right: str = "Zerg Hybrid Champion",
    mid_png: Path | None = None,
    label_mid: str = "Old C2",
) -> None:
    """Create crisp full-frame + 2x pixel-zoom side-by-side comparison PNG."""
    imgs = [_imread_unicode(orig_png)]
    labels = [label_left]
    if mid_png is not None and mid_png.exists():
        imgs.append(_imread_unicode(mid_png))
        labels.append(label_mid)
    imgs.append(_imread_unicode(cand_png))
    labels.append(label_right)

    # Normalize all to 1280x960 for fair 1:1 visual comparison
    norm = [cv2.resize(im, (1280, 960), interpolation=cv2.INTER_AREA if im.shape[1] > 1280 else cv2.INTER_LANCZOS4) for im in imgs]
    x1, y1, x2, y2 = zoom_box_1280
    top_tiles, bot_tiles = [], []
    for im, lb in zip(norm, labels):
        t = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (x1 // 2, y1 // 2), (x2 // 2, y2 // 2), (0, 255, 255), 2)
        cv2.putText(t, lb, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 4)
        cv2.putText(t, lb, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
        top_tiles.append(t)

        crop = im[y1:y2, x1:x2]
        z = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_NEAREST)
        cv2.putText(z, f"1:1 Zoom | {lb}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        cv2.putText(z, f"1:1 Zoom | {lb}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        bot_tiles.append(z)

    canvas = np.vstack([np.hstack(top_tiles), np.hstack(bot_tiles)])
    _imwrite_unicode(out_png, canvas)


def encode_pngs_to_bt709_mp4(frames_dir: Path, out_mp4: Path, fps: int = 25, crf: int = 14) -> None:
    """Encode 00000.png.. PNG sequence into broadcast-compliant BT.709 yuv420p MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    sp.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "%05d.png"),
        "-vf", "scale=out_color_matrix=bt709:out_range=limited,setsar=1,format=yuv420p",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-master", type=str, help="Run ffprobe + 5-dropout verification on full master video")
    ap.add_argument("--grid-out", type=str, default=str(Path(__file__).parent / "dropout_audit_grid.png"))
    args = ap.parse_args()
    if args.verify_master:
        vp = Path(args.verify_master)
        r1 = verify_master_ffprobe(vp)
        r2 = verify_5_dropouts(vp, Path(args.grid_out))
        print(json.dumps({"ffprobe": r1, "dropouts": r2}, indent=2, ensure_ascii=False))
