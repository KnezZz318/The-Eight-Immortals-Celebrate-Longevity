#!/usr/bin/env python3
"""
Team 5 (zerg-wide-faces) 4-Way Face Restoration Showdown on ALL 4 Torture Keyframes!
Tests sequentially with tiny peak VRAM (<1.5 GB) and tiny peak RAM:
  W1: GPEN-BFR-512 (ONNX) + BiSeNet Crisp Head Mask + Curtain Halo Eraser
  W2: GFPGAN v1.4 (ONNX) + BiSeNet Crisp Head Mask + Curtain Halo Eraser
  W3: Adaptive CodeFormer (w=0.28-0.38 wide / 0.42-0.55 med / 0.76 closeup) + BiSeNet + Curtain Halo Eraser
  W4: Size-Adaptive Hybrid Ensemble (CodeFormer + GPEN-512 + GFPGAN-1.4) + BiSeNet + Curtain Halo Eraser
"""
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent))
from wide_face_detector import RetinaFace10GDetector
from wide_face_engine import (
    FFHQ_REF_5PTS,
    BiSeNetFaceParser,
    OnnxFaceRestorer512,
    AdaptiveCodeFormerRestorer,
    adaptive_codeformer_w,
    composite_restored_faces_on_frame,
)

BASE = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
W5 = BASE / "team5_wide_faces" / "weights"
W3 = BASE / "team3_vsr_face" / "weights"
STILLS_DIR = BASE / "team5_wide_faces" / "stills" / "showdown"
STILLS_DIR.mkdir(parents=True, exist_ok=True)


def wait_for_vram(min_free_mb: int = 1600, max_wait_s: int = 60) -> bool:
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            free_mb = int(out.splitlines()[0].strip())
            if free_mb >= min_free_mb:
                print(f"[VRAM] Free={free_mb} MiB >= {min_free_mb} MiB -> GO!", flush=True)
                return True
            print(f"[VRAM] Free={free_mb} MiB < {min_free_mb} MiB, waiting 5s...", flush=True)
        except Exception:
            return False
        time.sleep(5)
    return False


def imread_u(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))


def draw_label_bar(img: np.ndarray, text: str, bg_color=(20, 20, 20), txt_color=(255, 255, 255)) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(28, int(round(h * 0.06)))
    cv2.rectangle(out, (0, 0), (w, bar_h), bg_color, -1)
    scale = max(0.45, min(0.85, bar_h / 42.0))
    cv2.putText(out, text, (10, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, txt_color, 1, cv2.LINE_AA)
    return out


def main():
    t_start = time.time()
    c0_dir = BASE / "_shared_inputs" / "mkv_1280x960" / "keyframes"
    span_dir = BASE / "team1_openmodel" / "frames"

    scenes = [
        ("seg2_wide", "seg2_wide_f1450.png", "seg2_wide_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg3_white", "seg3_white_f10850.png", "seg3_white_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg4_sleeve", "seg4_sleeve_f17480.png", "seg4_sleeve_2xLiveActionV1_SPAN_1280x960.png"),
        ("seg5_closeup", "seg5_closeup_f22120.png", "seg5_closeup_2xLiveActionV1_SPAN_1280x960.png"),
    ]

    # Step 1: Detect all faces cleanly with RetinaFace-10G (CPU, 0 VRAM!)
    print("=== STEP 1: Multi-Scale Tiled RetinaFace-10G Detection ===", flush=True)
    det = RetinaFace10GDetector(str(W5 / "retinaface_10g.onnx"), use_gpu=False)
    scene_data = {}
    all_crops = []  # flat list of (scene_name, face_idx, face_size, crop_512)

    for sname, c0_name, span_name in scenes:
        img_c0 = imread_u(c0_dir / c0_name)
        img_span = imread_u(span_dir / span_name)
        dets = det.detect_multiscale_tiled(img_span, score_thresh=0.25, tile_score_thresh=0.25, min_face_px=18.0)
        print(f"  [{sname}] {len(dets)} faces detected (sizes: {[round(d['size'],1) for d in dets]})", flush=True)
        crops = []
        for idx, d in enumerate(dets):
            M, _ = cv2.estimateAffinePartial2D(d["pts"], FFHQ_REF_5PTS, method=cv2.LMEDS)
            crop = cv2.warpAffine(img_span, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            crops.append(crop)
            all_crops.append((sname, idx, d["size"], crop))
        scene_data[sname] = {"c0": img_c0, "span": img_span, "dets": dets, "orig_crops": crops}
    del det
    gc.collect()
    print(f"Total faces to restore across 4 torture keyframes: {len(all_crops)}", flush=True)

    # Step 2: Run GPEN-BFR-512 (ONNX)
    print("\n=== STEP 2: GPEN-BFR-512 (ONNX) ===", flush=True)
    use_gpu = wait_for_vram(1500, max_wait_s=20)
    t0 = time.time()
    gpen = OnnxFaceRestorer512(str(W5 / "gpen_bfr_512.onnx"), name="gpen512", use_gpu=use_gpu)
    gpen_outs = [gpen.restore_512(crop) for (_, _, _, crop) in all_crops]
    gpen.close()
    print(f"  GPEN-BFR-512 done: {len(gpen_outs)} faces in {time.time()-t0:.2f}s (gpu={use_gpu})", flush=True)

    # Step 3: Run GFPGAN v1.4 (ONNX)
    print("\n=== STEP 3: GFPGAN v1.4 (ONNX) ===", flush=True)
    use_gpu = wait_for_vram(1500, max_wait_s=20)
    t0 = time.time()
    gfp = OnnxFaceRestorer512(str(W5 / "gfpgan_1.4.onnx"), name="gfpgan14", use_gpu=use_gpu)
    gfp_outs = [gfp.restore_512(crop) for (_, _, _, crop) in all_crops]
    gfp.close()
    print(f"  GFPGAN v1.4 done: {len(gfp_outs)} faces in {time.time()-t0:.2f}s (gpu={use_gpu})", flush=True)

    # Step 4: Run Adaptive CodeFormer (PyTorch spandrel CUDA)
    print("\n=== STEP 4: Adaptive CodeFormer (w=0.28..0.76) ===", flush=True)
    use_gpu = wait_for_vram(1800, max_wait_s=45)
    t0 = time.time()
    cf = AdaptiveCodeFormerRestorer(str(W3 / "codeformer.pth"), device=("cuda" if use_gpu else "cpu"))
    cf_outs = []
    for (sname, idx, fsize, crop) in all_crops:
        w_val = adaptive_codeformer_w(fsize)
        cf_outs.append(cf.restore_512(crop, w=w_val))
    cf.close()
    print(f"  Adaptive CodeFormer done: {len(cf_outs)} faces in {time.time()-t0:.2f}s (gpu={use_gpu})", flush=True)

    # Step 5: Build Hybrid Ensemble crops (size-adaptive CodeFormer + GPEN-512 + GFPGAN-1.4)
    hyb_outs = []
    for i, (sname, idx, fsize, _) in enumerate(all_crops):
        c_f = cf_outs[i].astype(np.float32)
        g_f = gpen_outs[i].astype(np.float32)
        f_f = gfp_outs[i].astype(np.float32)
        if fsize < 65.0:
            # Wide stage: crisp GPEN structure + CodeFormer likeness + GFPGAN eye sharpness
            mix = 0.45 * c_f + 0.35 * g_f + 0.20 * f_f
        elif fsize < 165.0:
            # Medium stage: balanced CodeFormer + GPEN + touch of GFPGAN
            mix = 0.50 * c_f + 0.35 * g_f + 0.15 * f_f
        else:
            # Close-up: lock natural CodeFormer + gentle GPEN micro-clarity (zero rings!)
            mix = 0.72 * c_f + 0.28 * g_f
        hyb_outs.append(np.clip(np.round(mix), 0, 255).astype(np.uint8))

    # Step 6: Run BiSeNet-ResNet34 Semantic Head+Hair+Face Parsing on restored crops!
    print("\n=== STEP 5: BiSeNet-ResNet34 Crisp Head+Hair Silhouette Parsing ===", flush=True)
    t0 = time.time()
    parser = BiSeNetFaceParser(str(W5 / "bisenet_resnet_34.onnx"), use_gpu=False)
    head_masks = []
    for i, (sname, idx, fsize, _) in enumerate(all_crops):
        # Parse the clean hybrid restored crop for exact crisp hair/ears/jawline/glasses silhouette!
        feather = 3.5 if fsize < 80.0 else 4.5
        hmask, _ = parser.build_crisp_head_mask(hyb_outs[i], include_hair=True, feather_px=feather)
        head_masks.append(hmask)
    parser.close()
    print(f"  BiSeNet parsing done: {len(head_masks)} masks in {time.time()-t0:.2f}s", flush=True)

    # Group outputs back by scene
    weapon_crops = {
        "W1_GPEN512": gpen_outs,
        "W2_GFPGAN14": gfp_outs,
        "W3_CodeFormer_Adapt": cf_outs,
        "W4_Hybrid_Ensemble": hyb_outs,
    }

    # Step 7: Composite all 4 weapons on all 4 scenes + build inspection grids!
    print("\n=== STEP 6: Compositing & Building 1:1 Zoom Showdown Grids ===", flush=True)
    scene_results = {sname: {} for sname, _, _ in scenes}
    offset = 0
    for sname, _, _ in scenes:
        sd = scene_data[sname]
        n_f = len(sd["dets"])
        s_masks = head_masks[offset : offset + n_f]
        for wname, crops_all in weapon_crops.items():
            s_crops = crops_all[offset : offset + n_f]
            mode = "gfpgan" if "GFPGAN" in wname else "standard"
            comp_img = composite_restored_faces_on_frame(
                sd["span"],
                sd["dets"],
                s_crops,
                s_masks,
                mode=mode,
                enable_curtain_despill=True,
                enable_occlusion_guard=True,
            )
            scene_results[sname][wname] = comp_img
            imwrite_u(STILLS_DIR / f"{sname}_{wname}.png", comp_img)
        offset += n_f

    # Build rich 1:1 zoomed inspection grids for EACH scene!
    # 1) seg2_wide: Zoomed face strip of ALL detected elders across Baseline + 4 weapons!
    sd = scene_data["seg2_wide"]
    methods_wide = [
        ("C0 Baseline", sd["c0"]),
        ("W1 GPEN-512", scene_results["seg2_wide"]["W1_GPEN512"]),
        ("W2 GFPGAN-1.4", scene_results["seg2_wide"]["W2_GFPGAN14"]),
        ("W3 CodeFormer-Adp", scene_results["seg2_wide"]["W3_CodeFormer_Adapt"]),
        ("W4 Hybrid-Ens", scene_results["seg2_wide"]["W4_Hybrid_Ensemble"]),
    ]
    rows = []
    tile_sz = 128
    for label, img in methods_wide:
        tiles = []
        # Label tile
        lbl_tile = np.full((tile_sz, 180, 3), 18, dtype=np.uint8)
        cv2.putText(lbl_tile, label, (8, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(lbl_tile)
        for idx, d in enumerate(sd["dets"]):
            cx, cy = d["center"]
            r = int(round(max(d["size"] * 0.95, 36)))
            x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
            x1, y1 = min(img.shape[1], int(cx + r)), min(img.shape[0], int(cy + r))
            crop = img[y0:y1, x0:x1]
            crop_r = cv2.resize(crop, (tile_sz, tile_sz), interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop_r, f"#{idx+1}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(crop_r)
        rows.append(np.hstack(tiles))
    grid_wide_faces = np.vstack(rows)
    imwrite_u(STILLS_DIR / "SHOWDOWN_seg2_wide_ALL_FACES.png", grid_wide_faces)

    # Full-stage 2x2 compare for seg2_wide (crop stage band y=300..780)
    p1 = draw_label_bar(sd["c0"][300:780, :], "C0 Baseline (1280x960)")
    p2 = draw_label_bar(scene_results["seg2_wide"]["W1_GPEN512"][300:780, :], "W1: GPEN-BFR-512 + BiSeNet + Edge Despill")
    p3 = draw_label_bar(scene_results["seg2_wide"]["W3_CodeFormer_Adapt"][300:780, :], "W3: Adaptive CodeFormer (w=0.30) + BiSeNet + Edge Despill")
    p4 = draw_label_bar(scene_results["seg2_wide"]["W4_Hybrid_Ensemble"][300:780, :], "W4: Hybrid Ensemble (CF+GPEN+GFPGAN) + BiSeNet + Edge Despill")
    imwrite_u(STILLS_DIR / "SHOWDOWN_seg2_wide_STAGE.png", np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))

    # 2) seg3_white: 4 elders zoomed side-by-side across C0 + 4 weapons
    sd3 = scene_data["seg3_white"]
    # Crop band covering all 4 elders: x=170..960, y=160..460 -> resize 1.0x
    rows3 = []
    for label, img in [
        ("C0 Baseline", sd3["c0"]),
        ("W1 GPEN-512 + BiSeNet", scene_results["seg3_white"]["W1_GPEN512"]),
        ("W2 GFPGAN-1.4 + BiSeNet", scene_results["seg3_white"]["W2_GFPGAN14"]),
        ("W3 Adaptive CodeFormer + BiSeNet", scene_results["seg3_white"]["W3_CodeFormer_Adapt"]),
        ("W4 Hybrid Ensemble + BiSeNet", scene_results["seg3_white"]["W4_Hybrid_Ensemble"]),
    ]:
        strip = img[160:460, 170:960]
        rows3.append(draw_label_bar(strip, label))
    imwrite_u(STILLS_DIR / "SHOWDOWN_seg3_white_4ELDERS.png", np.vstack(rows3))

    # 3) seg4_sleeve: Focus on head-to-curtain silhouette edges + occluded elder behind sleeve + sanxian!
    sd4 = scene_data["seg4_sleeve"]
    rows4 = []
    for label, img in [
        ("C0 Baseline", sd4["c0"]),
        ("W1 GPEN-512 + BiSeNet + HaloClean", scene_results["seg4_sleeve"]["W1_GPEN512"]),
        ("W2 GFPGAN-1.4 + BiSeNet + HaloClean", scene_results["seg4_sleeve"]["W2_GFPGAN14"]),
        ("W3 Adaptive CodeFormer + BiSeNet + HaloClean", scene_results["seg4_sleeve"]["W3_CodeFormer_Adapt"]),
        ("W4 Hybrid Ensemble + BiSeNet + HaloClean", scene_results["seg4_sleeve"]["W4_Hybrid_Ensemble"]),
    ]:
        # 3 zoomed patches: (A) left elder head edge, (B) occluded elder + sleeve, (C) sanxian player head edge
        c_a = cv2.resize(img[170:440, 220:490], (320, 320), interpolation=cv2.INTER_CUBIC)
        c_b = cv2.resize(img[240:510, 460:730], (320, 320), interpolation=cv2.INTER_CUBIC)
        c_c = cv2.resize(img[360:630, 930:1200], (320, 320), interpolation=cv2.INTER_CUBIC)
        row_img = np.hstack([c_a, c_b, c_c])
        rows4.append(draw_label_bar(row_img, f"{label}  |  Left: Standing Head Edge  |  Mid: Sleeve Occlusion  |  Right: Sanxian Edge"))
    imwrite_u(STILLS_DIR / "SHOWDOWN_seg4_sleeve_EDGES.png", np.vstack(rows4))

    # 4) seg5_closeup: Foreground elder + 1:1 zoomed Sanxian player eyes (ZERO EYE RINGS audit!)
    sd5 = scene_data["seg5_closeup"]
    rows5 = []
    for label, img in [
        ("C0 Baseline", sd5["c0"]),
        ("W1 GPEN-512 + BiSeNet", scene_results["seg5_closeup"]["W1_GPEN512"]),
        ("W2 GFPGAN-1.4 + BiSeNet", scene_results["seg5_closeup"]["W2_GFPGAN14"]),
        ("W3 Adaptive CodeFormer + BiSeNet", scene_results["seg5_closeup"]["W3_CodeFormer_Adapt"]),
        ("W4 Hybrid Ensemble + BiSeNet", scene_results["seg5_closeup"]["W4_Hybrid_Ensemble"]),
    ]:
        # Left: Sanxian player eyes+face (x=20..360, y=450..870) | Right: Foreground elder (x=660..1120, y=80..540)
        c_sanx = cv2.resize(img[450:870, 20:360], (320, 380), interpolation=cv2.INTER_CUBIC)
        c_eye_zoom = cv2.resize(img[540:740, 90:290], (380, 380), interpolation=cv2.INTER_NEAREST)
        c_fg = cv2.resize(img[80:540, 660:1120], (380, 380), interpolation=cv2.INTER_CUBIC)
        row_img = np.hstack([c_sanx, c_eye_zoom, c_fg])
        rows5.append(draw_label_bar(row_img, f"{label}  |  Sanxian Face  |  Sanxian Eyes 2x (ZERO RINGS!)  |  Foreground Elder"))
    imwrite_u(STILLS_DIR / "SHOWDOWN_seg5_closeup_EYES.png", np.vstack(rows5))

    print(f"\n=== SHOWDOWN COMPLETE in {time.time()-t_start:.1f}s -> {STILLS_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
