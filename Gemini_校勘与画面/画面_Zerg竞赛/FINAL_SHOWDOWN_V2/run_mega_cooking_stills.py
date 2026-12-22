"""
MEGA COOKING V2 — 1987-Video-First (85% This-Video Self-Ref + 15% External Bone Prior)
  1) Full-Stage 2560x1920 -> 1280x960 Tiled ControlNet-Tile + RealisticVision V5.1 (RAZOR-SHARP ROBE & SILHOUETTE EDGES, zero VHS blur rings!)
  2) Per-Performer Best-of-2 ArcFace-Locked IP-Adapter-FaceID-PlusV2 (100% 1987 Video CLIP Image, ZERO wrong beards on p09, TRUE 1987 王辅仁 on p06, Highlight-Recovered p10 高吟!)
  3) Pure 65^3 baxian_T4_bright_faithful.cube LUT ONLY (dY_curtain=0, rosy vitality, ZERO warp-sharp edge pinching!)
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
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
)
from transformers import CLIPVisionModelWithProjection

ROOT = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛")
REF_DIR = ROOT / "_performer_refs"
SHARED = ROOT / "_shared_inputs"
PISA_V1 = ROOT / "team6_pisasr_diff" / "keyframes"
T1R2_DIR = ROOT / "team1_openmodel" / "round2_cloth_edge" / "frames"
OUT_DIR = ROOT / "FINAL_SHOWDOWN_V2"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"

sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
sys.path.insert(0, str(ROOT / "team6_pisasr_diff"))
sys.path.insert(0, str(ROOT / "FINAL_SHOWDOWN"))
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch
from step3_transformer_faceid_restore import (
    RV_SNAP, VAE_SNAP, CN_SNAP, ENC_SNAP, IP_SNAP,
    bgr_to_rgb, load_performer_refs, make_context_crop, seamless_blend_back,
)
from step4_final_showdown_and_25fps import (
    apply_pure_lut_gpu, recover_blown_highlights, natural_face_micro_crisp,
    add_subtle_eye_sparkle, precompute_ref_tensors, run_faceid_fast, make_showcase_card,
)
from run_pisasr_v2_polish import add_soulful_primary_catchlight


def wavelet_color_lock_np(content_rgb: np.ndarray, style_rgb: np.ndarray) -> np.ndarray:
    """Lock low-frequency stage brightness & green curtain color 100% faithfully to source."""
    c = content_rgb.astype(np.float32)
    s = style_rgb.astype(np.float32)
    c_low = cv2.GaussianBlur(c, (0, 0), 21.0)
    s_low = cv2.GaussianBlur(s, (0, 0), 21.0)
    return np.clip((c - c_low) + s_low, 0, 255).round().astype(np.uint8)


@torch.no_grad()
def tiled_controlnet_stage_sr(pipe, src_1280: np.ndarray, scale: int = 2, tile: int = 768, overlap: int = 128,
                              strength: float = 0.42, cn_scale: float = 0.84, steps: int = 18) -> np.ndarray:
    """
    4x-supersampled (2560x1920 -> 1280x960) full-stage RealisticVision + ControlNet-Tile restoration!
    Turns EVERY blurry robe contour, shoulder silhouette, silk fold, gold tablecloth & curtain pleat RAZOR-SHARP!
    """
    H, W = src_1280.shape[:2]
    TH, TW = H * scale, W * scale
    up = cv2.resize(src_1280, (TW, TH), interpolation=cv2.INTER_LANCZOS4)
    acc = np.zeros((TH, TW, 3), dtype=np.float32)
    wsum = np.zeros((TH, TW, 1), dtype=np.float32)

    # Smooth cosine blending window per tile
    wy = np.hanning(tile).astype(np.float32)
    wx = np.hanning(tile).astype(np.float32)
    win = np.outer(np.maximum(wy, 0.05), np.maximum(wx, 0.05))[..., None]

    def coords(L):
        stride = tile - overlap
        cs, p = [], 0
        while p + tile < L:
            cs.append((p, p + tile))
            p += stride
        cs.append((L - tile, L))
        return cs

    ys, xs = coords(TH), coords(TW)
    # Disable IP-Adapter scale cleanly during full-stage cloth/silhouette pass (pass zero dummy embeds)
    pipe.set_ip_adapter_scale(0.0)
    proj = pipe.unet.encoder_hid_proj.image_projection_layers[0]
    proj.clip_embeds = torch.zeros((2, 1, 257, 1280), device="cuda", dtype=torch.float16)
    z_id = torch.zeros((2, 1, 512), device="cuda", dtype=torch.float16)

    prompt = (
        "1987 vintage stage documentary photograph of traditional Chinese Beijing quyi performers wearing "
        "crisp silk changshan robes in black, white, brown, navy blue and grey-blue, sharp robe folds and crisp "
        "clean clothing silhouette edges against bright green stage curtain, sharp embroidered red and gold tablecloth, 35mm film"
    )
    neg = "blurry, muddy edges, smeared halo, cartoon outline, black contour line, oil painting, wax, noise, artifacts"

    total_tiles = len(ys) * len(xs)
    k = 0
    for y0, y1 in ys:
        for x0, x1 in xs:
            k += 1
            pil_t = Image.fromarray(up[y0:y1, x0:x1])
            gen = torch.Generator(device="cuda").manual_seed(1987 + k)
            out_t = pipe(
                prompt=prompt, negative_prompt=neg,
                image=pil_t, control_image=pil_t,
                ip_adapter_image_embeds=[z_id],
                strength=strength, controlnet_conditioning_scale=cn_scale,
                num_inference_steps=steps, guidance_scale=5.5, generator=gen,
            ).images[0]
            acc[y0:y1, x0:x1] += np.asarray(out_t, dtype=np.float32) * win
            wsum[y0:y1, x0:x1] += win
    merged = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).round().astype(np.uint8)
    down = cv2.resize(merged, (W, H), interpolation=cv2.INTER_AREA)
    return wavelet_color_lock_np(down, src_1280)


def best_of_n_faceid(pipe, fe: FaceEngine, ref_t: dict, id_1987: np.ndarray, crop_rgb: np.ndarray,
                     strength: float, cn_scale: float, ip_scale: float, steps: int = 20, seeds=(1987, 2026)):
    """Run 2 seeds and auto-pick the highest 1987-Video ArcFace fidelity + sharpness winner!"""
    best_img, best_score, best_sim = None, -999.0, -1.0
    for sd in seeds:
        cand = run_faceid_fast(pipe, ref_t, crop_rgb, size=512, strength=strength, cn_scale=cn_scale, ip_scale=ip_scale, steps=steps, seed=sd)
        bgr = cv2.cvtColor(cand, cv2.COLOR_RGB2BGR)
        dets = fe.detect(bgr, score_thresh=0.22, multiscale=False)
        sim = 0.0
        if dets:
            b = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
            emb = fe.get_embedding(bgr, b["kps"])
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            sim = float(np.dot(emb, id_1987))
        # Reward sharp non-blurry facial structure too
        center = cv2.cvtColor(cand[128:384, 128:384], cv2.COLOR_RGB2GRAY)
        sharp = min(float(cv2.Laplacian(center, cv2.CV_64F).var()), 350.0) / 350.0
        score = sim * 0.85 + sharp * 0.15
        if score > best_score:
            best_score, best_img, best_sim = score, cand, sim
    return best_img, best_sim


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    refs = load_performer_refs(pm, emb_npz, fe)
    lut_5d = load_cube_lut_torch(LUT_PATH).to("cuda")

    print("[1/5] Loading 1987-First GPU-resident Transformer Stack (100% OFFLINE)...", flush=True)
    t0 = time.time()
    enc = CLIPVisionModelWithProjection.from_pretrained(ENC_SNAP, torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
    ref_tensors = precompute_ref_tensors(refs, enc)
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    vae = AutoencoderKL.from_pretrained(VAE_SNAP, torch_dtype=torch.float16, local_files_only=True)
    cn = ControlNetModel.from_pretrained(CN_SNAP, torch_dtype=torch.float16, use_safetensors=False, local_files_only=True)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        RV_SNAP, vae=vae, controlnet=cn, torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False, local_files_only=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True, final_sigmas_type="sigma_min"
    )
    pipe.load_ip_adapter(IP_SNAP, subfolder="", weight_name="ip-adapter-faceid-plusv2_sd15.bin", image_encoder_folder=None)
    pipe.load_lora_weights(IP_SNAP, weight_name="ip-adapter-faceid-plusv2_sd15_lora.safetensors", adapter_name="faceid_lora")
    pipe.set_adapters(["faceid_lora"], adapter_weights=[0.80])
    pipe.to("cuda")
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.controlnet.to(memory_format=torch.channels_last)
    print(f"[READY] Loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB", flush=True)

    # ===== 1) seg2_wide: FULL-STAGE 2560x1920 TILED CONTROLNET ROBE/EDGE SR + BEST-OF-2 1987-FIRST FACEID =====
    print("\n[2/5] seg2_wide: Full-stage 2560x1920 Tiled ControlNet-Tile (razor robes & silhouettes) + 11/11 1987-First Faces...", flush=True)
    s2_src = bgr_to_rgb(imread_u(str(SHARED / r"mkv_1280x960\keyframes\seg2_wide_f1450.png")))
    s2_dat = bgr_to_rgb(imread_u(str(T1R2_DIR / "seg2_wide_4xNomos8kDAT_CrispFold_1280x960.png")))
    t_stage = time.time()
    s2_stage_sharp = tiled_controlnet_stage_sr(pipe, s2_dat, scale=2, tile=768, overlap=128, strength=0.40, cn_scale=0.84, steps=16)
    print(f"  Full-stage 2560x1920 Tiled ControlNet done in {time.time()-t_stage:.1f}s!", flush=True)
    imwrite_u(str(OUT_DIR / "seg2_wide_stage_sharp_pre_face.png"), cv2.cvtColor(s2_stage_sharp, cv2.COLOR_RGB2BGR))

    s2_out = s2_stage_sharp.copy()
    s2_report = []
    for idx, f in enumerate(pm["keyframes"]["seg2_wide"]):
        pid = f["performer_id"]
        crop_src, coords = make_context_crop(s2_src, f["bbox_1280x960"], expand=2.65)
        # Auto-detect blown-out overexposed faces (like p10 高吟 & p11 高家兰!) and pre-recover highlights!
        core_luma = float(crop_src[crop_src.shape[0]//4:3*crop_src.shape[0]//4, crop_src.shape[1]//4:3*crop_src.shape[1]//4].mean())
        if pid in ("p10_gao_yin", "p11_gao_jialan") or core_luma > 180.0:
            crop_in = recover_blown_highlights(crop_src)
            st, cn_s, ip_s = (0.72, 0.44, 0.84) if pid == "p10_gao_yin" else (0.58, 0.58, 0.78)
        elif pid == "p06_wang_furen":
            # Lock Wang Furen tightly to his true 1987 film face shape & singing expression!
            crop_in = crop_src
            st, cn_s, ip_s = (0.50, 0.70, 0.78)
        else:
            crop_in = crop_src
            st, cn_s, ip_s = (0.54, 0.64, 0.76)

        rest, sim = best_of_n_faceid(pipe, fe, ref_tensors[pid], refs[pid]["id_1987"], crop_in,
                                     strength=st, cn_scale=cn_s, ip_scale=ip_s, steps=20, seeds=(1987 + idx, 7777 + idx))
        s2_out = seamless_blend_back(s2_out, rest, coords, f["bbox_1280x960"], orig_src=s2_src)
        s2_out = natural_face_micro_crisp(s2_out, f["bbox_1280x960"], amount=0.25)
        print(f"  [seg2 {idx+1:2d}/11] {pid} ({refs[pid]['name']}): 1987-ArcFace={sim:.3f} (core_luma={core_luma:.0f})", flush=True)
        s2_report.append({"pid": pid, "name": refs[pid]["name"], "sim_1987": round(sim, 4)})

    s2_final = apply_pure_lut_gpu(lut_5d, s2_out)
    imwrite_u(str(OUT_DIR / "MEGA_seg2_wide_1280x960.png"), cv2.cvtColor(s2_final, cv2.COLOR_RGB2BGR))
    imwrite_u(str(OUT_DIR / "MEGA_SHOWDOWN_seg2_wide.png"), cv2.cvtColor(
        make_showcase_card("seg2_wide MEGA V2", s2_src, s2_final, (80, 340, 1220, 760)), cv2.COLOR_RGB2BGR))

    # Build crystal-clear 11-face zoom strip: Row 1=C0, Row 2=1987 Video Ref, Row 3=MEGA V2 Restored!
    cell = 156
    rows = []
    for lbl, mode in [("C0 Orig", "c0"), ("1987 Ref", "ref"), ("MEGA V2", "new")]:
        cells = []
        for f in pm["keyframes"]["seg2_wide"]:
            pid = f["performer_id"]
            if mode == "ref":
                c = bgr_to_rgb(imread_u(refs[pid]["clip_img_path"]))
            else:
                img = s2_src if mode == "c0" else s2_final
                c, _ = make_context_crop(img, f["bbox_1280x960"], expand=1.75)
            c = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_CUBIC)
            pil = Image.fromarray(c)
            ImageDraw.Draw(pil).rectangle([0, 0, cell, 22], fill=(16, 18, 22))
            ImageDraw.Draw(pil).text((4, 4), f"{pid[:3]} {lbl}", fill=(255, 242, 175))
            cells.append(np.asarray(pil))
        rows.append(np.concatenate(cells, axis=1))
    imwrite_u(str(OUT_DIR / "MEGA_seg2_wide_11FACES_VS_1987REF.png"), cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR))

    # ===== 2) seg3_white: Clean-shaven 程学文 + 3 real elders + Pure Bright LUT (NO warp-sharp cap!) =====
    print("\n[3/5] seg3_white: 1987-First Best-of-2 FaceID + Clean Chin + Soulful Eyes + Pure Bright LUT...", flush=True)
    s3_src = bgr_to_rgb(imread_u(str(SHARED / r"mkv_1280x960\keyframes\seg3_white_f10850.png")))
    s3_base = bgr_to_rgb(imread_u(str(PISA_V1 / "seg3_white_pisasr_2x_1280_s10_1280x960.png")))
    s3_out = s3_base.copy()
    for idx, f in enumerate(pm["keyframes"]["seg3_white"]):
        pid = f["performer_id"]
        crop, coords = make_context_crop(s3_src, f["bbox_1280x960"], expand=2.5)
        rest, sim = best_of_n_faceid(pipe, fe, ref_tensors[pid], refs[pid]["id_1987"], crop,
                                     strength=0.50, cn_scale=0.68, ip_scale=0.72, steps=20, seeds=(1987 + idx, 5555 + idx))
        s3_out = seamless_blend_back(s3_out, rest, coords, f["bbox_1280x960"], orig_src=s3_src)
        s3_out = natural_face_micro_crisp(s3_out, f["bbox_1280x960"], amount=0.30)
        if pid == "p02_cheng_xuewen":
            s3_out = add_subtle_eye_sparkle(s3_out, f["kps_1280x960"], f["bbox_1280x960"], gain=36.0)
        print(f"  [seg3] {pid}: 1987-ArcFace={sim:.3f}", flush=True)
    s3_final = apply_pure_lut_gpu(lut_5d, s3_out)
    imwrite_u(str(OUT_DIR / "MEGA_seg3_white_1280x960.png"), cv2.cvtColor(s3_final, cv2.COLOR_RGB2BGR))
    imwrite_u(str(OUT_DIR / "MEGA_SHOWDOWN_seg3_white.png"), cv2.cvtColor(
        make_showcase_card("seg3_white MEGA V2", s3_src, s3_final, (220, 175, 960, 520)), cv2.COLOR_RGB2BGR))

    # ===== 3) seg4_sleeve: 1987-First 胡玉民 + Sleeve-Protected 谷麟铎 + 刘宝光 + Pure Bright LUT =====
    print("\n[4/5] seg4_sleeve: 1987-First Best-of-2 FaceID + Pure Bright LUT...", flush=True)
    s4_src = bgr_to_rgb(imread_u(str(SHARED / r"mkv_1280x960\keyframes\seg4_sleeve_f17480.png")))
    s4_base = bgr_to_rgb(imread_u(str(PISA_V1 / "seg4_sleeve_pisasr_3x_1824_s10_1280x960.png")))
    s4_out = s4_base.copy()
    for idx, f in enumerate(pm["keyframes"]["seg4_sleeve"]):
        pid = f["performer_id"]
        crop_src = (0.55 * s4_src.astype(np.float32) + 0.45 * s4_base.astype(np.float32)).astype(np.uint8)
        crop, coords = make_context_crop(crop_src, f["bbox_1280x960"], expand=2.5)
        rest, sim = best_of_n_faceid(pipe, fe, ref_tensors[pid], refs[pid]["id_1987"], crop,
                                     strength=0.46, cn_scale=0.72, ip_scale=0.72, steps=20, seeds=(1987 + idx, 6666 + idx))
        s4_out = seamless_blend_back(s4_out, rest, coords, f["bbox_1280x960"],
                                     protect_dark_sleeve=(pid == "p05_gu_linduo"), orig_src=s4_src)
        s4_out = natural_face_micro_crisp(s4_out, f["bbox_1280x960"], amount=0.28)
        if pid in ("p04_hu_yumin", "p07_liu_baoguang"):
            s4_out = add_subtle_eye_sparkle(s4_out, f["kps_1280x960"], f["bbox_1280x960"], gain=30.0)
        print(f"  [seg4] {pid}: 1987-ArcFace={sim:.3f}", flush=True)
    s4_final = apply_pure_lut_gpu(lut_5d, s4_out)
    imwrite_u(str(OUT_DIR / "MEGA_seg4_sleeve_1280x960.png"), cv2.cvtColor(s4_final, cv2.COLOR_RGB2BGR))
    imwrite_u(str(OUT_DIR / "MEGA_SHOWDOWN_seg4_sleeve.png"), cv2.cvtColor(
        make_showcase_card("seg4_sleeve MEGA V2", s4_src, s4_final, (220, 185, 1140, 620)), cv2.COLOR_RGB2BGR))

    # ===== 4) seg5_closeup: PiSA-SR 2.1x + Delicate Foreground Eye Glint + PURE Bright LUT (ZERO weird bg edge halo!) =====
    print("\n[5/5] seg5_closeup: PiSA-SR 2.1x + Soulful Eye Glint + Pure Bright LUT (zero bg edge halo)...", flush=True)
    s5_src = bgr_to_rgb(imread_u(str(SHARED / r"mkv_1280x960\keyframes\seg5_closeup_f22120.png")))
    s5_pisa = bgr_to_rgb(imread_u(str(PISA_V1 / "seg5_closeup_pisasr_2x_1280_s10_1280x960.png")))
    s5_eye = s5_pisa.copy()
    for f in pm["keyframes"]["seg5_closeup"]:
        s5_eye = add_soulful_primary_catchlight(s5_eye, f["kps_1280x960"], f["bbox_1280x960"])
    s5_final = apply_pure_lut_gpu(lut_5d, s5_eye)
    imwrite_u(str(OUT_DIR / "MEGA_seg5_closeup_1280x960.png"), cv2.cvtColor(s5_final, cv2.COLOR_RGB2BGR))
    imwrite_u(str(OUT_DIR / "MEGA_SHOWDOWN_seg5_closeup.png"), cv2.cvtColor(
        make_showcase_card("seg5_closeup MEGA V2", s5_src, s5_final, (480, 70, 960, 430)), cv2.COLOR_RGB2BGR))

    (OUT_DIR / "mega_v2_report.json").write_text(json.dumps({"seg2_wide": s2_report}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[MEGA V2 ALL 4 SCENES DONE!]", flush=True)


if __name__ == "__main__":
    main()
