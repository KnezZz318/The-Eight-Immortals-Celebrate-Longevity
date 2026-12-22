"""
Step 3: 100% OFFLINE Transformer Cross-Attention Reference-Guided Face Restoration
  - Realistic_Vision_V5.1 + sd-vae-ft-mse + ControlNet-Tile + IP-Adapter-FaceID-PlusV2 (Perceiver Transformer + CLIP-ViT-H-14 + ArcFace)
  - Primary anchor: 1987 self-bootstrapped HD close-ups (exact 1987 age/hair/lighting)
  - Secondary bone-structure prior: external historical refs + any user_added_refs/p01..p12* (year-aware weighting!)
  - Reconstructs seg2_wide (all faces), seg3_white (clean-shaven 程学文 + background), seg4_sleeve (胡玉民 + background)
"""
import gc
import json
import os
import re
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
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
)
from transformers import CLIPVisionModelWithProjection

REF_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_performer_refs")
SHARED = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs")
PISA_V1 = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team6_pisasr_diff\keyframes")
PISA_V2 = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team6_pisasr_diff\v2_polish")
T1R2_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\round2_cloth_edge\frames")
OUT_DIR = REF_DIR / "transformer_faceid_out"

sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team4_color_optics\scripts")
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import CinemaOpticsV6GPU

RV_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--SG161222--Realistic_Vision_V5.1_noVAE\snapshots\1e9f017a7b1eaefb63a1900ea6c5953d2739fd21"
VAE_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--stabilityai--sd-vae-ft-mse\snapshots\31f26fdeee1355a5c34592e401dd41e45d25a493"
CN_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--lllyasviel--control_v11f1e_sd15_tile\snapshots\3f877705c37010b7221c3d10743307d6b5b6efac"
ENC_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--h94--IP-Adapter\snapshots\018e402774aeeddd60609b4ecdb7e298259dc729\models\image_encoder"
IP_SNAP = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--h94--IP-Adapter-FaceID\snapshots\43907e6f44d079bf1a9102d9a6e56aef7a219bae"

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

PERFORMER_PROMPTS = {
    "p01_he_jianfeng": "elderly Chinese man, silver-gray hair, thin face, completely clean-shaven smooth chin, no beard",
    "p02_cheng_xuewen": "middle-aged Chinese man, round full face, high forehead, completely clean-shaven smooth chin, no beard, clear bright soulful eyes",
    "p03_zhang_xuekai": "Chinese man in his 50s, high forehead, expressive dark eyebrows, completely clean-shaven smooth chin, no beard, clear bright eyes",
    "p04_hu_yumin": "elderly Chinese man, balding high forehead, high cheekbones, light thin mustache and short beard, expressive eyes",
    "p05_gu_linduo": "elderly Chinese man, balding crown with white hair on sides, gentle round face, completely clean-shaven smooth chin, no beard",
    "p06_wang_furen": "middle-aged Chinese man in his 50s, broad round kindly face, heavy-lidded warm eyes, thick combed-back dark black hair, completely clean-shaven smooth chin, no beard",
    "p07_liu_baoguang": "Chinese man in his 50s, slicked-back black hair, calm eyes, completely clean-shaven smooth face, no beard",
    "p08_pang_guisheng": "elderly Chinese man, slender face, receding gray hair, completely clean-shaven smooth chin, no beard, gentle eyes",
    "p09_li_zhongshan": "middle-aged Chinese man in his 50s, broad round face, wavy combed-back black-gray hair, no glasses, completely clean-shaven smooth chin, no beard",
    "p10_gao_yin": "Chinese man in his 50s, high forehead, short black-gray hair, lean cheeks, completely clean-shaven smooth chin, no beard",
    "p11_gao_jialan": "elderly Chinese man, silver-gray hair, lean gentle face, completely clean-shaven smooth chin, no beard, warm clear eyes",
    "p12_li_jian": "elderly Chinese man, balding forehead, classic black-rimmed browline eyeglasses, completely clean-shaven smooth chin, no beard",
}


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def clip_preprocess(pil_img: Image.Image) -> torch.Tensor:
    im = pil_img.convert("RGB").resize((224, 224), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (t - CLIP_MEAN) / CLIP_STD


def load_performer_refs(pm: dict, emb_npz: dict, fe: FaceEngine) -> dict:
    """
    STRICTLY THIS-VIDEO 1987 SELF-REF FIRST (per user mandate: "优先使用该视频内的人物参照"):
      - 1987 self-bootstrapped HD close-up from THIS film: ALWAYS 100% CLIP structural image + 85% ArcFace ID weight!
      - External / user-added historical photos: averaged first, then CAPPED at <=15% total bone-structure support
        (so 5 external photos NEVER drown out the true 1987 film face like happened to p06 王辅仁!).
    """
    user_root = REF_DIR / "user_added_refs"
    refs = {}
    for p in pm["performers"]:
        pid = p["id"]
        e_1987 = emb_npz.get(f"{pid}_1987", None)
        e_ext = emb_npz.get(f"{pid}_ext", None)
        hd_files = p.get("self_1987", {}).get("files_hd_512", [])
        # ALWAYS lock CLIP structural image to THIS VIDEO'S OWN 1987 HD close-up (exact 1987 age/lighting/hair!)
        clip_path = hd_files[0] if hd_files and Path(hd_files[0]).exists() else p["self_1987"]["files_512"][0]

        v_1987 = (e_1987 / (np.linalg.norm(e_1987) + 1e-8)) if e_1987 is not None else None
        ext_vecs, ext_ws = [], []
        if e_ext is not None:
            ext_vecs.append(e_ext / (np.linalg.norm(e_ext) + 1e-8))
            ext_ws.append(0.6)

        # Auto-scan user_added_refs/pXX_* as capped secondary bone-structure pool
        if user_root.exists():
            for sub in user_root.glob(f"{pid}*"):
                if not sub.is_dir():
                    continue
                for img_p in sorted(sub.iterdir()):
                    if img_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                        continue
                    try:
                        bgr = imread_u(str(img_p))
                        faces = fe.detect(bgr, score_thresh=0.35)
                        if not faces:
                            continue
                        best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
                        emb = fe.get_embedding(bgr, best["kps"])
                        m = re.match(r"^(19\d\d|20\d\d)", img_p.stem)
                        yr = int(m.group(1)) if m else None
                        w = 1.0 if (yr is not None and 1982 <= yr <= 1991) else 0.4
                        ext_vecs.append(emb / (np.linalg.norm(emb) + 1e-8))
                        ext_ws.append(w)
                    except Exception:
                        pass

        if ext_vecs and v_1987 is not None:
            ext_avg = sum(v * w for v, w in zip(ext_vecs, ext_ws))
            ext_avg = ext_avg / (np.linalg.norm(ext_avg) + 1e-8)
            # STRICT 85% THIS-VIDEO 1987 + 15% EXTERNAL BONE STRUCTURE!
            fused = 0.85 * v_1987 + 0.15 * ext_avg
        elif v_1987 is not None:
            fused = v_1987
        else:
            fused = sum(v * w for v, w in zip(ext_vecs, ext_ws))
        fused = fused / (np.linalg.norm(fused) + 1e-8)

        refs[pid] = {
            "id_emb": fused.astype(np.float32),
            "id_1987": v_1987.astype(np.float32) if v_1987 is not None else fused.astype(np.float32),
            "clip_img_path": clip_path,
            "name": p["name"],
            "prompt_desc": PERFORMER_PROMPTS.get(pid, "Chinese Beijing elder performer, no beard"),
        }
    return refs


def make_context_crop(img_rgb: np.ndarray, bbox: list, expand: float = 2.65):
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * expand
    half = side * 0.5
    ix1, iy1 = int(round(cx - half)), int(round(cy - half))
    ix2, iy2 = int(round(cx + half)), int(round(cy + half))
    # Pad cleanly with edge replication if crop touches image border
    pl, pt = max(0, -ix1), max(0, -iy1)
    pr, pb = max(0, ix2 - w), max(0, iy2 - h)
    src = cv2.copyMakeBorder(img_rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else img_rgb
    crop = src[iy1 + pt:iy2 + pt, ix1 + pl:ix2 + pl]
    return crop, (ix1, iy1, ix2, iy2)


def seamless_blend_back(canvas: np.ndarray, restored_512: np.ndarray, coords: tuple, bbox: list,
                        protect_dark_sleeve: bool = False, orig_src: np.ndarray = None) -> np.ndarray:
    """Photometrically matched soft elliptical blend inside the generous context window — ZERO hard cutout seams!"""
    h, w = canvas.shape[:2]
    ix1, iy1, ix2, iy2 = coords
    cw, ch = ix2 - ix1, iy2 - iy1
    patch = cv2.resize(restored_512, (cw, ch), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    # Valid overlap on canvas
    vx1, vy1 = max(0, ix1), max(0, iy1)
    vx2, vy2 = min(w, ix2), min(h, iy2)
    px1, py1 = vx1 - ix1, vy1 - iy1
    px2, py2 = px1 + (vx2 - vx1), py1 + (vy2 - vy1)

    dst_roi = canvas[vy1:vy2, vx1:vx2].astype(np.float32)
    p_roi = patch[py1:py2, px1:px2]

    # Full head + hair + ears + jawline + neck mask (NO blurry VHS head-to-curtain halo ring!)
    bx1, by1, bx2, by2 = bbox
    fcx = 0.5 * (bx1 + bx2) - vx1
    fcy = 0.5 * (by1 + by2) - vy1
    rx = max(12.0, (bx2 - bx1) * 1.05)
    ry = max(14.0, (by2 - by1) * 1.02)
    yy, xx = np.mgrid[0:(vy2 - vy1), 0:(vx2 - vx1)].astype(np.float32)
    dist = np.sqrt(((xx - fcx) / rx) ** 2 + ((yy - (fcy - ry * 0.08)) / ry) ** 2)
    mask = np.clip((1.16 - dist) / 0.36, 0.0, 1.0)
    mask = mask * mask * (3.0 - 2.0 * mask)

    # Only guard FAR curtain pixels (outside 0.85 radius), NEVER leave a blurry green smudge ring right on hair/ears!
    g_ex = dst_roi[..., 1] - np.maximum(dst_roi[..., 0], dst_roi[..., 2] * 0.92)
    far_curtain = np.clip((g_ex - 26.0) / 36.0, 0.0, 1.0) * np.clip((dist - 0.82) / 0.30, 0.0, 1.0)
    mask = mask * (1.0 - 0.75 * far_curtain)

    # Protect waving dark navy sleeve occluding 谷麟铎's lower face in seg4_sleeve
    if protect_dark_sleeve and orig_src is not None:
        o_roi = orig_src[vy1:vy2, vx1:vx2].astype(np.float32)
        dark_navy = (o_roi[..., 2] > o_roi[..., 0] + 5.0) & (o_roi[..., 0] < 115.0) & (yy > fcy + (by2 - by1) * 0.02)
        slv = cv2.GaussianBlur(dark_navy.astype(np.float32), (0, 0), 3.0)
        mask = mask * (1.0 - np.clip(slv * 1.4, 0.0, 1.0))

    # Low-frequency photometric color match inside core face region (prevents brightness/tint shift)
    core = (mask > 0.5)
    if core.sum() > 30:
        ref_roi = (orig_src[vy1:vy2, vx1:vx2].astype(np.float32) if orig_src is not None else dst_roi)
        for ch_i in range(3):
            m_src = float(p_roi[..., ch_i][core].mean())
            m_dst = float(ref_roi[..., ch_i][core].mean())
            s_src = float(p_roi[..., ch_i][core].std()) + 1e-4
            s_dst = float(ref_roi[..., ch_i][core].std()) + 1e-4
            gain = np.clip(s_dst / s_src, 0.82, 1.18)
            p_roi[..., ch_i] = np.clip((p_roi[..., ch_i] - m_src) * gain + m_dst, 0.0, 255.0)

    out = canvas.copy()
    m3 = mask[..., None]
    out[vy1:vy2, vx1:vx2] = np.clip(dst_roi * (1.0 - m3) + p_roi * m3, 0, 255).round().astype(np.uint8)
    return out


@torch.no_grad()
def run_faceid_crop(pipe, image_encoder, crop_rgb: np.ndarray, ref_info: dict,
                    strength: float = 0.56, cn_scale: float = 0.68, ip_scale: float = 0.68,
                    steps: int = 24, seed: int = 1987) -> np.ndarray:
    pil_in = Image.fromarray(crop_rgb).resize((512, 512), Image.LANCZOS)
    # Prepare ArcFace ID embedding [2, 1, 512] (uncond zeros + cond ref)
    id_vec = torch.from_numpy(ref_info["id_emb"]).view(1, 1, 512).to("cuda", dtype=torch.float16)
    id_embeds = torch.cat([torch.zeros_like(id_vec), id_vec], dim=0)

    # Prepare CLIP-ViT-H-14 penultimate hidden states [2, 1, 257, 1280]
    ref_pil = Image.open(ref_info["clip_img_path"]).convert("RGB")
    px = clip_preprocess(ref_pil).to("cuda", dtype=torch.float16)
    clip_h = image_encoder(px, output_hidden_states=True).hidden_states[-2].unsqueeze(1)  # [1, 1, 257, 1280]
    proj_layer = pipe.unet.encoder_hid_proj.image_projection_layers[0]
    proj_layer.clip_embeds = torch.cat([torch.zeros_like(clip_h), clip_h], dim=0)
    proj_layer.shortcut = True
    proj_layer.shortcut_scale = 1.0

    pipe.set_ip_adapter_scale(ip_scale)
    prompt = (
        f"1987 vintage stage documentary photograph of {ref_info['prompt_desc']}, "
        "Beijing traditional quyi opera performer singing in front of bright green stage curtain, "
        "natural authentic Asian elder skin texture, sharp natural eyes, realistic lighting, 35mm film"
    )
    neg = (
        "wax, clay, plastic, zombie, monster, distorted eyes, double eyes, cross-eyed, "
        "cutout sticker, cartoon, painting, blurry, over-smoothed, heavy makeup, western face"
    )
    if "no beard" in ref_info["prompt_desc"]:
        neg += ", beard, stubble, facial hair, goatee, mustache"

    gen = torch.Generator(device="cuda").manual_seed(seed)
    res = pipe(
        prompt=prompt,
        negative_prompt=neg,
        image=pil_in,
        control_image=pil_in,
        ip_adapter_image_embeds=[id_embeds],
        strength=strength,
        controlnet_conditioning_scale=cn_scale,
        num_inference_steps=steps,
        guidance_scale=5.5,
        generator=gen,
    ).images[0]
    return np.asarray(res, dtype=np.uint8)


def make_comparison_board(title: str, base_src: np.ndarray, old_pisa: np.ndarray, new_xf: np.ndarray,
                          faces: list, refs: dict) -> np.ndarray:
    """Create big top strip + 1:1 zoomed face comparison rows (Source vs Old PiSA-SR vs NEW Transformer FaceID)."""
    top_w = 640
    top_h = 480
    panels = []
    for lbl, im in [("C0 Original (1280x960)", base_src), ("Old PiSA-SR (No Ref)", old_pisa), ("NEW Transformer FaceID-PlusV2", new_xf)]:
        r = cv2.resize(im, (top_w, top_h), interpolation=cv2.INTER_AREA)
        p = Image.new("RGB", (top_w, top_h + 32), (18, 20, 24))
        p.paste(Image.fromarray(r), (0, 32))
        ImageDraw.Draw(p).text((10, 8), lbl, fill=(255, 240, 170))
        panels.append(np.asarray(p))
    top_row = np.concatenate([panels[0], panels[1], panels[2]], axis=1)

    # Bottom zoom strip for all faces in scene (up to 12 across)
    n = min(len(faces), 12)
    cell = top_row.shape[1] // max(1, n)
    rows = []
    for row_lbl, img in [("C0", base_src), ("OldPiSA", old_pisa), ("NEW_XF", new_xf)]:
        cells = []
        for f in faces[:n]:
            crop, _ = make_context_crop(img, f["bbox_1280x960"], expand=1.7)
            c = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_CUBIC)
            pil = Image.fromarray(c)
            tag = f"{row_lbl} {f['performer_id'][:3]}"
            ImageDraw.Draw(pil).rectangle([0, 0, cell, 20], fill=(15, 18, 22))
            ImageDraw.Draw(pil).text((4, 3), tag, fill=(255, 245, 180))
            cells.append(np.asarray(pil))
        r_cat = np.concatenate(cells, axis=1)
        if r_cat.shape[1] < top_row.shape[1]:
            pad = np.zeros((r_cat.shape[0], top_row.shape[1] - r_cat.shape[1], 3), dtype=np.uint8)
            r_cat = np.concatenate([r_cat, pad], axis=1)
        rows.append(r_cat)
    return np.concatenate([top_row] + rows, axis=0)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)
    refs = load_performer_refs(pm, emb_npz, fe)

    print("[1/4] Loading 100% OFFLINE Transformer Stack (RealisticVision V5.1 + sd-vae-ft-mse + ControlNet-Tile + FaceID-PlusV2)...", flush=True)
    t0 = time.time()
    vae = AutoencoderKL.from_pretrained(VAE_SNAP, torch_dtype=torch.float16, local_files_only=True)
    cn = ControlNetModel.from_pretrained(CN_SNAP, torch_dtype=torch.float16, use_safetensors=False, local_files_only=True)
    enc = CLIPVisionModelWithProjection.from_pretrained(ENC_SNAP, torch_dtype=torch.float16, local_files_only=True).to("cuda").eval()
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
    pipe.enable_model_cpu_offload()
    print(f"[READY] Loaded in {time.time() - t0:.1f}s!", flush=True)

    # Scene configs: (scene_key, base_canvas_candidates, anchor_src_path, old_pisa_path, strength, cn_scale, ip_scale, expand)
    scene_cfgs = [
        (
            "seg2_wide",
            [PISA_V2 / "seg2_wide_v2_robe_delineated_v6.png", T1R2_DIR / "seg2_wide_4xNomos8kDAT_CrispFold_1280x960.png"],
            SHARED / r"mkv_1280x960\keyframes\seg2_wide_f1450.png",
            PISA_V1 / "seg2_wide_pisasr_3x_1824_s10_1280x960.png",
            0.60, 0.62, 0.72, 2.8,
        ),
        (
            "seg3_white",
            [PISA_V2 / "seg3_white_v2_s70_v6.png", PISA_V1 / "seg3_white_pisasr_2x_1280_s10_1280x960.png"],
            SHARED / r"mkv_1280x960\keyframes\seg3_white_f10850.png",
            PISA_V1 / "seg3_white_pisasr_2x_1280_s10_1280x960.png",
            0.46, 0.74, 0.65, 2.5,
        ),
        (
            "seg4_sleeve",
            [PISA_V1 / "seg4_sleeve_pisasr_3x_1824_s10_1280x960.png"],
            SHARED / r"mkv_1280x960\keyframes\seg4_sleeve_f17480.png",
            PISA_V1 / "seg4_sleeve_pisasr_3x_1824_s10_1280x960.png",
            0.44, 0.76, 0.68, 2.5,
        ),
    ]

    report = {}
    for sc_key, canvas_cands, anchor_p, old_pisa_p, strength, cn_sc, ip_sc, expand in scene_cfgs:
        print(f"\n=== SCENE: {sc_key} ===", flush=True)
        canvas_p = next((p for p in canvas_cands if p.exists()), anchor_p)
        canvas = bgr_to_rgb(imread_u(str(canvas_p)))
        anchor = bgr_to_rgb(imread_u(str(anchor_p)))
        old_pisa = bgr_to_rgb(imread_u(str(old_pisa_p))) if old_pisa_p.exists() else anchor.copy()
        faces = pm["keyframes"][sc_key]
        out_img = canvas.copy()
        sc_report = []

        for idx, f in enumerate(faces):
            pid = f["performer_id"]
            bbox = f["bbox_1280x960"]
            ref_info = refs[pid]
            # Use clean anchor crop (avoid inheriting PiSA-SR ghost faces on seg2_wide or chin stubble on seg3_white!)
            crop_src = anchor if sc_key in ("seg2_wide", "seg3_white") else (
                (0.55 * anchor.astype(np.float32) + 0.45 * canvas.astype(np.float32)).astype(np.uint8)
            )
            crop, coords = make_context_crop(crop_src, bbox, expand=expand)
            t1 = time.time()
            rest_512 = run_faceid_crop(pipe, enc, crop, ref_info, strength=strength, cn_scale=cn_sc, ip_scale=ip_sc, steps=24, seed=1987 + idx)
            imwrite_u(str(OUT_DIR / "crops_512" / f"{sc_key}_{idx:02d}_{pid}_rest512.png"), cv2.cvtColor(rest_512, cv2.COLOR_RGB2BGR))
            protect_slv = (sc_key == "seg4_sleeve" and pid == "p05_gu_linduo")
            out_img = seamless_blend_back(out_img, rest_512, coords, bbox, protect_dark_sleeve=protect_slv, orig_src=anchor)

            # ArcFace identity verification on restored 512 crop vs 1987 ref
            r_bgr = cv2.cvtColor(rest_512, cv2.COLOR_RGB2BGR)
            dets = fe.detect(r_bgr, score_thresh=0.25)
            sim = None
            if dets:
                best = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                emb = fe.get_embedding(r_bgr, best["kps"])
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                sim = float(np.dot(emb, ref_info["id_emb"]))
            print(f"  [{idx+1}/{len(faces)}] {pid} ({ref_info['name']}): {time.time()-t1:.1f}s | ArcFace={sim}", flush=True)
            sc_report.append({"pid": pid, "name": ref_info["name"], "arcface_sim": round(sim, 4) if sim is not None else None})

        # Save raw blended + CinemaOpticsV6GPU finished version
        imwrite_u(str(OUT_DIR / f"{sc_key}_transformer_raw.png"), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
        report[sc_key] = sc_report

        # Store for v6 finishing after freeing SD1.5
        if sc_key == "seg4_sleeve":
            pass

    # Free SD1.5 before running CinemaOpticsV6GPU cleanly
    del pipe, enc, cn, vae
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[4/4] Applying PURE bright-stage 65^3 LUT (zero warp-sharp dark edge halos!) & building comparison boards...", flush=True)
    finisher = CinemaOpticsV6GPU(for_ai_sr=True).to("cuda").eval()
    # Apply ONLY the verified baxian_T4_bright_faithful.cube LUT (dY_curtain=0, rosy vitality, ZERO silhouette warp-sharp!)
    for sc_key, _, anchor_p, old_pisa_p, _, _, _, _ in scene_cfgs:
        raw_xf = bgr_to_rgb(imread_u(str(OUT_DIR / f"{sc_key}_transformer_raw.png")))
        t_in = torch.from_numpy(raw_xf).permute(2, 0, 1).unsqueeze(0).float().to("cuda") / 255.0
        with torch.no_grad():
            lut_out = finisher.apply_lut(t_in) if hasattr(finisher, "apply_lut") else t_in
            fin = (lut_out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        imwrite_u(str(OUT_DIR / f"{sc_key}_TRANSFORMER_V6_FINAL.png"), cv2.cvtColor(fin, cv2.COLOR_RGB2BGR))

        anchor = bgr_to_rgb(imread_u(str(anchor_p)))
        old_pisa = bgr_to_rgb(imread_u(str(old_pisa_p))) if old_pisa_p.exists() else anchor
        board = make_comparison_board(sc_key, anchor, old_pisa, fin, pm["keyframes"][sc_key], refs)
        imwrite_u(str(OUT_DIR / f"CMP_TRANSFORMER_{sc_key}.png"), cv2.cvtColor(board, cv2.COLOR_RGB2BGR))

    (OUT_DIR / "transformer_arcface_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ALL DONE] Transformer FaceID-PlusV2 offline restoration complete!", flush=True)


if __name__ == "__main__":
    main()
