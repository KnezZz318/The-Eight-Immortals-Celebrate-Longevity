"""
Builds the clean human-readable showcase gallery inside:
  E:/~Video/八仙庆寿/Gemini_校勘与画面/画质修复_人话看图区/

Produces:
  1. 01_终极定稿候选单图/ (7 crisp 1280x960 border-free PNGs with clear Chinese names)
  2. 02_三方同框对比图_原片vs旧版vs终极版/ (6 high-res 3-way comparison cards + 1:1 face/detail zoom strips!)
  3. 03_25fps动态试看短片/25fps_动态试看_白衣_挥袖_李仲山_75帧.mp4 (75-frame real-time 25fps split-screen MP4
     rendered using the EXACT border-free picture.mp4 + 1024x768 untiled overnight production engine!)
"""
import json
import os
import shutil
import subprocess as sp
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = r"E:\~Video\八仙庆寿\_hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TEMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"
os.environ["TMP"] = r"E:\~Video\八仙庆寿\_uv_tmp"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import spandrel
import torch
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

BASE_DELIV = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面")
GALLERY = BASE_DELIV / "画质修复_人话看图区"
DIR_SINGLES = GALLERY / "01_终极定稿候选单图"
DIR_COMPARE = GALLERY / "02_三方同框对比图_原片vs旧版vs终极版"
DIR_CLIPS = GALLERY / "03_25fps动态试看短片"

ROOT = BASE_DELIV / "画面_Zerg竞赛"
SOTA_DIR = ROOT / "cinema_sota"
GATE_DIR = SOTA_DIR / "out_final_gate_1024"
HYPIR_REPO = SOTA_DIR / "HYPIR"
REF_DIR = ROOT / "_performer_refs"
LUT_PATH = ROOT / "team4_color_optics" / "luts" / "baxian_T4_bright_faithful.cube"
SPAN_WEIGHT = ROOT / "team1_openmodel" / "weights" / "2xLiveActionV1_SPAN_490000.pth"
BASE_SD2 = r"E:\~Video\八仙庆寿\_hf_cache\hub\models--sd2-community--stable-diffusion-2-1-base\snapshots\4e63672c03103b6c636b8fb4119ba982469b2955"
HYPIR_WEIGHT = str(HYPIR_REPO / "weights" / "HYPIR_sd2.pth")
PIC_SRC = r"E:\~Video\八仙庆寿\试制一版\工程\picture.mp4"
MKV_SRC = r"E:\~Video\八仙庆寿\进场提示版\八仙庆寿 · 双字幕无损音轨.mkv"
PATCH_DIR = Path(r"E:\~Video\八仙庆寿\齐唱精修\工程\补帧")

sys.path.insert(0, str(HYPIR_REPO))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(ROOT / "team4_color_optics" / "scripts"))
sys.path.insert(0, str(SOTA_DIR))

from verify_picture_1024_final import (
    LORA_MODS,
    UNIVERSAL_PROMPT,
    add_soulful_eyes,
    build_adaptive_weight_map_lat,
    extract_patched_picture_608,
    fuse_5f,
    load_yuv_patches,
    soft_glare_recovery,
)
from HYPIR.enhancer.sd2 import SD2Enhancer
from HYPIR.utils.common import wavelet_reconstruction
from face_engine import FaceEngine, imread_u, imwrite_u
from cinema_optics_gpu import load_cube_lut_torch


def get_cn_font(size: int):
    for fp in [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def grab_mkv_1280(fidx: int) -> np.ndarray:
    t = max(0.0, (fidx - 50) / 25.0)
    raw = sp.check_output([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t:.6f}", "-copyts", "-i", MKV_SRC,
        "-map", "0:v:0",
        "-vf", f"select='eq(round(t*25),{fidx})',scale=flags=accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=limited:out_range=full,format=bgr24",
        "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ])
    return np.frombuffer(raw, np.uint8).reshape(960, 1280, 3).copy()


def draw_label_bar(img_bgr: np.ndarray, text: str, bar_h: int = 40, bg=(22, 26, 32), fg=(245, 248, 250)) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    canvas = Image.new("RGB", (w, h + bar_h), bg)
    canvas.paste(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), (0, bar_h))
    dr = ImageDraw.Draw(canvas)
    font = get_cn_font(22)
    dr.text((14, 7), text, fill=fg, font=font)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def make_3way_card(
    orig_608: np.ndarray,
    mkv_1280: np.ndarray,
    cand_1280: np.ndarray,
    zoom_boxes: list[tuple[str, tuple[int, int, int, int]]],
    title: str,
    out_path: Path,
):
    orig_1280 = cv2.resize(orig_608, (1280, 960), interpolation=cv2.INTER_CUBIC)
    imgs = [orig_1280, mkv_1280, cand_1280]
    col_titles = [
        "A. 原片未磨皮底版 (picture.mp4 608x456 双三次放大)",
        "B. 旧版底版 (双字幕无损音轨.mkv / C0)",
        "C. 终极AI电影级候选版 (V3-1024 无缝+面相锚定)",
    ]
    col_fg = [(230, 230, 230), (255, 220, 140), (120, 255, 200)]

    # Top row: 3 full-frame previews at 640x480 each (total width 1920!)
    top_tiles = []
    colors = [(0, 255, 255), (255, 160, 40), (100, 255, 120)]
    for im, ct, fg in zip(imgs, col_titles, col_fg):
        t = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        for bi, (_, (x1, y1, x2, y2)) in enumerate(zoom_boxes):
            cv2.rectangle(t, (x1 // 2, y1 // 2), (x2 // 2, y2 // 2), colors[bi % len(colors)], 2)
        top_tiles.append(draw_label_bar(t, ct, bar_h=38, fg=fg))
    top_row = np.hstack(top_tiles)

    # Zoom rows: each zoom box produces a 3-column 1:1 / 2x crisp comparison row (each panel 640x400)
    zoom_rows = []
    for bi, (zlabel, (x1, y1, x2, y2)) in enumerate(zoom_boxes):
        ztiles = []
        for idx, im in enumerate(imgs):
            crop = im[y1:y2, x1:x2]
            ch, cw = crop.shape[:2]
            # Fit cleanly into 640x360 keeping aspect ratio
            scale = min(640.0 / cw, 360.0 / ch)
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            z_im = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST if scale >= 1.5 else cv2.INTER_LANCZOS4)
            pad_im = np.full((360, 640, 3), 18, dtype=np.uint8)
            ox, oy = (640 - nw) // 2, (360 - nh) // 2
            pad_im[oy:oy + nh, ox:ox + nw] = z_im
            tag = ["原片", "旧版MKV", "终极AI版"][idx]
            ztiles.append(draw_label_bar(pad_im, f"局部放大 [{zlabel}] — {tag}", bar_h=34, bg=(28, 32, 40), fg=col_fg[idx]))
        zoom_rows.append(np.hstack(ztiles))

    body = np.vstack([top_row] + zoom_rows)
    final = draw_label_bar(body, title, bar_h=48, bg=(12, 16, 22), fg=(255, 255, 255))
    imwrite_u(str(out_path), final)


def main():
    for d in (GALLERY, DIR_SINGLES, DIR_COMPARE, DIR_CLIPS):
        d.mkdir(parents=True, exist_ok=True)

    patches = load_yuv_patches()

    # 1. Copy 7 clean single full-res PNGs with plain Chinese names
    single_map = [
        ("GATE_1024_seg2_wide.png", "01_全景_八仙齐唱_f01450.png"),
        ("GATE_1024_seg3_white.png", "02_白衣近中景_程学文章学楷胡玉民_f10850.png"),
        ("GATE_1024_seg4_sleeve.png", "03_挥袖动作_胡玉民刘宝光_f17480.png"),
        ("GATE_1024_seg5_closeup.png", "04_近景特写_李吉安刘宝光庞贵生_f22120.png"),
        ("GATE_1024_seg6_lizhongshan.png", "05_单人特写_李仲山_f23375.png"),
        ("GATE_1024_dropout_d1_f00341.png", "06_雪花区修复验证_摇摄_f00341.png"),
        ("GATE_1024_dropout_d5_f23275.png", "07_雪花区修复验证_近景_f23275.png"),
    ]
    for src_name, dst_name in single_map:
        src_p = GATE_DIR / src_name
        assert src_p.exists(), f"Missing gate image: {src_p}"
        shutil.copy2(src_p, DIR_SINGLES / dst_name)
    print("[GALLERY] Copied 7 crisp single-frame candidate PNGs.", flush=True)

    # 2. Build 6 crisp 3-way Side-by-Side + 1:1 Zoom Comparison Cards!
    cards = [
        (
            "seg2_wide", 1450,
            "对比01_全景_八仙齐唱_面部清晰度与右端八角鼓防幻觉_f01450.png",
            "场景01 全景八仙齐唱 (f1450 / 00:58.00) — 检查: 11位先生轮廓与长袍、右端过曝压制、最右侧八角鼓无诡异人脸",
            [
                ("中排王辅仁/胡玉民/章学楷", (360, 210, 760, 460)),
                ("右端强光区与八角鼓", (860, 220, 1260, 560)),
            ],
        ),
        (
            "seg3_white", 10850,
            "对比02_白衣近中景_程学文面相与后排牙齿眼神_f10850.png",
            "场景02 白衣近中景 (f10850 / 07:14.00) — 检查: 程学文净面无须零变脸、后排章学楷/胡玉民无诡异锯齿牙与碎发",
            [
                ("前排程学文 + 话筒手", (560, 70, 960, 440)),
                ("左后排胡玉民 + 章学楷五官", (100, 60, 640, 430)),
            ],
        ),
        (
            "seg4_sleeve", 17480,
            "对比03_挥袖动作_胡玉民手指与刘宝光眼神_f17480.png",
            "场景03 挥袖动作 (f17480 / 11:39.20) — 检查: 胡玉民举手去重影、刘宝光自然眼神不重影、蓝袍褶皱与桌布字迹",
            [
                ("胡玉民面部与举起的手指", (410, 100, 880, 500)),
                ("右后方三弦先生刘宝光五官", (950, 260, 1270, 560)),
            ],
        ),
        (
            "seg5_closeup", 22120,
            "对比04_近景特写_李吉安耳朵鼻型与庞贵生虚化_f22120.png",
            "场景04 近景特写 (f22120 / 14:44.80) — 检查: 李吉安真实鼻型/眼镜/耳朵、背景庞贵生自然景深、三弦刘宝光",
            [
                ("前景李吉安眼镜/鼻型/耳朵", (560, 140, 1060, 620)),
                ("左侧刘宝光三弦伴奏", (40, 260, 460, 660)),
            ],
        ),
        (
            "seg6_lizhongshan", 23375,
            "对比05_单人特写_李仲山面相头发与长袍_f23375.png",
            "场景05 李仲山先生专场特写 (f23375 / 15:35.00) — 检查: 100%还原李仲山真实面相、自然背头发丝、棕色长袍无塑料感",
            [
                ("李仲山面部/眼神/背头发丝", (410, 60, 920, 540)),
                ("胸前手部/长袍质感与左后刘宝光", (30, 320, 640, 820)),
            ],
        ),
    ]
    for sc, fidx, fname, title, zboxes in cards:
        orig_608 = extract_patched_picture_608(fidx, 1, patches)[0]
        mkv_1280 = grab_mkv_1280(fidx)
        cand_1280 = imread_u(str(GATE_DIR / f"GATE_1024_{sc}.png"))
        make_3way_card(orig_608, mkv_1280, cand_1280, zboxes, title, DIR_COMPARE / fname)
        print(f"  [CARD] {fname}", flush=True)

    # Also build dropout pair comparison card (f341 & f23275)
    d_rows = []
    for d_sc, fidx, d_label in [("dropout_d1_f00341", 341, "雪花区1 (f341 摇摄段)"), ("dropout_d5_f23275", 23275, "雪花区5 (f23275 李仲山前近景)")]:
        mkv_d = grab_mkv_1280(fidx)
        cand_d = imread_u(str(GATE_DIR / f"GATE_1024_{d_sc}.png"))
        t1 = draw_label_bar(cv2.resize(mkv_d, (640, 480), interpolation=cv2.INTER_AREA), f"{d_label} — 旧版无雪花参考 (MKV)", bar_h=36, fg=(255, 220, 140))
        t2 = draw_label_bar(cv2.resize(cand_d, (640, 480), interpolation=cv2.INTER_AREA), f"{d_label} — 终极AI版 (100%零雪花回退)", bar_h=36, fg=(120, 255, 200))
        d_rows.append(np.hstack([t1, t2]))
    d_grid = draw_label_bar(np.vstack(d_rows), "对比06 历史雪花损伤区防回退抽检 (原始RAW YUV无损注入验证)", bar_h=44, bg=(12, 16, 22))
    imwrite_u(str(DIR_COMPARE / "对比06_历史雪花区防回退抽检_f341与f23275.png"), d_grid)
    print("  [CARD] 对比06_历史雪花区防回退抽检_f341与f23275.png", flush=True)

    # 3. Render fresh 75-frame (3.0s @ 25fps) BORDER-FREE split-screen preview MP4 with EXACT overnight 1024x768 engine!
    print("\n[PREVIEW MP4] Rendering 75-frame border-free 25fps split-screen clip (seg3 + seg4 + seg6_lizhongshan)...", flush=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xx6, yy6 = np.meshgrid(np.arange(608, dtype=np.float32), np.arange(456, dtype=np.float32))
    yy_lat, xx_lat = np.mgrid[:96, :128].astype(np.float32)
    fe = FaceEngine(use_cuda=False)
    lut_5d = load_cube_lut_torch(LUT_PATH).cuda()
    span = spandrel.ModelLoader().load_from_file(str(SPAN_WEIGHT)).cuda().eval()

    hypir = SD2Enhancer(
        base_model_path=BASE_SD2, weight_path=HYPIR_WEIGHT,
        lora_modules=LORA_MODS, lora_rank=256, model_t=200, coeff_t=185, device="cuda",
    )
    hypir.init_models()
    hypir.G = hypir.G.to(memory_format=torch.channels_last)
    hypir.vae = hypir.vae.to(memory_format=torch.channels_last)
    hypir.vae.disable_tiling()
    hypir.prepare_inputs(batch_size=1, prompt=UNIVERSAL_PROMPT)
    hypir.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    out_mp4 = DIR_CLIPS / "25fps_动态试看_白衣_挥袖_李仲山_75帧.mp4"
    ff_enc = sp.Popen([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x960", "-r", "25", "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=limited,setsar=1,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-crf", "15",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", str(out_mp4),
    ], stdin=sp.PIPE)

    font_tag = get_cn_font(26)
    segs = [
        ("片段1/3：白衣近中景（程学文/章学楷/胡玉民）", 10838),
        ("片段2/3：挥袖动作（胡玉民/刘宝光）", 17468),
        ("片段3/3：李仲山先生专场特写", 23363),
    ]
    t_times = []
    for label, start_f in segs:
        buf = extract_patched_picture_608(start_f - 2, 29, patches)
        prev_z = None
        prev_gray = None
        prev_wmap = None
        last_dets = []
        last_wide = False
        for i in range(25):
            f5 = buf[i:i + 5]
            torch.cuda.synchronize(); ts = time.time()
            fused = fuse_5f(dis, xx6, yy6, f5)
            cur_gray = cv2.cvtColor(f5[2], cv2.COLOR_BGR2GRAY)
            # Detect faces every 3rd frame (exact production stride=3!) with EMA smoothing
            if (i % 3 == 0) or (prev_wmap is None):
                wm_raw, last_dets, last_wide = build_adaptive_weight_map_lat(fe, fused)
                w_map_lat = wm_raw if prev_wmap is None else (0.72 * wm_raw + 0.28 * prev_wmap)
                prev_wmap = w_map_lat
            else:
                w_map_lat = prev_wmap

            nat_in = soft_glare_recovery(fused) if last_wide else fused
            ref_in = soft_glare_recovery(f5[2]) if last_wide else f5[2]

            with torch.no_grad():
                rgb_in = cv2.cvtColor(nat_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                t_in = torch.from_numpy(rgb_in).permute(2, 0, 1).unsqueeze(0).cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sp2 = span(t_in).float().clamp(0, 1)
                lq = F.interpolate(sp2, size=(768, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
                rgb_ref = cv2.cvtColor(ref_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                ref_t = F.interpolate(torch.from_numpy(rgb_ref).permute(2, 0, 1).unsqueeze(0).cuda(),
                                      size=(768, 1024), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

                lq_cl = (lq * 2.0 - 1.0).to(dtype=hypir.weight_dtype, memory_format=torch.channels_last)
                z_anc = hypir.vae.encode(lq_cl).latent_dist.mode()
                z_in = z_anc * hypir.vae.config.scaling_factor
                eps = hypir.G(z_in, hypir.inputs["timesteps"], encoder_hidden_states=hypir.inputs["c_txt"]["text_embed"]).sample
                z_hyp = hypir.scheduler.step(eps, 185, z_in).pred_original_sample / hypir.vae.config.scaling_factor
                wm = torch.from_numpy(w_map_lat)[None, None].cuda().to(dtype=z_anc.dtype)
                z_mix = z_anc * (1.0 - wm) + z_hyp * wm

                # Optical-flow-gated latent temporal EMA (0.18 max weight, scene-cut safe!)
                if (prev_z is not None) and (prev_gray is not None):
                    if float(np.abs(cur_gray.astype(np.float32) - prev_gray.astype(np.float32)).mean()) <= 22.0:
                        flow_p = dis.calc(cur_gray, prev_gray, None)
                        fx = cv2.resize(flow_p[..., 0], (128, 96), interpolation=cv2.INTER_AREA) * (128.0 / 608.0)
                        fy = cv2.resize(flow_p[..., 1], (128, 96), interpolation=cv2.INTER_AREA) * (96.0 / 456.0)
                        gx = ((xx_lat + fx) / 127.0) * 2.0 - 1.0
                        gy = ((yy_lat + fy) / 95.0) * 2.0 - 1.0
                        grid_t = torch.from_numpy(np.stack([gx, gy], axis=-1))[None].cuda().to(dtype=z_mix.dtype)
                        prev_warped = F.grid_sample(prev_z, grid_t, mode="bilinear", padding_mode="border", align_corners=True)
                        ldiff = (z_mix - prev_warped).float().abs().mean(dim=1, keepdim=True)
                        ema_w = (0.18 * torch.exp(-((ldiff / 0.35) ** 2))).to(dtype=z_mix.dtype)
                        z_mix = z_mix * (1.0 - ema_w) + prev_warped * ema_w
                prev_z = z_mix.detach()
                prev_gray = cur_gray

                x = hypir.vae.decode(z_mix.to(dtype=hypir.weight_dtype)).sample.float()
                x = ((x + 1.0) * 0.5).clamp(0.0, 1.0)
                x = wavelet_reconstruction(x, ref_t.float()).clamp(0.0, 1.0)
                x = F.interpolate(x, size=(960, 1280), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
                bgr = cv2.cvtColor((x[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
                bgr = add_soulful_eyes(bgr, last_dets)
                rgb_e = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t_lut = torch.from_numpy(rgb_e).float().cuda() / 255.0
                out_lut = F.grid_sample(lut_5d, (t_lut * 2.0 - 1.0).view(1, 1, 960, 1280, 3),
                                        mode="bilinear", padding_mode="border", align_corners=True)
                out_rgb = (out_lut[0, :, 0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
            torch.cuda.synchronize(); t_times.append(time.time() - ts)

            # Compose split-screen Left=Original picture.mp4 | Right=V3-1024 Champion
            orig_up = cv2.resize(f5[2], (1280, 960), interpolation=cv2.INTER_CUBIC)
            sbs = out_bgr.copy()
            sbs[:, :640] = orig_up[:, :640]
            cv2.line(sbs, (640, 0), (640, 960), (0, 255, 255), 2)
            pil = Image.fromarray(cv2.cvtColor(sbs, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(pil)
            dr.rectangle([0, 0, 1280, 44], fill=(16, 20, 26))
            dr.text((16, 7), f"左：原片底版 | {label}", fill=(235, 235, 235), font=font_tag)
            dr.text((656, 7), "右：终极AI电影级候选版 (V3-1024)", fill=(120, 255, 205), font=font_tag)
            ff_enc.stdin.write(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR).tobytes())
        print(f"  [MP4 SEG DONE] {label} | mean={np.mean(t_times[-25:]):.3f}s/f", flush=True)

    ff_enc.stdin.close()
    ff_enc.wait()
    print(f"[GALLERY + PREVIEW COMPLETE] {out_mp4} | steady={np.median(t_times[3:]):.3f}s/f", flush=True)


if __name__ == "__main__":
    main()
