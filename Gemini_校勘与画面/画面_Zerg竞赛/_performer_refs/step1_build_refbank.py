"""
step1_build_refbank.py — Builds the complete 12-Performer Historical + 1987 Reference Bank:
  1. Extracts & aligns (512x512 + 112x112) top crisp external portraits (胡玉民, 高家兰, 章学楷, 李仲山, 刘宝光).
  2. Extracts & aligns (512x512 + 112x112) top crisp 1987 close-up portraits for ALL 12 performers.
  3. Maps every visible face in seg2_wide f1450, seg3_white f10850, seg4_sleeve f17480, seg5_closeup f22120.
  4. Saves performer_map.json + embeddings.npz + scores Raw vs PiSA-SR 2.1x vs PiSA-SR 3.0x with ArcFace.
"""
import os
import sys
import glob
import json
import cv2
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from face_engine import FaceEngine, imread_u, imwrite_u, align_face

ROOT_ZERG = r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛"
SHARED_KF = os.path.join(ROOT_ZERG, "_shared_inputs", "mkv_1280x960", "keyframes")
PISASR_KF = os.path.join(ROOT_ZERG, "team6_pisasr_diff", "keyframes")

# Exact verified 12-performer roster in left-to-right stage order (slots 1..12 in seg2_wide)
PERFORMERS = [
    {"slot": 1,  "id": "p01_he_jianfeng",  "name": "何剑峰", "role": "演唱",    "credit_dir": "02_何剑峰", "robe": "黑色长衫",     "facial_notes": "银灰发、年长清瘦、无须",             "ext_src": None},
    {"slot": 2,  "id": "p02_cheng_xuewen", "name": "程学文", "role": "演唱",    "credit_dir": "03_程学文", "robe": "浅白淡紫长衫", "facial_notes": "微秃额高、面颊圆润、完全无胡须(净面)", "ext_src": None},
    {"slot": 3,  "id": "p03_zhang_xuekai", "name": "章学楷", "role": "演唱",    "credit_dir": "04_章学楷", "robe": "浅棕长衫",     "facial_notes": "高额、浓眉有神、净面",               "ext_src": "BV1384y157cJ (~05:18, 1994)"},
    {"slot": 4,  "id": "p04_hu_yumin",     "name": "胡玉民", "role": "演唱",    "credit_dir": "10_胡玉民", "robe": "深蓝白袖口长衫","facial_notes": "光头/秃顶、高颧骨、深眼窝、唇周薄须", "ext_src": "BV14v411z7Ky (《杜十娘》)"},
    {"slot": 5,  "id": "p05_gu_linduo",    "name": "谷麟铎", "role": "司鼓",    "credit_dir": "11_谷麟铎", "robe": "深灰蓝长衫",   "facial_notes": "顶秃两侧白发、圆脸、台桌后司鼓",       "ext_src": None},
    {"slot": 6,  "id": "p06_wang_furen",   "name": "王辅仁", "role": "领唱",    "credit_dir": "01_王辅仁", "robe": "暖褐长衫",     "facial_notes": "黑发浓密、国字圆脸、净面慈祥",         "ext_src": "Baidu Baike 8030797 (HTTP 403 gated; 1987 self-refs used)"},
    {"slot": 7,  "id": "p07_liu_baoguang", "name": "刘宝光", "role": "三弦伴奏","credit_dir": "12_刘宝光", "robe": "浅灰白长衫",   "facial_notes": "坐姿弹三弦、黑发后梳、净面",           "ext_src": "BV1384y157cJ (1994 伴奏章学楷)"},
    {"slot": 8,  "id": "p08_pang_guisheng","name": "庞贵生", "role": "演唱",    "credit_dir": "05_庞贵生", "robe": "浅蓝紫长衫",   "facial_notes": "瘦长脸、微秃、净面",                 "ext_src": None},
    {"slot": 9,  "id": "p09_li_zhongshan", "name": "李仲山", "role": "演唱",    "credit_dir": "06_李仲山", "robe": "中棕长衫",     "facial_notes": "后梳波浪发、宽颌、1987未戴镜(1994戴镜)","ext_src": "BV1384y157cJ (~46:18, 1994)"},
    {"slot": 10, "id": "p10_gao_yin",      "name": "高吟",   "role": "演唱",    "credit_dir": "07_高吟",   "robe": "灰蓝长衫",     "facial_notes": "短黑发、圆脸、略矮",                 "ext_src": None},
    {"slot": 11, "id": "p11_gao_jialan",   "name": "高家兰", "role": "演唱",    "credit_dir": "08_高家兰", "robe": "深灰褐长衫",   "facial_notes": "银灰发、清癯慈目、净面",               "ext_src": "BV1384y157cJ (~02:30-03:05, 1994)"},
    {"slot": 12, "id": "p12_li_jian",      "name": "李吉安", "role": "演唱",    "credit_dir": "09_李吉安", "robe": "灰蓝长衫",     "facial_notes": "秃顶、标志性黑框眉线眼镜、净面",       "ext_src": None},
]

# External frame folders and frame selection rules (pick cleanest largest frontal/3/4 faces)
EXT_SOURCES = {
    "p04_hu_yumin":     (os.path.join(THIS_DIR, "ext_frames", "hu_yumin_BV14v411z7Ky"), list(range(1, 22))),
    "p11_gao_jialan":   (os.path.join(THIS_DIR, "ext_frames", "gao_jialan_closeup"), list(range(1, 14))),
    "p03_zhang_xuekai": (os.path.join(THIS_DIR, "ext_frames", "zhang_xuekai_BV1384y157cJ"), list(range(24, 41))),
    "p09_li_zhongshan": (os.path.join(THIS_DIR, "ext_frames", "li_zhongshan_BV1384y157cJ"), list(range(22, 40))),
}

# For each 1987 credit/solo folder, specify which frame(s) and x-range belong strictly to that performer
# (avoiding picking an adjacent bystander during the credit pan!)
SELF_1987_HINTS = {
    "p01_he_jianfeng":  [("t_0385.0s.png", (0.35, 0.72)), ("t_0400.0s.png", (0.25, 0.58)), ("t_0017.6s.png", (0.20, 0.55))],
    "p02_cheng_xuewen": [("t_0450.0s.png", (0.45, 0.85)), ("t_0460.0s.png", (0.50, 0.88)), ("t_0435.0s.png", (0.48, 0.82)), ("t_0019.6s.png", (0.35, 0.75))],
    "p03_zhang_xuekai": [("t_0255.0s.png", (0.35, 0.70)), ("t_0023.1s.png", (0.38, 0.78)), ("t_0022.4s.png", (0.35, 0.75))],
    "p04_hu_yumin":     [("t_0665.0s.png", (0.25, 0.58)), ("t_0690.0s.png", (0.20, 0.55)), ("t_0712.0s.png", (0.25, 0.55))],
    "p05_gu_linduo":    [("t_0040.8s.png", (0.15, 0.52)), ("t_0041.4s.png", (0.15, 0.52)), ("t_0042.1s.png", (0.15, 0.52))],
    "p06_wang_furen":   [("t_0085.0s.png", (0.35, 0.70)), ("t_0105.0s.png", (0.40, 0.72)), ("t_0014.8s.png", (0.35, 0.72)), ("t_0598.0s.png", (0.35, 0.70)), ("t_0620.0s.png", (0.35, 0.70)), ("t_0745.0s.png", (0.35, 0.70)), ("t_0990.0s.png", (0.35, 0.70))],
    "p07_liu_baoguang": [("t_0045.1s.png", (0.58, 0.96)), ("t_0045.8s.png", (0.58, 0.96)), ("t_0046.5s.png", (0.58, 0.96))],
    "p08_pang_guisheng":[("t_0490.0s.png", (0.55, 0.88)), ("t_0498.0s.png", (0.58, 0.90)), ("t_0026.2s.png", (0.25, 0.75))],
    "p09_li_zhongshan": [("t_0935.0s.png", (0.35, 0.72)), ("t_0918.0s.png", (0.45, 0.82)), ("t_0955.0s.png", (0.38, 0.75)), ("t_0028.9s.png", (0.25, 0.72))],
    "p10_gao_yin":      [("t_0031.3s.png", (0.25, 0.65)), ("t_0030.8s.png", (0.25, 0.65)), ("t_0518.0s.png", (0.45, 0.72)), ("t_0512.0s.png", (0.45, 0.72))],
    "p11_gao_jialan":   [("t_0033.6s.png", (0.25, 0.70)), ("t_0033.1s.png", (0.25, 0.70)), ("t_0034.1s.png", (0.25, 0.70)), ("t_0560.0s.png", (0.45, 0.75)), ("t_0575.0s.png", (0.45, 0.75))],
    "p12_li_jian":      [("t_0035.9s.png", (0.35, 0.85)), ("t_0035.4s.png", (0.35, 0.85)), ("t_0830.0s.png", (0.35, 0.72)), ("t_0870.0s.png", (0.35, 0.75)), ("t_0315.0s.png", (0.40, 0.75))],
}


def sharpness_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def frontal_score(kps: np.ndarray) -> float:
    """1.0 = perfectly frontal, smaller = turned profile."""
    le, re, nose = kps[0], kps[1], kps[2]
    eye_dist = np.linalg.norm(re - le) + 1e-5
    mid_x = 0.5 * (le[0] + re[0])
    asym = abs(nose[0] - mid_x) / eye_dist
    return float(max(0.0, 1.0 - 1.5 * asym))


def pick_best_face_in_xrange(faces, img_w, x_lo, x_hi):
    cands = []
    for f in faces:
        cx = 0.5 * (f["bbox"][0] + f["bbox"][2]) / img_w
        if x_lo <= cx <= x_hi:
            area = (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1])
            cands.append((area * f["score"], f))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1]


def main():
    eng = FaceEngine(use_cuda=False)
    ext_faces_dir = os.path.join(THIS_DIR, "ext_faces")
    self_faces_dir = os.path.join(THIS_DIR, "self_1987_faces")
    os.makedirs(ext_faces_dir, exist_ok=True)
    os.makedirs(self_faces_dir, exist_ok=True)

    embeddings = {}
    ext_meta = {}
    self_meta = {}

    print("=== 1. Extracting External Crisp Reference Portraits ===")
    for pid, (fdir, frame_ids) in EXT_SOURCES.items():
        scored = []
        for fid in frame_ids:
            fp = os.path.join(fdir, f"f_{fid:03d}.png")
            if not os.path.exists(fp):
                continue
            img = imread_u(fp)
            faces = eng.detect(img, score_thresh=0.35, multiscale=False)
            if not faces:
                continue
            # Pick largest face in frame
            f = max(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))
            bw = f["bbox"][2] - f["bbox"][0]
            if bw < 35:
                continue
            f512, _ = align_face(img, f["kps"], 512)
            f112, _ = align_face(img, f["kps"], 112)
            sharp = sharpness_score(f512[140:400, 130:380])
            front = frontal_score(f["kps"])
            rank = bw * (0.5 + 0.5 * front) * (sharp ** 0.35) * f["score"]
            scored.append((rank, bw, sharp, front, fp, f512, f112, f))

        scored.sort(key=lambda t: t[0], reverse=True)
        # Keep top 4 diverse frames (at least 2s apart if possible)
        selected = []
        used_idx = []
        for item in scored:
            idx = int(os.path.basename(item[4]).split("_")[1].split(".")[0])
            if all(abs(idx - u) >= 2 for u in used_idx) or len(selected) < 2:
                selected.append(item)
                used_idx.append(idx)
            if len(selected) >= 4:
                break

        pdir = os.path.join(ext_faces_dir, pid)
        os.makedirs(pdir, exist_ok=True)
        embs = []
        saved_paths = []
        for k, (rank, bw, sharp, front, fp, f512, f112, f) in enumerate(selected):
            out512 = os.path.join(pdir, f"ext_{k:02d}_512.png")
            imwrite_u(out512, f512)
            embs.append(eng.get_embedding_from_aligned_112(f112))
            saved_paths.append(out512)
        if embs:
            mean_e = np.mean(embs, axis=0)
            mean_e /= (np.linalg.norm(mean_e) + 1e-8)
            embeddings[f"{pid}_ext"] = mean_e.astype(np.float32)
            ext_meta[pid] = {
                "count": len(saved_paths),
                "best_face_px": round(float(selected[0][1]), 1),
                "files_512": saved_paths,
            }
            print(f"  {pid}: {len(saved_paths)} external faces (best {selected[0][1]:.0f}px, front={selected[0][3]:.2f})")

    print("\n=== 2. Extracting 1987 Self-Reference Close-Ups for ALL 12 Performers ===")
    for p in PERFORMERS:
        pid = p["id"]
        cdir = os.path.join(THIS_DIR, "self_1987_frames", p["credit_dir"])
        hints = SELF_1987_HINTS[pid]
        scored = []
        for fname, (xlo, xhi) in hints:
            fp = os.path.join(cdir, fname)
            if not os.path.exists(fp):
                continue
            img = imread_u(fp)
            ih, iw = img.shape[:2]
            faces = eng.detect(img, score_thresh=0.25, multiscale=True)
            f = pick_best_face_in_xrange(faces, iw, xlo, xhi)
            if f is None:
                continue
            bw = f["bbox"][2] - f["bbox"][0]
            f512, _ = align_face(img, f["kps"], 512)
            f112, _ = align_face(img, f["kps"], 112)
            sharp = sharpness_score(f512[140:400, 130:380])
            front = frontal_score(f["kps"])
            rank = bw * (0.5 + 0.5 * front) * (sharp ** 0.3) * f["score"]
            scored.append((rank, bw, sharp, front, fp, f512, f112, f))

        # Also add seg5_closeup for 刘宝光 & 李吉安 if sharp!
        if pid == "p07_liu_baoguang":
            fp = os.path.join(SHARED_KF, "seg5_closeup_f22120.png")
            img = imread_u(fp)
            faces = eng.detect(img, score_thresh=0.25, multiscale=True)
            f = pick_best_face_in_xrange(faces, img.shape[1], 0.0, 0.38)
            if f is not None:
                bw = f["bbox"][2] - f["bbox"][0]
                f512, _ = align_face(img, f["kps"], 512)
                f112, _ = align_face(img, f["kps"], 112)
                sharp = sharpness_score(f512[140:400, 130:380])
                front = frontal_score(f["kps"])
                scored.append((bw * 2.0 * sharp**0.3, bw, sharp, front, fp, f512, f112, f))
        elif pid == "p12_li_jian":
            fp = os.path.join(SHARED_KF, "seg5_closeup_f22120.png")
            img = imread_u(fp)
            faces = eng.detect(img, score_thresh=0.25, multiscale=True)
            f = pick_best_face_in_xrange(faces, img.shape[1], 0.50, 0.90)
            if f is not None:
                bw = f["bbox"][2] - f["bbox"][0]
                f512, _ = align_face(img, f["kps"], 512)
                f112, _ = align_face(img, f["kps"], 112)
                sharp = sharpness_score(f512[140:400, 130:380])
                front = frontal_score(f["kps"])
                scored.append((bw * 1.5 * sharp**0.3, bw, sharp, front, fp, f512, f112, f))

        scored.sort(key=lambda t: t[0], reverse=True)
        selected = scored[:4]

        pdir = os.path.join(self_faces_dir, pid)
        os.makedirs(pdir, exist_ok=True)
        embs = []
        saved_paths = []
        for k, (rank, bw, sharp, front, fp, f512, f112, f) in enumerate(selected):
            out512 = os.path.join(pdir, f"s1987_{k:02d}_512.png")
            imwrite_u(out512, f512)
            embs.append(eng.get_embedding_from_aligned_112(f112))
            saved_paths.append(out512)

        if embs:
            mean_1987 = np.mean(embs, axis=0)
            mean_1987 /= (np.linalg.norm(mean_1987) + 1e-8)
            embeddings[f"{pid}_1987"] = mean_1987.astype(np.float32)

            # Combined prototype: 0.70 * 1987_self (age-exact primary) + 0.30 * ext (bone-structure secondary)
            if f"{pid}_ext" in embeddings:
                comb = 0.70 * mean_1987 + 0.30 * embeddings[f"{pid}_ext"]
                comb /= (np.linalg.norm(comb) + 1e-8)
                cross_sim = float(np.dot(mean_1987, embeddings[f"{pid}_ext"]))
            else:
                comb = mean_1987.copy()
                cross_sim = None
            embeddings[f"{pid}_all"] = comb.astype(np.float32)

            self_meta[pid] = {
                "count": len(saved_paths),
                "best_face_px": round(float(selected[0][1]), 1),
                "best_source": os.path.basename(selected[0][4]),
                "cross_era_arcface_sim": round(cross_sim, 4) if cross_sim is not None else None,
                "files_512": saved_paths,
            }
            cs = f" | cross-era ArcFace={cross_sim:.3f}" if cross_sim is not None else ""
            print(f"  [Slot {p['slot']:2d}] {p['name']} ({pid}): {len(saved_paths)} 1987 refs (best {selected[0][1]:.0f}px){cs}")
        else:
            print(f"  WARNING: No 1987 face detected for {pid}!")

    np.savez(os.path.join(THIS_DIR, "embeddings.npz"), **embeddings)
    print(f"Saved embeddings.npz ({len(embeddings)} vectors)")

    print("\n=== 3. Mapping ALL Visible Faces in the 4 Tournament Keyframes ===")
    # Map faces in each keyframe using verified stage order & visual inspection
    # seg2_wide_f1450: slots 1..11 visible left-to-right (slot 12 李吉安 cropped off right edge in f1450)
    # seg3_white_f10850: left-to-right = (edge 何剑峰 if detected), 章学楷, 胡玉民, 程学文 (front), 谷麟铎 (behind)
    # seg4_sleeve_f17480: left-to-right = 胡玉民 (front), 谷麟铎 (behind), 刘宝光 (seated right)
    # seg5_closeup_f22120: left-to-right = 刘宝光 (bottom-left), 庞贵生 (behind 李吉安), 李吉安 (front glasses)
    scene_configs = {
        "seg2_wide": {
            "path": os.path.join(SHARED_KF, "seg2_wide_f1450.png"),
            "pisasr_path": os.path.join(PISASR_KF, "seg2_wide_pisasr_2x_1280_s10_1280x960.png"),
            # Expected approximate x-center (in 1280px) for each visible performer in f1450
            "expected": [
                (1,  "p01_he_jianfeng",   145, 445),
                (2,  "p02_cheng_xuewen",  255, 435),
                (3,  "p03_zhang_xuekai",  348, 430),
                (4,  "p04_hu_yumin",      495, 450),
                (5,  "p05_gu_linduo",     587, 465),
                (6,  "p06_wang_furen",    656, 430),
                (7,  "p07_liu_baoguang",  735, 515),
                (8,  "p08_pang_guisheng", 845, 460),
                (9,  "p09_li_zhongshan",  980, 435),
                (10, "p10_gao_yin",      1075, 475),
                (11, "p11_gao_jialan",   1185, 455),
            ]
        },
        "seg3_white": {
            "path": os.path.join(SHARED_KF, "seg3_white_f10850.png"),
            "pisasr_path": os.path.join(PISASR_KF, "seg3_white_pisasr_2x_1280_s10_1280x960.png"),
            "expected": [
                (3, "p03_zhang_xuekai", 280, 275),
                (4, "p04_hu_yumin",     555, 305),
                (2, "p02_cheng_xuewen", 750, 310),
                (5, "p05_gu_linduo",    890, 365),
            ]
        },
        "seg4_sleeve": {
            "path": os.path.join(SHARED_KF, "seg4_sleeve_f17480.png"),
            "pisasr_path": os.path.join(PISASR_KF, "seg4_sleeve_pisasr_3x_1824_s10_1280x960.png"),
            "expected": [
                (4, "p04_hu_yumin",     360, 295),
                (5, "p05_gu_linduo",    580, 365),
                (7, "p07_liu_baoguang",1055, 505),
            ]
        },
        "seg5_closeup": {
            "path": os.path.join(SHARED_KF, "seg5_closeup_f22120.png"),
            "pisasr_path": os.path.join(PISASR_KF, "seg5_closeup_pisasr_2x_1280_s10_1280x960.png"),
            "expected": [
                (7,  "p07_liu_baoguang", 180, 675),
                (8,  "p08_pang_guisheng",755, 290),
                (12, "p12_li_jian",      910, 320),
            ]
        }
    }

    p_lookup = {p["id"]: p for p in PERFORMERS}
    keyframes_map = {}

    for sname, cfg in scene_configs.items():
        raw_img = imread_u(cfg["path"])
        # Detect on BOTH raw and pisasr (pisasr helps locate tiny 35px faces in seg2_wide accurately!)
        det_raw = eng.detect(raw_img, score_thresh=0.15, multiscale=True)
        det_sr = eng.detect(imread_u(cfg["pisasr_path"]), score_thresh=0.15, multiscale=True) if os.path.exists(cfg["pisasr_path"]) else []
        all_dets = det_raw + det_sr

        mapped = []
        for slot, pid, ex, ey in cfg["expected"]:
            # Find nearest detected face center within 85px
            best_f = None
            best_d = 9999.0
            for f in all_dets:
                cx = 0.5 * (f["bbox"][0] + f["bbox"][2])
                cy = 0.5 * (f["bbox"][1] + f["bbox"][3])
                d = ((cx - ex) ** 2 + (cy - ey) ** 2) ** 0.5
                if d < best_d and d < 95.0:
                    best_d = d
                    best_f = f
            if best_f is not None:
                bbox = [round(float(v), 1) for v in best_f["bbox"]]
                kps = [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in best_f["kps"]]
                det_src = "detected"
            else:
                # Fallback approximate bbox/kps around expected center (for heavily blurred/occluded face)
                bw = 46.0 if sname == "seg2_wide" else 130.0
                bh = bw * 1.25
                bbox = [round(ex - bw/2, 1), round(ey - bh/2, 1), round(ex + bw/2, 1), round(ey + bh/2, 1)]
                kps = [
                    [round(ex - bw*0.20, 1), round(ey - bh*0.12, 1)],
                    [round(ex + bw*0.20, 1), round(ey - bh*0.12, 1)],
                    [round(ex, 1),           round(ey + bh*0.08, 1)],
                    [round(ex - bw*0.16, 1), round(ey + bh*0.26, 1)],
                    [round(ex + bw*0.16, 1), round(ey + bh*0.26, 1)],
                ]
                det_src = "fallback_anchor"

            mapped.append({
                "slot": slot,
                "performer_id": pid,
                "performer_name": p_lookup[pid]["name"],
                "role": p_lookup[pid]["role"],
                "bbox_1280x960": bbox,
                "kps_1280x960": kps,
                "det_source": det_src,
            })
        keyframes_map[sname] = mapped
        det_cnt = sum(1 for m in mapped if m["det_source"] == "detected")
        print(f"  {sname}: mapped {len(mapped)} faces ({det_cnt} directly detected by RetinaFace)")

    pmap = {
        "film": "1987 单弦群曲《八仙庆寿》 (12位曲艺名家)",
        "age_policy": "1987 self-reference close-ups are PRIMARY (exact age/hair/skin/lighting); external 1994/historical refs are SECONDARY bone-structure guidance only.",
        "external_notes": {
            "王辅仁": "https://baike.baidu.com/item/王辅仁/8030797 returned HTTP 403 anti-bot wall; strictly NOT bypassed per safety policy. Grounded via 7 crisp 1987 solo/credit close-up frames (4 solo sections).",
            "胡玉民": "Extracted from Bilibili BV14v411z7Ky (《杜十娘》) 00:00-01:00.",
            "高家兰": "Extracted from Bilibili BV1384y157cJ (1994 北京曲艺名家名段录像) 02:15-03:10 studio close-up.",
            "章学楷": "Extracted from Bilibili BV1384y157cJ (1994) 05:05-05:45 studio close-up.",
            "李仲山": "Extracted from Bilibili BV1384y157cJ (1994) 46:05-46:45 studio close-up.",
            "刘宝光": "Also appears accompanying 章学楷 in BV1384y157cJ (~05:18); crisp 1987 close-ups in seg5_closeup & 00:45 credit."
        },
        "performers": [
            {
                **p,
                "self_1987": self_meta.get(p["id"], {}),
                "external": ext_meta.get(p["id"], None),
            }
            for p in PERFORMERS
        ],
        "keyframes": keyframes_map,
    }
    pmap_path = os.path.join(THIS_DIR, "performer_map.json")
    with open(pmap_path, "w", encoding="utf-8") as f:
        json.dump(pmap, f, ensure_ascii=False, indent=2)
    print(f"Saved performer_map.json -> {pmap_path}")

    print("\n=== 4. Baseline ArcFace Identity Audit: Raw vs PiSA-SR 2.1x vs PiSA-SR 3.0x ===")
    from score_identity import score_image
    audit_all = {}
    for sname in ["seg2_wide", "seg3_white", "seg4_sleeve", "seg5_closeup"]:
        raw_p = os.path.join(SHARED_KF, {
            "seg2_wide": "seg2_wide_f1450.png",
            "seg3_white": "seg3_white_f10850.png",
            "seg4_sleeve": "seg4_sleeve_f17480.png",
            "seg5_closeup": "seg5_closeup_f22120.png",
        }[sname])
        p2x = os.path.join(PISASR_KF, f"{sname}_pisasr_2x_1280_s10_1280x960.png")
        p3x = os.path.join(PISASR_KF, f"{sname}_pisasr_3x_1824_s10_1280x960.png")
        audit_all[sname] = {}
        for label, path in [("raw", raw_p), ("pisasr_2x", p2x), ("pisasr_3x", p3x)]:
            if os.path.exists(path):
                res = score_image(path, scene=sname, engine=eng)
                audit_all[sname][label] = res
                print(f"  {sname:12s} | {label:10s} | mean_all={res['mean_cos_sim_all']:.4f} | min={res['min_cos_sim_all']:.4f} | ext={res['mean_cos_sim_ext']} | rank1={res['rank1_id_accuracy']}")
    with open(os.path.join(THIS_DIR, "baseline_arcface_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit_all, f, ensure_ascii=False, indent=2)
    print("STEP1_COMPLETE")


if __name__ == "__main__":
    main()
