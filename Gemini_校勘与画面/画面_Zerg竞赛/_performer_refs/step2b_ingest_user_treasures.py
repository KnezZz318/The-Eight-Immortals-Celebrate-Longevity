"""
Step 2b (100% OFFLINE): Ingest user's new historical treasures into user_added_refs/p01..p12*:
  - 1988_wang_furen_duo.jpg (left gentleman -> p06_wang_furen)
  - 1987_stage_photo_all12.jpg (EXACT 1987 stage photo -> ArcFace auto-match!)
  - 1989_troupe_group_photo.jpg (25+ troupe portrait -> ArcFace auto-match!)
  - 1989_BV13v4y1Z7o9_baxian_rehearsal.mp4 (1989 rehearsal video -> sample sharpest frames + ArcFace auto-match!)
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

REF_DIR = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_performer_refs")
USER_DIR = REF_DIR / "user_added_refs"
GRP_DIR = USER_DIR / "_group_photos"
VID_1989 = REF_DIR / "ext_raw" / "1989_BV13v4y1Z7o9_baxian_rehearsal.mp4"

sys.path.insert(0, str(REF_DIR))
from face_engine import FaceEngine, align_face, imread_u, imwrite_u


def save_aligned(bgr: np.ndarray, kps: np.ndarray, dst_path: Path):
    f512, _ = align_face(bgr, kps, out_size=512)
    imwrite_u(str(dst_path), f512)
    return f512


def main():
    pm = json.loads((REF_DIR / "performer_map.json").read_text(encoding="utf-8"))
    emb_npz = dict(np.load(REF_DIR / "embeddings.npz"))
    fe = FaceEngine(use_cuda=False)

    # Map pid -> folder & normalized reference vector (1987 + ext)
    pid_dirs = {}
    pid_vecs = {}
    for p in pm["performers"]:
        pid = p["id"]
        matches = list(USER_DIR.glob(f"{pid}*"))
        pid_dirs[pid] = matches[0] if matches else (USER_DIR / pid)
        pid_dirs[pid].mkdir(parents=True, exist_ok=True)
        v = emb_npz[f"{pid}_1987"].copy()
        if f"{pid}_ext" in emb_npz:
            v = 0.7 * (v / (np.linalg.norm(v) + 1e-8)) + 0.3 * (emb_npz[f"{pid}_ext"] / (np.linalg.norm(emb_npz[f"{pid}_ext"]) + 1e-8))
        pid_vecs[pid] = v / (np.linalg.norm(v) + 1e-8)

    # 1) Duo photo of 王辅仁 (left person) + update p06_wang_furen reference vector using both uploaded clear portraits!
    p06_dir = pid_dirs["p06_wang_furen"]
    duo_p = GRP_DIR / "1988_wang_furen_duo.jpg"
    if duo_p.exists():
        img = imread_u(str(duo_p))
        faces = fe.detect(img, score_thresh=0.35)
        if faces:
            left_face = min(faces, key=lambda f: f["bbox"][0])
            save_aligned(img, left_face["kps"], p06_dir / "1988_front_duo_02.png")
            e1 = fe.get_embedding(img, left_face["kps"])
            pid_vecs["p06_wang_furen"] = (0.5 * pid_vecs["p06_wang_furen"] + 0.5 * e1)
            pid_vecs["p06_wang_furen"] /= np.linalg.norm(pid_vecs["p06_wang_furen"]) + 1e-8
            print("[OK] Extracted 王辅仁 from 1988_wang_furen_duo.jpg", flush=True)

    solo_p = p06_dir / "1990_front_01.jpg"
    if solo_p.exists():
        img = imread_u(str(solo_p))
        faces = fe.detect(img, score_thresh=0.35)
        if faces:
            best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
            e2 = fe.get_embedding(img, best["kps"])
            pid_vecs["p06_wang_furen"] = (0.65 * pid_vecs["p06_wang_furen"] + 0.35 * e2)
            pid_vecs["p06_wang_furen"] /= np.linalg.norm(pid_vecs["p06_wang_furen"]) + 1e-8

    matched_tiles = []

    def match_image(img_bgr: np.ndarray, tag: str, yr_prefix: str, min_sim: float = 0.38):
        faces = fe.detect(img_bgr, score_thresh=0.30, multiscale=True)
        print(f"[SCAN] {tag}: detected {len(faces)} faces", flush=True)
        assigned = {}
        for idx, f in enumerate(faces):
            bw = f["bbox"][2] - f["bbox"][0]
            if bw < 24:
                continue
            emb = fe.get_embedding(img_bgr, f["kps"])
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            best_pid, best_sim = max(((pid, float(np.dot(emb, v))) for pid, v in pid_vecs.items()), key=lambda x: x[1])
            if best_sim >= min_sim:
                prev = assigned.get(best_pid)
                if prev is None or best_sim > prev[0]:
                    assigned[best_pid] = (best_sim, f, idx)
        for pid, (sim, f, idx) in sorted(assigned.items()):
            out_p = pid_dirs[pid] / f"{yr_prefix}_{tag}_{idx:02d}_sim{int(sim*100)}.png"
            f512 = save_aligned(img_bgr, f["kps"], out_p)
            print(f"  [MATCH] {tag} -> {pid} (sim={sim:.3f}, px={f['bbox'][2]-f['bbox'][0]:.0f})", flush=True)
            matched_tiles.append((f"{pid[:3]} {yr_prefix} s={sim:.2f}", cv2.cvtColor(f512, cv2.COLOR_BGR2RGB)))

    # 2) Match exact 1987 stage photo & troupe group photo
    for fn, tag, yr, th in [
        ("1987_stage_photo_all12.jpg", "stage87", "1987", 0.35),
        ("1989_troupe_group_photo.jpg", "troupe89", "1989", 0.38),
    ]:
        p = GRP_DIR / fn
        if p.exists():
            match_image(imread_u(str(p)), tag, yr, min_sim=th)

    # 3) Sample sharpest faces from 1989 rehearsal video (BV13v4y1Z7o9) every 3 seconds
    if VID_1989.exists():
        cap = cv2.VideoCapture(str(VID_1989))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(round(fps * 3.0)))
        best_per_pid = {}  # pid -> (score, bgr, kps, t_sec, sim)
        print(f"[VIDEO] Scanning 1989 rehearsal ({total}f @ {fps:.1f}fps, step={step}f)...", flush=True)
        for fi in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                continue
            faces = fe.detect(fr, score_thresh=0.40, multiscale=False)
            for f in faces:
                bw = float(f["bbox"][2] - f["bbox"][0])
                if bw < 52:
                    continue
                x1, y1, x2, y2 = [max(0, int(v)) for v in f["bbox"]]
                roi = fr[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                sharp = float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                emb = fe.get_embedding(fr, f["kps"])
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                best_pid, best_sim = max(((pid, float(np.dot(emb, v))) for pid, v in pid_vecs.items()), key=lambda x: x[1])
                if best_sim >= 0.46:
                    qual = best_sim * (bw ** 0.5) * (min(sharp, 400.0) ** 0.25)
                    prev = best_per_pid.get(best_pid)
                    if prev is None or qual > prev[0]:
                        best_per_pid[best_pid] = (qual, fr.copy(), f["kps"].copy(), fi / fps, best_sim, bw)
        cap.release()
        for pid, (qual, fr, kps, t_sec, sim, bw) in sorted(best_per_pid.items()):
            out_p = pid_dirs[pid] / f"1989_rehearsal_t{int(t_sec):04d}s_sim{int(sim*100)}.png"
            f512 = save_aligned(fr, kps, out_p)
            print(f"  [1989_VID MATCH] t={t_sec:.0f}s -> {pid} (sim={sim:.3f}, px={bw:.0f})", flush=True)
            matched_tiles.append((f"{pid[:3]} 89v s={sim:.2f}", cv2.cvtColor(f512, cv2.COLOR_BGR2RGB)))

    # 4) Build visual proof contact sheet of all auto-ingested user treasure matches
    if matched_tiles:
        cols = 6
        rows = (len(matched_tiles) + cols - 1) // cols
        sz = 200
        sheet = Image.new("RGB", (cols * sz, rows * (sz + 24)), (16, 18, 22))
        dr = ImageDraw.Draw(sheet)
        for i, (lbl, rgb) in enumerate(matched_tiles):
            r, c = divmod(i, cols)
            im = Image.fromarray(cv2.resize(rgb, (sz, sz), interpolation=cv2.INTER_AREA))
            sheet.paste(im, (c * sz, r * (sz + 24) + 24))
            dr.text((c * sz + 6, r * (sz + 24) + 5), lbl, fill=(255, 240, 170))
        imwrite_u(str(USER_DIR / "INGESTED_MATCHES_SHEET.png"), cv2.cvtColor(np.asarray(sheet), cv2.COLOR_RGB2BGR))
        print(f"[DONE] Ingested {len(matched_tiles)} high-confidence portraits -> INGESTED_MATCHES_SHEET.png", flush=True)


if __name__ == "__main__":
    main()
