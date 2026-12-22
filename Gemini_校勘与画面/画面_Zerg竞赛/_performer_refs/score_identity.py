"""
score_identity.py — Objective ArcFace (InsightFace w600k_r50) Identity-Lock Verifier for《八仙庆寿》.
Scores cosine identity similarity of EVERY restored face in seg2_wide / seg3_white / seg4_sleeve / seg5_closeup
against the 12-Performer Historical + 1987 Reference Bank (_performer_refs/embeddings.npz + performer_map.json).

Usage:
  python score_identity.py --image <path.png> --scene seg4_sleeve [--json out.json]
  python score_identity.py --image <path.png> --scene auto
"""
import os
import sys
import json
import argparse
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from face_engine import FaceEngine, imread_u

REF_MAP_PATH = os.path.join(THIS_DIR, "performer_map.json")
EMB_PATH = os.path.join(THIS_DIR, "embeddings.npz")


def load_reference_bank():
    with open(REF_MAP_PATH, "r", encoding="utf-8") as f:
        pmap = json.load(f)
    npz = np.load(EMB_PATH, allow_pickle=True)
    ref_bank = {}
    for k in npz.files:
        ref_bank[k] = npz[k]
    return pmap, ref_bank


def bbox_iou(a, b):
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-6)


def infer_scene_name(image_path: str) -> str:
    low = os.path.basename(image_path).lower()
    for s in ["seg2_wide", "seg3_white", "seg4_sleeve", "seg5_closeup"]:
        if s in low or s.split("_")[0] in low:
            return s
    return "unknown"


def score_image(image_path: str, scene: str = "auto", engine: FaceEngine = None, use_cuda: bool = False):
    if engine is None:
        engine = FaceEngine(use_cuda=use_cuda)
    pmap, ref_bank = load_reference_bank()
    if scene == "auto":
        scene = infer_scene_name(image_path)

    img = imread_u(image_path)
    ih, iw = img.shape[:2]
    # Scale factor from 1280x960 reference map to candidate image
    sx = iw / 1280.0
    sy = ih / 960.0

    # Detect faces on candidate image
    det_faces = engine.detect(img, score_thresh=0.20, multiscale=True)

    scene_entries = pmap.get("keyframes", {}).get(scene, [])
    results = []
    for entry in scene_entries:
        pid = entry["performer_id"]
        pname = entry["performer_name"]
        ref_bbox = np.array(entry["bbox_1280x960"], dtype=np.float32)
        scaled_bbox = np.array([ref_bbox[0] * sx, ref_bbox[1] * sy, ref_bbox[2] * sx, ref_bbox[3] * sy], dtype=np.float32)
        scaled_kps = np.array(entry["kps_1280x960"], dtype=np.float32) * np.array([sx, sy], dtype=np.float32)

        # Match best detected face near expected slot; fall back to mapped kps if detector missed tiny face
        best_f = None
        best_iou = 0.0
        for f in det_faces:
            iou = bbox_iou(scaled_bbox, f["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_f = f

        if best_f is not None and best_iou >= 0.25:
            kps_use = best_f["kps"]
            det_score = best_f["score"]
            matched_det = True
        else:
            kps_use = scaled_kps
            det_score = 0.0
            matched_det = False

        emb = engine.get_embedding(img, kps_use)

        # Compare against combined mean, external-only (if exists), and self-1987-only prototypes
        rec = {
            "slot": entry.get("slot"),
            "performer_id": pid,
            "performer_name": pname,
            "role": entry.get("role", ""),
            "face_px_1280": int(round(ref_bbox[2] - ref_bbox[0])),
            "matched_det": matched_det,
            "det_iou": round(float(best_iou), 3),
            "det_score": round(float(det_score), 3),
        }
        proto_all_key = f"{pid}_all"
        proto_ext_key = f"{pid}_ext"
        proto_1987_key = f"{pid}_1987"
        if proto_all_key in ref_bank:
            rec["cos_sim_all"] = round(float(np.dot(emb, ref_bank[proto_all_key])), 4)
        if proto_ext_key in ref_bank:
            rec["cos_sim_ext"] = round(float(np.dot(emb, ref_bank[proto_ext_key])), 4)
        if proto_1987_key in ref_bank:
            rec["cos_sim_1987"] = round(float(np.dot(emb, ref_bank[proto_1987_key])), 4)

        # Check top-1 nearest performer in the 12-person gallery (rank-1 identity lock check)
        best_id, best_sim = None, -1.0
        for p in pmap["performers"]:
            k_all = f"{p['id']}_all"
            if k_all in ref_bank:
                s = float(np.dot(emb, ref_bank[k_all]))
                if s > best_sim:
                    best_sim = s
                    best_id = p["id"]
        rec["nearest_performer_id"] = best_id
        rec["nearest_sim"] = round(best_sim, 4)
        rec["rank1_match"] = (best_id == pid)
        results.append(rec)

    sims_all = [r["cos_sim_all"] for r in results if "cos_sim_all" in r]
    sims_ext = [r["cos_sim_ext"] for r in results if "cos_sim_ext" in r]
    rank1_hits = sum(1 for r in results if r.get("rank1_match"))
    summary = {
        "image": image_path,
        "resolution": [iw, ih],
        "scene": scene,
        "num_mapped_faces": len(results),
        "mean_cos_sim_all": round(float(np.mean(sims_all)), 4) if sims_all else 0.0,
        "min_cos_sim_all": round(float(np.min(sims_all)), 4) if sims_all else 0.0,
        "mean_cos_sim_ext": round(float(np.mean(sims_ext)), 4) if sims_ext else None,
        "rank1_id_accuracy": f"{rank1_hits}/{len(results)}",
        "faces": results,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description="Score ArcFace Identity Similarity against 12-Performer Reference Bank")
    ap.add_argument("--image", required=True, help="Path to candidate restored PNG/JPG")
    ap.add_argument("--scene", default="auto", choices=["auto", "seg2_wide", "seg3_white", "seg4_sleeve", "seg5_closeup"])
    ap.add_argument("--json", dest="json_out", default=None, help="Optional JSON output path")
    ap.add_argument("--cuda", action="store_true", help="Use CUDAExecutionProvider for ONNXRuntime")
    args = ap.parse_args()

    summary = score_image(args.image, scene=args.scene, use_cuda=args.cuda)
    print(f"=== Identity Lock Report: {os.path.basename(args.image)} ({summary['scene']}, {summary['resolution'][0]}x{summary['resolution'][1]}) ===")
    print(f"Mean ArcFace Sim (All Refs): {summary['mean_cos_sim_all']:.4f} | Min: {summary['min_cos_sim_all']:.4f} | Ext Mean: {summary['mean_cos_sim_ext']} | Rank-1 Lock: {summary['rank1_id_accuracy']}")
    for r in summary["faces"]:
        ext_s = f"{r['cos_sim_ext']:.3f}" if "cos_sim_ext" in r else "  -  "
        ok = "OK" if r["rank1_match"] else f"DRIFT->{r['nearest_performer_id']}({r['nearest_sim']:.3f})"
        print(f"  [Slot {str(r['slot']):>2s}] {r['performer_name']:4s} ({r['face_px_1280']:3d}px) | all={r.get('cos_sim_all',0):.3f} | 1987={r.get('cos_sim_1987',0):.3f} | ext={ext_s} | {ok}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved JSON: {args.json_out}")


if __name__ == "__main__":
    main()
