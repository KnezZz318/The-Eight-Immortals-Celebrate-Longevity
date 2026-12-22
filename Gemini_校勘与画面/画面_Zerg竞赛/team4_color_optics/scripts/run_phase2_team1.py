"""Phase 2 Fusion Round 1: Team 1 OpenModelDB Champions + Team 4 v5 Vibrant Bright-Stage Finishing."""
from pathlib import Path
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from fuse_ai_champions import fuse_still, fuse_video

T1_FRAMES = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\frames")
T1_CLIPS = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\team1_openmodel\clips")
SCENES = ["seg2_wide", "seg3_white", "seg4_sleeve", "seg5_closeup"]

MODELS = [
    ("T1_4xRealPLKSR", "4xNomosWebPhoto_RealPLKSR_1440x1080.png", "4xNomosWebPhoto_RealPLKSR_1280x960_25fps.mp4"),
    ("T1_2xSPAN",      "2xLiveActionV1_SPAN_1280x960.png",        "2xLiveActionV1_SPAN_1280x960_25fps.mp4"),
]

def main():
    t0 = time.perf_counter()
    for tag, png_suf, mp4_suf in MODELS:
        for sc in SCENES:
            in_png = T1_FRAMES / f"{sc}_{png_suf}"
            in_mp4 = T1_CLIPS / f"{sc}_{mp4_suf}"
            fuse_still(in_png, sc, tag, mode="optical", grain=0.0, copy_brain=(tag == "T1_4xRealPLKSR"))
            fuse_video(in_mp4, sc, tag, mode="lut", grain=0.0)
    print(f"ALL Team 1 Phase 2 Fusions complete in {time.perf_counter()-t0:.1f}s!")

if __name__ == "__main__":
    main()
