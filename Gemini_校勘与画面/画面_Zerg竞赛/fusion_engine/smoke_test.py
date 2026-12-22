"""Zero-VRAM CPU smoke test for fusion_engine zone routing, curtain ΔY guard, and DIS temporal lock."""
from pathlib import Path
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zone_compositor import FusionConfig, ZoneHybridCompositor, _read_rgb, _write_rgb, DEFAULT_LUT


def main() -> None:
    shared = Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\画面_Zerg竞赛\_shared_inputs\mkv_1280x960")
    out_dir = Path(__file__).resolve().parent / "_smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = FusionConfig(use_cuda_lut=False, lut_path=str(DEFAULT_LUT), temporal_strength=0.24)
    comp = ZoneHybridCompositor(cfg)

    keys = [
        ("seg2_wide", "seg2_wide_f1450.png"),
        ("seg3_white", "seg3_white_f10850.png"),
        ("seg4_sleeve", "seg4_sleeve_f17480.png"),
        ("seg5_closeup", "seg5_closeup_f22120.png"),
    ]
    for name, fn in keys:
        img = _read_rgb(shared / "keyframes" / fn)
        t0 = time.perf_counter()
        fused, st = comp.fuse_frame(img, closeup_rgb_u8=img, wide_rgb_u8=img, temporal_mode=False)
        dt = (time.perf_counter() - t0) * 1000.0
        _write_rgb(out_dir / f"smoke_{name}.png", fused)
        print(
            f"{name}: faces={st['num_faces']} (closeup={st['num_closeup']}, wide={st['num_wide']}), "
            f"dY_curtain={st['dy_curtain']:+.5f}, {dt:.1f}ms",
            flush=True,
        )
        for f in st["faces"]:
            print("  ", f, flush=True)

    comp.reset()
    t0 = time.perf_counter()
    for i in range(10):
        img = _read_rgb(shared / "frames" / "seg4_sleeve" / f"{i:05d}.png")
        fused, _ = comp.fuse_frame(img, closeup_rgb_u8=img, wide_rgb_u8=img, temporal_mode=True)
    dt = time.perf_counter() - t0
    print(f"10f temporal lock (CPU LUT + DIS optical flow): {dt:.2f}s ({10.0 / dt:.2f} fps)", flush=True)


if __name__ == "__main__":
    main()
