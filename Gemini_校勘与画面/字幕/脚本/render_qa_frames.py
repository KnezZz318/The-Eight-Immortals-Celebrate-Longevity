#!/usr/bin/env python3
"""Render 12 key visual verification frames for 《八仙庆寿》 ASS subtitles onto clean MKV video."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

MKV = pathlib.Path(r"E:\~Video\八仙庆寿\进场提示版\八仙庆寿 · 双字幕无损音轨.mkv")
SUB_DIR = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\字幕")
QA_OUT = SUB_DIR / "渲染抽检"
SCRATCH = pathlib.Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\70c18bc7-5747-459e-b549-5dfe571062df\scratch"
)
BRAIN_OUT = pathlib.Path(
    r"C:\Users\Lenovo\.gemini\antigravity\brain\70c18bc7-5747-459e-b549-5dfe571062df\qa_frames"
)


def esc_ff(p: pathlib.Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:")


def main() -> int:
    QA_OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    BRAIN_OUT.mkdir(parents=True, exist_ok=True)

    xk_tmp = SCRATCH / "final_xk.ass"
    hw_tmp = SCRATCH / "final_hw.ass"
    shutil.copyfile(SUB_DIR / "八仙庆寿 · 行楷.ass", xk_tmp)
    shutil.copyfile(SUB_DIR / "八仙庆寿 · 汇文明朝.ass", hw_tmp)

    shots = [
        ("01_行楷_0052_进场与岔曲头.png", 52.5, xk_tmp),
        ("02_行楷_0213_合_自种福田.png", 133.5, xk_tmp),
        ("03_行楷_0709_程学文进场与唱词.png", 429.5, xk_tmp),
        ("04_行楷_1019_真有这千年的灵芝.png", 619.0, xk_tmp),
        ("05_行楷_1026_合_万载的牡丹.png", 626.5, xk_tmp),
        ("06_汇文明朝_1026_合_万载的牡丹.png", 626.5, hw_tmp),
        ("07_行楷_1115_倒推船_不怠合慢.png", 675.0, xk_tmp),
        ("08_行楷_1230_诸事你们.png", 750.5, xk_tmp),
        ("09_汇文明朝_1230_诸事你们.png", 750.5, hw_tmp),
        ("10_行楷_1453_近景曲牌与合哎呦.png", 893.0, xk_tmp),
        ("11_行楷_1642_岔曲尾_卧牛.png", 1002.5, xk_tmp),
        ("12_汇文明朝_1654_合_斗大的福寿字儿.png", 1014.5, hw_tmp),
    ]

    for fname, sec, ass_p in shots:
        out_p = QA_OUT / fname
        vf = f"ass='{esc_ff(ass_p)}'"
        cmd = [
            "ffmpeg", "-y", "-v", "info",
            "-copyts", "-ss", f"{sec:.2f}",
            "-i", str(MKV),
            "-map", "0:v:0", "-an", "-sn",
            "-vf", vf,
            "-frames:v", "1", "-update", "1",
            str(out_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            print(f"[FAIL] {fname}: {res.stderr[-500:]}")
            return 1
        f_lines = [
            l.split("] ", 1)[-1].strip()
            for l in res.stderr.splitlines()
            if "fontselect:" in l or "Glyph" in l
        ]
        shutil.copyfile(out_p, BRAIN_OUT / fname)
        print(f"[OK] {fname} | " + (" ; ".join(f_lines) if f_lines else "no font log"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
