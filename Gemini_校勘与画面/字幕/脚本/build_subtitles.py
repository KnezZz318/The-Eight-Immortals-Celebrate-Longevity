#!/usr/bin/env python3
"""Reproducible subtitle generator for 《八仙庆寿》.

Reads `统一时间表.csv` (single editable source of truth) and compiles:
  1. 八仙庆寿 · 行楷.ass
  2. 八仙庆寿 · 汇文明朝.ass
  3. 八仙庆寿 · 唱词.srt

Guarantees:
- Preserves exact 1280x960 PlayRes, TV.709 matrix, warm-white Solo (&H00E9FAFF),
  pale-gold Reply (&H0094E2FF), top-left 曲牌 graphic sign, 12 opening credits,
  and 14 lead-entrance short tags (~2.84 s, dynamic X clearance from active 曲牌).
- 100% upright full-width parentheses （ ） in BOTH ASS files via explicit
  {\\fnHuiwen-mincho Revised\\i0} wrapping (and balanced \\fs60 in 行楷.ass).
- Book-style chorus tags: （合）唱词 for full chorus, 前文（合）末字 (Solo prefix +
  pale-gold upright （合） + pale-gold tail) when chorus joins a held solo tail.
- Rows with 烧录字幕 != 是 (e.g., 置信度 == 未决) are preserved in 统一时间表.csv
  but excluded from burned ASS/SRT outputs.
- SRT merges simultaneous entrance tags + lyrics onto the same cue with zero overlaps.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys
from dataclasses import dataclass

DEFAULT_OUT_DIR = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\字幕")

HEADER_TEMPLATE = """[Script Info]
Title: 八仙庆寿 · 单弦群曲
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 960
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Solo,{main_font},{main_fs},&H00E9FAFF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,3.5,0,1,{main_bord},1.6,5,0,0,0,1
Style: Reply,{main_font},{main_fs},&H0094E2FF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,3.5,0,1,{main_bord},1.6,5,0,0,0,1
Style: Mark,Huiwen-mincho Revised,50,&H00BCEBFF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,3,0,1,2.8,1.5,5,0,0,0,1
Style: Tune,Huiwen-mincho Revised,44,&H00BDEAFF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,2,0,1,0,0,5,0,0,0,1
Style: Title,STXingkai,110,&H00C3EFFF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,9,0,1,4,2,5,0,0,0,1
Style: Sub,Huiwen-mincho Revised,48,&H00F0FCFF,&H000000FF,&H12141110,&H83201A16,0,0,0,0,100,100,5,0,1,2.3,1,5,0,0,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""


@dataclass
class TimelineRow:
    seq: int
    start_s: float
    end_s: float
    kind: str  # title, subtitle, credit, qupai, entrance, lyric, interlude
    text: str
    role: str  # 片头, 报幕, 曲牌, 领唱进场, 独唱, 领唱, 合唱, 领接合, 过门, 过板, 卧牛
    speaker: str
    qupai: str
    tag: str
    burn: bool
    confidence: str
    note: str


def parse_time_s(val: str) -> float:
    val = val.strip()
    if ":" in val:
        h, m, s = val.replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    return float(val)


def fmt_ass_time(sec: float) -> str:
    cs = round(sec * 100)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def fmt_srt_time(sec: float) -> str:
    ms = round(sec * 1000)
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, mm = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{mm:03d}"


def load_timeline(csv_path: pathlib.Path) -> list[TimelineRow]:
    rows: list[TimelineRow] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            start_s = (
                float(r["起点秒"])
                if r.get("起点秒", "").strip()
                else parse_time_s(r["起点"])
            )
            end_s = (
                float(r["终点秒"])
                if r.get("终点秒", "").strip()
                else parse_time_s(r["终点"])
            )
            burn_str = r.get("烧录字幕", "是").strip()
            conf = r.get("置信度", "高").strip()
            # Ironclad safety: never burn 未决 items
            burn = (burn_str == "是") and (conf != "未决")
            rows.append(
                TimelineRow(
                    seq=int(r.get("序号") or i),
                    start_s=start_s,
                    end_s=end_s,
                    kind=r["层级类型"].strip(),
                    text=r["文本"].strip(),
                    role=r.get("领合", "").strip(),
                    speaker=r.get("演唱者", "").strip(),
                    qupai=r.get("曲牌", "").strip(),
                    tag=r.get("注记标签", "").strip(),
                    burn=burn,
                    confidence=conf,
                    note=r.get("备注", "").strip(),
                )
            )
    return rows


def wrap_upright_parens(
    text: str,
    body_font: str,
    body_fs: int,
    is_xingkai: bool,
    extra_after_color: str = "",
) -> str:
    """Wrap every （合） and any standalone （ or ） with explicit upright Huiwen-mincho Revised \\i0."""
    if "(" in text or ")" in text:
        raise ValueError(f"Half-width parentheses forbidden in subtitle text: {text!r}")

    hw_tag = (
        r"\fnHuiwen-mincho Revised\i0\fs60"
        if is_xingkai
        else r"\fnHuiwen-mincho Revised\i0"
    )
    restore_tag = (
        rf"\fn{body_font}\fs{body_fs}"
        if is_xingkai
        else rf"\fn{body_font}"
    )
    if extra_after_color:
        hw_tag += extra_after_color
        restore_tag += extra_after_color

    def repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        return "{" + hw_tag + "}" + tok + "{" + restore_tag + "}"

    # Match （合） as a single unit first, or any standalone （ or ）
    out = re.sub(r"（合）|[（）]", repl, text)
    # Remove redundant trailing font restore if the token was at the very end of the string
    tail = "{" + restore_tag + "}"
    if out.endswith(tail):
        out = out[: -len(tail)]
    return out


def format_lyric_ass(
    row: TimelineRow,
    body_font: str,
    body_fs: int,
    is_xingkai: bool,
    fade_in: int = 48,
    fade_out: int = 48,
) -> tuple[str, str]:
    """Return (style_name, ass_text) for a lyric row."""
    pos_fad = rf"{{\pos(640,871)\fad({fade_in},{fade_out})}}"

    if row.role == "领接合":
        # Solo prefix stays warm-white; from （合） onward switches to pale-gold (&H94E2FF&)
        # with explicit upright Huiwen-mincho Revised \i0 on （合）.
        if "（合）" in row.text:
            prefix, rest = row.text.split("（合）", 1)
            prefix_fmt = wrap_upright_parens(prefix, body_font, body_fs, is_xingkai)
            hw_tag = (
                r"\fnHuiwen-mincho Revised\i0\fs60\1c&H94E2FF&"
                if is_xingkai
                else r"\fnHuiwen-mincho Revised\i0\1c&H94E2FF&"
            )
            restore_tag = (
                rf"\fn{body_font}\fs{body_fs}\1c&H94E2FF&"
                if is_xingkai
                else rf"\fn{body_font}\1c&H94E2FF&"
            )
            rest_fmt = wrap_upright_parens(
                rest, body_font, body_fs, is_xingkai, extra_after_color=r"\1c&H94E2FF&"
            )
            return (
                "Solo",
                f"{pos_fad}{prefix_fmt}{{{hw_tag}}}（合）{{{restore_tag}}}{rest_fmt}",
            )
        # Fallback if a 领接合 row doesn't contain （合） (should not happen)
        return "Reply", f"{pos_fad}{wrap_upright_parens(row.text, body_font, body_fs, is_xingkai)}"

    if row.role == "合唱":
        return "Reply", f"{pos_fad}{wrap_upright_parens(row.text, body_font, body_fs, is_xingkai)}"

    return "Solo", f"{pos_fad}{wrap_upright_parens(row.text, body_font, body_fs, is_xingkai)}"


def build_ass(rows: list[TimelineRow], is_xingkai: bool) -> str:
    main_font = "STXingkai" if is_xingkai else "Huiwen-mincho Revised"
    main_fs = 69 if is_xingkai else 71
    main_bord = "3.1" if is_xingkai else "3.2"

    header = HEADER_TEMPLATE.format(
        main_font=main_font, main_fs=main_fs, main_bord=main_bord
    )

    burned = [r for r in rows if r.burn]
    qupai_rows = sorted(
        [r for r in burned if r.kind == "qupai"], key=lambda r: (r.start_s, r.end_s)
    )
    entrance_rows = sorted(
        [r for r in burned if r.kind == "entrance"], key=lambda r: (r.start_s, r.end_s)
    )
    layer2_rows = sorted(
        [r for r in burned if r.kind in ("title", "subtitle", "credit", "lyric", "interlude")],
        key=lambda r: (r.start_s, 0 if r.kind == "title" else 1, r.end_s),
    )

    events: list[str] = []

    # 1. Layer 2: Opening title/subtitle, 12 credits, lyrics, burned marks
    for idx, r in enumerate(layer2_rows):
        st, et = fmt_ass_time(r.start_s), fmt_ass_time(r.end_s)
        if r.kind == "title":
            txt = wrap_upright_parens(r.text, "STXingkai", 110, True)
            events.append(f"Dialogue: 2,{st},{et},Title,,0,0,0,,{{\\pos(640,748)\\fad(550,370)}}{txt}")
        elif r.kind == "subtitle":
            txt = wrap_upright_parens(r.text, "Huiwen-mincho Revised", 48, False)
            events.append(f"Dialogue: 2,{st},{et},Sub,,0,0,0,,{{\\pos(640,845)\\fad(550,370)}}{txt}")
        elif r.kind == "credit":
            # Format: "演唱　王辅仁" or role in r.tag/r.text
            if "\u3000" in r.text:
                role_lbl, person = r.text.split("\u3000", 1)
            else:
                role_lbl, person = r.tag or "演唱", r.speaker or r.text
            events.append(
                f"Dialogue: 2,{st},{et},Solo,,0,0,0,,"
                f"{{\\an4\\pos(68,842)\\fad(140,170)\\fnHuiwen-mincho Revised\\fs40\\1c&H9DE7FF&\\bord2.6\\shad1}}"
                f"{role_lbl}{{\\rSolo\\fs61\\bord3.1\\1c&HE9FAFF&}}\u3000{person}"
            )
        elif r.kind == "interlude":
            txt = wrap_upright_parens(r.text, "Huiwen-mincho Revised", 50, False)
            events.append(f"Dialogue: 2,{st},{et},Mark,,0,0,0,,{{\\pos(640,877)\\fad(150,180)}}{txt}")
        elif r.kind == "lyric":
            # Smooth zero-blink transition when a solo cue hands off directly into a 领接合 cue
            fade_in, fade_out = 48, 48
            if r.role == "领接合" and idx > 0:
                prev = layer2_rows[idx - 1]
                if prev.kind == "lyric" and abs(r.start_s - prev.end_s) <= 0.12:
                    fade_in = 0
            if idx + 1 < len(layer2_rows):
                nxt = layer2_rows[idx + 1]
                if nxt.kind == "lyric" and nxt.role == "领接合" and abs(nxt.start_s - r.end_s) <= 0.12:
                    fade_out = 0
            style_name, formatted = format_lyric_ass(
                r, main_font, main_fs, is_xingkai, fade_in=fade_in, fade_out=fade_out
            )
            events.append(f"Dialogue: 2,{st},{et},{style_name},,0,0,0,,{formatted}")

    # 2. Layer 0 & Layer 1: Top-left 曲牌 graphic sign
    for q in qupai_rows:
        st, et = fmt_ass_time(q.start_s), fmt_ass_time(q.end_s)
        w = 42 * len(q.text) + 42
        xc = 40 + w // 2 + 1
        events.append(
            f"Dialogue: 0,{st},{et},Tune,,0,0,0,,"
            f"{{\\pos(40,36)\\fad(170,140)\\an7\\p1\\1c&H1D174C&\\1a&H24&}}m 0 0 l {w} 0 {w} 60 0 60"
        )
        events.append(
            f"Dialogue: 0,{st},{et},Tune,,0,0,0,,"
            f"{{\\pos(40,36)\\fad(170,140)\\an7\\p1\\1c&H88CBEF&}}m 0 0 l 4 0 4 60 0 60"
        )
        q_txt = wrap_upright_parens(q.text, "Huiwen-mincho Revised", 44, False)
        events.append(f"Dialogue: 1,{st},{et},Tune,,0,0,0,,{{\\pos({xc},66)\\fad(170,140)}}{q_txt}")

    # 3. Layer 3: Lead entrance short tags (~2.84 s)
    for e in entrance_rows:
        st, et = fmt_ass_time(e.start_s), fmt_ass_time(e.end_s)
        mid = (e.start_s + e.end_s) / 2.0
        active_q = next((q.text for q in qupai_rows if q.start_s <= mid <= q.end_s), e.qupai)
        w = 42 * len(active_q) + 42 if active_q else 168
        x = 40 + w + 16
        singer = e.speaker or e.text.replace("领唱", "").strip()
        events.append(
            f"Dialogue: 3,{st},{et},Solo,{singer},0,0,0,,"
            f"{{\\an4\\pos({x},66)\\fad(170,190)\\fnHuiwen-mincho Revised\\fs35\\1c&HB9E5FF&\\bord2.4\\shad1}}"
            f"领唱{{\\fn{main_font}\\fs50\\1c&HEAFAFF&\\bord2.6}} {singer}"
        )

    return header + "\n".join(events) + "\n"


def build_srt(rows: list[TimelineRow]) -> str:
    burned = [r for r in rows if r.burn]
    qupai_rows = sorted(
        [r for r in burned if r.kind == "qupai"], key=lambda r: (r.start_s, r.end_s)
    )
    entrance_rows = sorted(
        [r for r in burned if r.kind == "entrance"], key=lambda r: (r.start_s, r.end_s)
    )

    # Base Layer 2 cues (merge title+subtitle into single SRT opening cue)
    base_cues: list[list] = []
    title_row = next((r for r in burned if r.kind == "title"), None)
    if title_row:
        base_cues.append([title_row.start_s, title_row.end_s, "单弦八角鼓群曲《八仙庆寿》"])

    # Track first burned cue inside each 曲牌 window to prefix 【曲牌】
    marked_qupai_idx: set[int] = set()
    content_rows = sorted(
        [r for r in burned if r.kind in ("credit", "lyric", "interlude")],
        key=lambda r: (r.start_s, r.end_s),
    )
    for r in content_rows:
        txt = r.text
        if r.kind in ("lyric", "interlude"):
            mid = (r.start_s + r.end_s) / 2.0
            for qi, q in enumerate(qupai_rows):
                if q.start_s - 0.15 <= mid <= q.end_s + 0.15:
                    if qi not in marked_qupai_idx:
                        marked_qupai_idx.add(qi)
                        txt = f"【{q.text}】{txt}"
                    break
        base_cues.append([r.start_s, r.end_s, txt])

    # Cleanly merge simultaneous entrance tags onto cues without overlaps or tiny flickers
    cues = base_cues
    for e in entrance_rows:
        t, u = e.start_s, e.end_s
        singer = e.speaker or e.text.replace("领唱", "").strip()
        name_line = f"领唱\u3000{singer}"
        # Snap entrance edges within 0.35s to adjacent cue edges to prevent tiny dangling fragments
        for a, b, _ in cues:
            if abs(t - a) < 0.35:
                t = a
            if abs(t - b) < 0.35:
                t = b
            if abs(u - a) < 0.35:
                u = a
            if abs(u - b) < 0.35:
                u = b
        if u <= t:
            u = e.end_s

        marks = sorted(set([t, u] + [pt for a, b, _ in cues for pt in (a, b)]))
        merged: list[list] = []
        for a, b in zip(marks, marks[1:]):
            if b - a < 1e-4:
                continue
            mid = (a + b) / 2.0
            base_txt = next((w for l, h, w in cues if l <= mid < h), "")
            if t <= mid < u:
                combined = f"{name_line}\n{base_txt}".strip() if base_txt else name_line
            else:
                combined = base_txt
            if combined:
                # Merge contiguous identical text segments
                if merged and merged[-1][2] == combined and abs(merged[-1][1] - a) < 1e-4:
                    merged[-1][1] = b
                else:
                    merged.append([a, b, combined])
        cues = merged

    # Eliminate tiny (<0.20 s) name-only gap flickers between two lyrics inside an entrance window
    cleaned: list[list] = []
    for a, b, w in cues:
        if (b - a) < 0.20 and w.startswith("领唱\u3000") and "\n" not in w:
            if cleaned and cleaned[-1][2].startswith(w):
                cleaned[-1][1] = b
                continue
        cleaned.append([a, b, w])

    blocks = []
    for idx, (a, b, w) in enumerate(cleaned, 1):
        blocks.append(f"{idx}\n{fmt_srt_time(a)} --> {fmt_srt_time(b)}\n{w}")
    return "\n\n".join(blocks) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 《八仙庆寿》 ASS/SRT from 统一时间表.csv")
    parser.add_argument(
        "--timeline",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR / "统一时间表.csv",
        help="Input 统一时间表.csv path",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for ASS and SRT files",
    )
    args = parser.parse_args()

    if not args.timeline.exists():
        print(f"[ERROR] Timeline CSV not found: {args.timeline}", file=sys.stderr)
        return 1

    rows = load_timeline(args.timeline)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    xk_ass = build_ass(rows, is_xingkai=True)
    hw_ass = build_ass(rows, is_xingkai=False)
    srt_txt = build_srt(rows)

    p_xk = args.out_dir / "八仙庆寿 · 行楷.ass"
    p_hw = args.out_dir / "八仙庆寿 · 汇文明朝.ass"
    p_srt = args.out_dir / "八仙庆寿 · 唱词.srt"

    p_xk.write_text(xk_ass, encoding="utf-8-sig")
    p_hw.write_text(hw_ass, encoding="utf-8-sig")
    p_srt.write_text(srt_txt, encoding="utf-8-sig")

    print(f"[OK] Built from {args.timeline} ({len(rows)} rows, {sum(r.burn for r in rows)} burned):")
    print(f"  - {p_xk}")
    print(f"  - {p_hw}")
    print(f"  - {p_srt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
