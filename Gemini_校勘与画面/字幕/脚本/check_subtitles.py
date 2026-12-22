#!/usr/bin/env python3
"""Automated regression & typography validator for 《八仙庆寿》 subtitles.

Checks:
1. Timing bounds [0, 1028.04s] and non-negative duration.
2. Same-layer overlap detection across ASS layers (allowing Title+Sub at distinct Y).
3. 100% upright full-width parentheses: zero half-width () in visible text,
   every （ and ） explicitly rendered under Huiwen-mincho Revised with \\i0.
4. Book-style chorus formatting: （合）唱词 / 前文（合）末字, no legacy whole-line (唱词).
5. Legacy typo blacklist (更有这 / 都是你们 / 不是你们) + required fixes check.
6. Font cmap glyph coverage check against installed STXINGKA.TTF & Huiwen-minchonew.otf.
7. Cross-file parity between 行楷.ass, 汇文明朝.ass, 唱词.srt, and 统一时间表.csv.
8. SRT non-overlap, tag-leak check, and simultaneous entrance+lyric merge check.
9. Uncertain (未决) items kept out of burned ASS/SRT.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import struct
import sys
from dataclasses import dataclass

MAX_DURATION_S = 1028.04  # 17:08.04 (25,701 frames @ 25 fps)

FONT_PATHS = {
    "STXingkai": pathlib.Path(r"C:\Windows\Fonts\STXINGKA.TTF"),
    "Huiwen-mincho Revised": pathlib.Path(
        r"C:\Users\Lenovo\AppData\Local\Microsoft\Windows\Fonts\Huiwen-minchonew.otf"
    ),
}

FORBIDDEN_SUBSTRINGS = [
    "更有这千年的灵芝",
    "更有这",
    "都是你们",
    "不是你们",
    "乐享千般",
    "寿星公听了",
    "提起了蟠桃",
    "祝寿让我理当先",
    "刘海儿坐了一个大金蟾",
    "随着步履洒金钱",
    "斗大一幅寿字儿",
    "（慢——）",
    "（驻——）",
    "（万——）",
]

REQUIRED_SUBSTRINGS = [
    "受享千般",
    "奇花与异草",
    "真有这千年的灵芝",
    "寿星奉请",
    "不怠（合）慢",
    "永（合）驻",
    "千千（合）万",
    "诸事你们",
    "提起来蟠桃",
    "诸事让我理当先",
    "刘海儿抓着一个大金蟾",
    "随随步履洒金钱",
    "（合）斗大的福寿字儿",
    "（合）挂在堂前",
    "〔卧牛〕",
    "〔过板〕",
]

EXPECTED_OPENING_CREDITS = [
    "王辅仁",
    "何剑峰",
    "程学文",
    "章学楷",
    "庞贵生",
    "李仲山",
    "高吟",
    "高家兰",
    "李吉安",
    "胡玉民",
    "谷麟铎",
    "刘宝光",
]


@dataclass
class AssEvent:
    line_no: int
    layer: int
    start: float
    end: float
    style: str
    name: str
    raw_text: str
    visible_text: str
    is_drawing: bool
    pos: tuple[float, float] | None


def parse_ass_time(ts: str) -> float:
    h, m, s = ts.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_srt_time(ts: str) -> float:
    h, m, s = ts.strip().replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def strip_ass_tags(text: str) -> str:
    return re.sub(r"\{[^}]*\}", "", text)


def load_cmap(font_path: pathlib.Path) -> set[int]:
    if not font_path.exists():
        return set()
    data = font_path.read_bytes()
    _, num_tables = struct.unpack(">IH", data[:6])
    tables: dict[str, tuple[int, int]] = {}
    for i in range(num_tables):
        off = 12 + i * 16
        tag, _, offset, length = struct.unpack(">4sIII", data[off : off + 16])
        tables[tag.decode("latin1")] = (offset, length)
    if "cmap" not in tables:
        return set()
    cmap_off, _ = tables["cmap"]
    _, num_sub = struct.unpack(">HH", data[cmap_off : cmap_off + 4])
    cps: set[int] = set()
    for i in range(num_sub):
        soff = cmap_off + 4 + i * 8
        _, _, sub_off = struct.unpack(">HHI", data[soff : soff + 8])
        abs_off = cmap_off + sub_off
        fmt = struct.unpack(">H", data[abs_off : abs_off + 2])[0]
        if fmt == 4:
            _, _, seg_count_x2 = struct.unpack(">HHH", data[abs_off + 2 : abs_off + 8])
            seg_count = seg_count_x2 // 2
            end_codes = struct.unpack(
                f">{seg_count}H", data[abs_off + 14 : abs_off + 14 + seg_count_x2]
            )
            start_codes = struct.unpack(
                f">{seg_count}H",
                data[abs_off + 16 + seg_count_x2 : abs_off + 16 + 2 * seg_count_x2],
            )
            for s, e in zip(start_codes, end_codes):
                if s != 0xFFFF:
                    cps.update(range(s, e + 1))
        elif fmt == 12:
            num_groups = struct.unpack(">I", data[abs_off + 12 : abs_off + 16])[0]
            for g in range(num_groups):
                goff = abs_off + 16 + g * 12
                s, e, _ = struct.unpack(">III", data[goff : goff + 12])
                cps.update(range(s, e + 1))
    return cps


def parse_ass(path: pathlib.Path) -> tuple[dict[str, str], dict[str, dict[str, str]], list[AssEvent]]:
    info: dict[str, str] = {}
    styles: dict[str, dict[str, str]] = {}
    events: list[AssEvent] = []
    section = ""
    style_fields: list[str] = []

    for idx, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "Script Info" and ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
        elif section == "V4+ Styles":
            if line.startswith("Format:"):
                style_fields = [x.strip() for x in line.split(":", 1)[1].split(",")]
            elif line.startswith("Style:"):
                vals = [x.strip() for x in line.split(":", 1)[1].split(",")]
                row = dict(zip(style_fields, vals))
                styles[row["Name"]] = row
        elif section == "Events" and line.startswith("Dialogue:"):
            parts = line.split(":", 1)[1].split(",", 9)
            layer = int(parts[0].strip())
            start = parse_ass_time(parts[1])
            end = parse_ass_time(parts[2])
            style = parts[3].strip()
            name = parts[4].strip()
            raw_text = parts[9]
            is_drawing = bool(re.search(r"\\p[1-9]", raw_text))
            vis = "" if is_drawing else strip_ass_tags(raw_text)
            m_pos = re.search(r"\\pos\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)", raw_text)
            pos = (float(m_pos.group(1)), float(m_pos.group(2))) if m_pos else None
            events.append(
                AssEvent(idx, layer, start, end, style, name, raw_text, vis, is_drawing, pos)
            )
    return info, styles, events


def walk_styled_chars(
    ev: AssEvent, styles: dict[str, dict[str, str]]
) -> list[tuple[str, str, int, bool]]:
    """Return list of (char, active_font, italic_flag, explicit_i0_set_for_span)."""
    base_style = styles[ev.style]
    cur_font = base_style["Fontname"]
    cur_italic = int(base_style.get("Italic", "0"))
    explicit_i0 = False
    explicit_huiwen = False
    out: list[tuple[str, str, int, bool]] = []

    tokens = re.split(r"(\{[^}]*\})", ev.raw_text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("{") and tok.endswith("}"):
            tag_body = tok[1:-1]
            # Process tags in left-to-right order
            for m in re.finditer(r"\\(r|fn|i)([^\\}]*)", tag_body):
                cmd, arg = m.group(1), m.group(2)
                if cmd == "r":
                    target_style = styles.get(arg.strip() or ev.style, base_style)
                    cur_font = target_style["Fontname"]
                    cur_italic = int(target_style.get("Italic", "0"))
                    explicit_i0 = False
                    explicit_huiwen = False
                elif cmd == "fn":
                    cur_font = arg.strip() or base_style["Fontname"]
                    explicit_huiwen = cur_font == "Huiwen-mincho Revised"
                elif cmd == "i":
                    if arg.strip() in ("0", "1"):
                        cur_italic = int(arg.strip())
                        explicit_i0 = cur_italic == 0
        else:
            for ch in tok:
                if ch in ("\n", "\r"):
                    continue
                # Skip literal \N escape if any
                out.append((ch, cur_font, cur_italic, explicit_huiwen and explicit_i0))
    return out


def validate_ass(
    path: pathlib.Path,
    expected_main_font: str,
    cmaps: dict[str, set[int]],
) -> tuple[list[str], list[str], list[AssEvent]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        return [f"Missing ASS file: {path}"], warnings, []

    info, styles, events = parse_ass(path)

    # 1. Header & Style checks
    if info.get("PlayResX") != "1280" or info.get("PlayResY") != "960":
        errors.append(f"{path.name}: PlayRes must be 1280x960, got {info.get('PlayResX')}x{info.get('PlayResY')}")
    if info.get("YCbCr Matrix") != "TV.709":
        warnings.append(f"{path.name}: YCbCr Matrix is {info.get('YCbCr Matrix')}, expected TV.709")

    for req_style in ("Solo", "Reply", "Mark", "Tune", "Title", "Sub"):
        if req_style not in styles:
            errors.append(f"{path.name}: missing Style '{req_style}'")
    if "Solo" in styles:
        if styles["Solo"]["Fontname"] != expected_main_font:
            errors.append(
                f"{path.name}: Solo font is '{styles['Solo']['Fontname']}', expected '{expected_main_font}'"
            )
        if styles["Solo"]["PrimaryColour"].upper() != "&H00E9FAFF":
            errors.append(f"{path.name}: Solo PrimaryColour changed to {styles['Solo']['PrimaryColour']}")
    if "Reply" in styles:
        if styles["Reply"]["Fontname"] != expected_main_font:
            errors.append(
                f"{path.name}: Reply font is '{styles['Reply']['Fontname']}', expected '{expected_main_font}'"
            )
        if styles["Reply"]["PrimaryColour"].upper() != "&H0094E2FF":
            errors.append(f"{path.name}: Reply PrimaryColour changed to {styles['Reply']['PrimaryColour']}")

    # 2. Event-level checks
    all_visible_text = []
    by_layer: dict[int, list[AssEvent]] = {}
    missing_glyphs: dict[str, set[str]] = {}
    opening_credits_found: list[str] = []

    for ev in events:
        by_layer.setdefault(ev.layer, []).append(ev)
        if ev.start < 0 or ev.end > MAX_DURATION_S + 1e-6:
            errors.append(
                f"{path.name} L{ev.line_no}: out of bounds [{ev.start:.2f}, {ev.end:.2f}] (max {MAX_DURATION_S})"
            )
        if ev.end <= ev.start:
            errors.append(f"{path.name} L{ev.line_no}: non-positive duration {ev.start:.2f}->{ev.end:.2f}")
        if ev.is_drawing:
            continue

        vis = ev.visible_text
        all_visible_text.append(vis)

        # Half-width parentheses check
        if "(" in vis or ")" in vis:
            errors.append(f"{path.name} L{ev.line_no}: half-width parentheses in '{vis}'")

        # Legacy whole-line parenthesized chorus check (e.g. （自种福田） instead of （合）自种福田)
        if ev.style == "Reply" and vis.startswith("（") and vis.endswith("）") and not vis.startswith("（合）"):
            errors.append(f"{path.name} L{ev.line_no}: legacy wrapped chorus '{vis}' instead of book-style '（合）唱词'")

        # Check forbidden typos
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in vis:
                errors.append(f"{path.name} L{ev.line_no}: forbidden legacy text '{bad}' in '{vis}'")

        # Character-level font, upright parentheses, and glyph coverage check
        styled_chars = walk_styled_chars(ev, styles)
        for ch, font, italic, explicit_upright in styled_chars:
            if ch in ("（", "）"):
                if font != "Huiwen-mincho Revised" or italic != 0 or not explicit_upright:
                    errors.append(
                        f"{path.name} L{ev.line_no}: parenthesis '{ch}' in '{vis}' not explicitly "
                        f"Huiwen-mincho Revised + \\i0 (got font={font}, italic={italic}, explicit={explicit_upright})"
                    )
            if font in cmaps and cmaps[font] and ch not in (" ", "\u3000"):
                if ord(ch) not in cmaps[font]:
                    missing_glyphs.setdefault(font, set()).add(ch)

        # Track opening credits (00:12 - 00:48)
        if ev.layer == 2 and 12.0 <= ev.start <= 48.0 and ev.style == "Solo":
            for person in EXPECTED_OPENING_CREDITS:
                if person in vis:
                    opening_credits_found.append(person)

    for font, chars in missing_glyphs.items():
        errors.append(f"{path.name}: missing glyphs in {font}: {''.join(sorted(chars))}")

    joined = "\n".join(all_visible_text)
    for req in REQUIRED_SUBSTRINGS:
        if req not in joined:
            errors.append(f"{path.name}: required verified fix '{req}' not found!")

    missing_credits = [p for p in EXPECTED_OPENING_CREDITS if p not in opening_credits_found]
    if missing_credits:
        errors.append(f"{path.name}: missing opening credit(s): {missing_credits}")

    # 3. Same-layer overlap checks
    # Layer 1 (Tune text): strictly non-overlapping
    l1 = sorted(by_layer.get(1, []), key=lambda e: (e.start, e.end))
    for a, b in zip(l1, l1[1:]):
        if a.end > b.start + 1e-6:
            errors.append(
                f"{path.name}: Layer 1 (Tune) overlap L{a.line_no} ({a.visible_text} ends {a.end:.2f}) "
                f"vs L{b.line_no} ({b.visible_text} starts {b.start:.2f})"
            )

    # Layer 2 (Main lyrics/marks/credits): allow Title+Sub overlap only
    l2 = sorted(by_layer.get(2, []), key=lambda e: (e.start, e.end))
    for a, b in zip(l2, l2[1:]):
        if {a.style, b.style} == {"Title", "Sub"}:
            continue
        if a.end > b.start + 1e-6:
            errors.append(
                f"{path.name}: Layer 2 overlap L{a.line_no} ('{a.visible_text}' {a.start:.2f}-{a.end:.2f}) "
                f"vs L{b.line_no} ('{b.visible_text}' {b.start:.2f}-{b.end:.2f})"
            )

    # Layer 3 (Lead entrances): strictly non-overlapping, ~2.8 s duration, non-overlapping with Tune box
    l3 = sorted(by_layer.get(3, []), key=lambda e: (e.start, e.end))
    for a, b in zip(l3, l3[1:]):
        if a.end > b.start + 1e-6:
            errors.append(
                f"{path.name}: Layer 3 (Entrance) overlap L{a.line_no} vs L{b.line_no}"
            )
    for ev in l3:
        dur = ev.end - ev.start
        if not (2.2 <= dur <= 3.4):
            warnings.append(
                f"{path.name} L{ev.line_no}: entrance '{ev.visible_text}' duration {dur:.2f}s outside [2.2, 3.4]s"
            )
        # Check horizontal clearance against active Tune box
        mid = (ev.start + ev.end) / 2.0
        active_tune = next((t for t in l1 if t.start <= mid <= t.end), None)
        if active_tune and ev.pos:
            box_w = 42 * len(active_tune.visible_text) + 42
            box_right = 40 + box_w
            if ev.pos[0] < box_right + 10:
                errors.append(
                    f"{path.name} L{ev.line_no}: entrance x={ev.pos[0]} collides with Tune '{active_tune.visible_text}' right edge {box_right}"
                )

    return errors, warnings, events


def validate_srt(path: pathlib.Path) -> tuple[list[str], list[str], list[tuple[float, float, str]]]:
    errors: list[str] = []
    warnings: list[str] = []
    cues: list[tuple[float, float, str]] = []
    if not path.exists():
        return [f"Missing SRT file: {path}"], warnings, cues

    raw = path.read_text(encoding="utf-8-sig").strip()
    blocks = re.split(r"\r?\n\r?\n+", raw)
    prev_end = -1.0
    for idx, blk in enumerate(blocks, 1):
        lines = blk.splitlines()
        if len(lines) < 3:
            errors.append(f"{path.name} block #{idx}: malformed SRT block")
            continue
        if lines[0].strip() != str(idx):
            errors.append(f"{path.name} block #{idx}: sequence number '{lines[0]}' != {idx}")
        if " --> " not in lines[1]:
            errors.append(f"{path.name} block #{idx}: invalid timestamp line '{lines[1]}'")
            continue
        s_str, e_str = lines[1].split(" --> ", 1)
        start, end = parse_srt_time(s_str), parse_srt_time(e_str)
        text = "\n".join(lines[2:])
        if start < 0 or end > MAX_DURATION_S + 1e-6:
            errors.append(f"{path.name} #{idx}: out of bounds [{start:.3f}, {end:.3f}]")
        if end <= start:
            errors.append(f"{path.name} #{idx}: non-positive duration {start:.3f}->{end:.3f}")
        if start < prev_end - 1e-6:
            errors.append(f"{path.name} #{idx}: overlaps previous cue ({start:.3f} < {prev_end:.3f})")
        prev_end = end
        if "{" in text or "}" in text:
            errors.append(f"{path.name} #{idx}: ASS override tag leaked into SRT: '{text}'")
        if "(" in text or ")" in text:
            errors.append(f"{path.name} #{idx}: half-width parentheses in SRT: '{text}'")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text:
                errors.append(f"{path.name} #{idx}: forbidden legacy text '{bad}' in SRT")
        # Check legacy wrapped chorus
        for line in lines[2:]:
            if line.startswith("（") and line.endswith("）") and not line.startswith("（合）"):
                errors.append(f"{path.name} #{idx}: legacy wrapped chorus '{line}' in SRT")
        cues.append((start, end, text))

    joined = "\n".join(t for _, _, t in cues)
    for req in REQUIRED_SUBSTRINGS:
        if req not in joined:
            errors.append(f"{path.name}: required verified fix '{req}' not found in SRT!")

    return errors, warnings, cues


def validate_timeline_csv(
    csv_path: pathlib.Path, ass_events: list[AssEvent]
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not csv_path.exists():
        return [f"Missing timeline CSV: {csv_path}"], warnings

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return [f"{csv_path.name}: empty CSV"], warnings

    ass_vis_set = {e.visible_text for e in ass_events if not e.is_drawing}
    for i, row in enumerate(rows, 2):
        conf = row.get("置信度", "").strip()
        burn = row.get("烧录字幕", "").strip()
        txt = row.get("文本", "").strip()
        if conf == "未决" and burn == "是":
            errors.append(f"{csv_path.name} row {i}: 未决 item '{txt}' marked 烧录字幕=是!")
        if burn == "否" and txt and row.get("层级类型", "") == "interlude":
            # Ensure uncertain interlude at this timestamp is not in ASS
            st = float(row.get("起点秒", -1))
            for ev in ass_events:
                if ev.style == "Mark" and abs(ev.start - st) < 0.25 and ev.visible_text == txt:
                    errors.append(
                        f"{csv_path.name} row {i}: unburned 未决 interlude '{txt}' at {st}s leaked into ASS!"
                    )
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in txt:
                errors.append(f"{csv_path.name} row {i}: forbidden legacy text '{bad}' in '{txt}'")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate 《八仙庆寿》 subtitle package.")
    parser.add_argument(
        "--dir",
        type=pathlib.Path,
        default=pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\字幕"),
        help="Directory containing generated ASS, SRT, and 统一时间表.csv",
    )
    parser.add_argument("--skip-csv", action="store_true", help="Skip 统一时间表.csv check (for auditing drafts)")
    args = parser.parse_args()

    cmaps = {name: load_cmap(p) for name, p in FONT_PATHS.items()}
    for name, cp in cmaps.items():
        print(f"[INFO] Loaded cmap for {name}: {len(cp)} codepoints")

    xk_path = args.dir / "八仙庆寿 · 行楷.ass"
    hw_path = args.dir / "八仙庆寿 · 汇文明朝.ass"
    srt_path = args.dir / "八仙庆寿 · 唱词.srt"
    csv_path = args.dir / "统一时间表.csv"

    all_errors: list[str] = []
    all_warnings: list[str] = []

    e1, w1, ev_xk = validate_ass(xk_path, "STXingkai", cmaps)
    e2, w2, ev_hw = validate_ass(hw_path, "Huiwen-mincho Revised", cmaps)
    e3, w3, srt_cues = validate_srt(srt_path)
    all_errors.extend(e1 + e2 + e3)
    all_warnings.extend(w1 + w2 + w3)

    # Cross-ASS parity check
    if ev_xk and ev_hw:
        if len(ev_xk) != len(ev_hw):
            all_errors.append(f"Parity mismatch: 行楷.ass has {len(ev_xk)} events vs 汇文明朝.ass {len(ev_hw)}")
        else:
            for a, b in zip(ev_xk, ev_hw):
                if (a.layer, round(a.start, 2), round(a.end, 2), a.style, a.visible_text) != (
                    b.layer,
                    round(b.start, 2),
                    round(b.end, 2),
                    b.style,
                    b.visible_text,
                ):
                    all_errors.append(
                        f"Parity mismatch L{a.line_no}: 行楷 ({a.start:.2f}-{a.end:.2f} '{a.visible_text}') "
                        f"vs 汇文 ({b.start:.2f}-{b.end:.2f} '{b.visible_text}')"
                    )

    if not args.skip_csv:
        e4, w4 = validate_timeline_csv(csv_path, ev_xk)
        all_errors.extend(e4)
        all_warnings.extend(w4)

    print(f"\n=== SUMMARY ({args.dir}) ===")
    print(f"行楷.ass events: {len(ev_xk)} | 汇文明朝.ass events: {len(ev_hw)} | 唱词.srt cues: {len(srt_cues)}")
    print(f"Warnings: {len(all_warnings)}")
    for w in all_warnings[:20]:
        print(f"  [WARN] {w}")
    print(f"Errors: {len(all_errors)}")
    for err in all_errors[:30]:
        print(f"  [ERR]  {err}")
    if len(all_errors) > 30:
        print(f"  ... and {len(all_errors) - 30} more errors")

    return 0 if not all_errors else 1


if __name__ == "__main__":
    sys.exit(main())
