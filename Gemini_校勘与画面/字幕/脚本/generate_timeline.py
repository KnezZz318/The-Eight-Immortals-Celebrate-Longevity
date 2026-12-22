#!/usr/bin/env python3
"""Generate `统一时间表.csv` cleanly from `校勘表.csv` + verified structural anchors.

Sources (read-only):
  - E:/~Video/八仙庆寿/Gemini_交接/底稿/八仙庆寿 · 行楷.ass (opening title/sub, 12 credits, 12 曲牌 spans)
  - E:/~Video/八仙庆寿/Gemini_交接/底稿/进场时刻.csv (14 verified lead entrances)
  - E:/~Video/八仙庆寿/Gemini_校勘与画面/字幕/校勘表.csv (all 230 collated lyrics, marks, and non-burned annotations)

Output:
  - E:/~Video/八仙庆寿/Gemini_校勘与画面/字幕/统一时间表.csv
"""

from __future__ import annotations

import csv
import pathlib
import re
import sys

DRAFT_ASS = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_交接\底稿\八仙庆寿 · 行楷.ass")
ENTRANCES_CSV = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_交接\底稿\进场时刻.csv")
COLLATION_CSV = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\字幕\校勘表.csv")
OUT_TIMELINE = pathlib.Path(r"E:\~Video\八仙庆寿\Gemini_校勘与画面\字幕\统一时间表.csv")


def parse_t(ts: str) -> float:
    ts = ts.strip()
    parts = ts.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def fmt_ass_time(sec: float) -> str:
    cs = round(sec * 100)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def main() -> int:
    # 1. Extract opening title, subtitle, 12 credits, and 12 曲牌 spans from draft ASS
    qupai_spans: list[tuple[float, float, str]] = []
    structural_rows: list[dict] = []

    for line in DRAFT_ASS.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(":", 1)[1].split(",", 9)
        layer = int(parts[0].strip())
        st = parse_t(parts[1])
        et = parse_t(parts[2])
        style = parts[3].strip()
        raw = parts[9]
        if re.search(r"\\p[1-9]", raw):
            continue
        vis = re.sub(r"\{[^}]*\}", "", raw)

        if style == "Title":
            structural_rows.append(
                dict(
                    start_s=st, end_s=et, kind="title", text=vis, role="片头",
                    speaker="", qupai="", tag="片头主标", burn="是", confidence="高",
                    note="保留原片头主标题位置与样式"
                )
            )
        elif style == "Sub":
            structural_rows.append(
                dict(
                    start_s=st, end_s=et, kind="subtitle", text=vis, role="片头",
                    speaker="", qupai="", tag="片头副标", burn="是", confidence="高",
                    note="保留原片头副标题位置与样式"
                )
            )
        elif layer == 2 and 12.0 <= st <= 48.0 and style == "Solo":
            role_lbl, person = vis.split("\u3000", 1)
            structural_rows.append(
                dict(
                    start_s=st, end_s=et, kind="credit", text=vis, role="报幕",
                    speaker=person, qupai="", tag=role_lbl, burn="是", confidence="高",
                    note="保留原12人开场报幕"
                )
            )
        elif layer == 1 and style == "Tune":
            qupai_spans.append((st, et, vis))
            structural_rows.append(
                dict(
                    start_s=st, end_s=et, kind="qupai", text=vis, role="曲牌",
                    speaker="", qupai=vis, tag="曲牌签", burn="是", confidence="高",
                    note="左上曲牌签（核对14页书谱无误）"
                )
            )

    def active_qupai(st: float, et: float, fallback: str) -> str:
        mid = (st + et) / 2.0
        for qs, qe, qn in qupai_spans:
            if qs - 0.15 <= mid <= qe + 0.15:
                return qn
        return fallback

    # 2. Load 14 verified lead entrances
    entrances: list[tuple[float, float, str, str]] = []
    with ENTRANCES_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            st = parse_t(r["提示起点"])
            et = parse_t(r["提示终点"])
            sp = r["领唱"].strip()
            qp = r["曲牌"].strip()
            entrances.append((st, et, sp, qp))
            structural_rows.append(
                dict(
                    start_s=st, end_s=et, kind="entrance", text=f"领唱\u3000{sp}",
                    role="领唱进场", speaker=sp, qupai=qp, tag="领唱进场", burn="是",
                    confidence="高", note="核对进场时刻.csv无误，约2.84秒短提示"
                )
            )

    def active_speaker(st: float, et: float, lh: str) -> str:
        if lh == "合":
            return "众人"
        if lh == "器乐/曲式":
            return ""
        mid = (st + et) / 2.0
        cur = ""
        for es, _, sp, _ in entrances:
            if es <= mid + 3.0:
                cur = sp
        if lh == "领接合":
            return f"{cur}/众人" if cur else "众人"
        return cur

    # 3. Integrate all 230 rows from 校勘表.csv
    collation_rows: list[dict] = []
    with COLLATION_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            span = r["起止时间"].strip()
            s_part, e_part = re.split(r"[–—-]", span, maxsplit=1)
            st, et = parse_t(s_part), parse_t(e_part)
            orig = r["原字"].strip()
            final = r["定稿"].strip()
            lh = r["领合"].strip()
            qp_csv = r["曲牌"].strip()
            qp = active_qupai(st, et, qp_csv)
            note_raw = r["注记"].strip()
            book_p = r["书页"].strip()
            pdf_p = r["PDF页"].strip()
            evid = r["证据"].strip()
            conf = r["置信度"].strip()

            full_note = f"{note_raw}（书{book_p}/PDF{pdf_p}；{evid}）"

            if lh == "器乐/曲式":
                if final in ("〔过门〕", "〔过板〕", "〔卧牛〕"):
                    mk = final.strip("〔〕")
                    collation_rows.append(
                        dict(
                            start_s=st, end_s=et, kind="interlude", text=final,
                            role=mk, speaker="", qupai=qp, tag="谱面明标",
                            burn="是", confidence=conf, note=full_note
                        )
                    )
                else:
                    # Non-burned inferred short interlude or excluded non-woniu item
                    if "未决" in note_raw or "非卧牛" in final:
                        tag = "未决/排除-不烧录"
                        conf_out = "未决"
                        role_out = "非卧牛备考"
                    else:
                        tag = "曲式实唱推断-不烧录"
                        conf_out = conf
                        role_out = "短垫过门"
                    collation_rows.append(
                        dict(
                            start_s=st, end_s=et, kind="interlude", text=final,
                            role=role_out, speaker="", qupai=qp, tag=tag,
                            burn="否", confidence=conf_out, note=full_note
                        )
                    )
            else:
                # Lyric row: 领, 合, 领接合
                if lh == "领":
                    role_out = "领唱"
                    tag_out = "改词定稿" if orig != final else "实唱定稿"
                elif lh == "合":
                    role_out = "合唱"
                    tag_out = "书谱式合唱"
                elif lh == "领接合":
                    role_out = "领接合"
                    tag_out = "独唱末字众和接长音"
                else:
                    role_out = lh
                    tag_out = "唱词"

                sp = active_speaker(st, et, lh)
                collation_rows.append(
                    dict(
                        start_s=st, end_s=et, kind="lyric", text=final,
                        role=role_out, speaker=sp, qupai=qp, tag=tag_out,
                        burn="是", confidence=conf, note=full_note
                    )
                )

    kind_order = {
        "title": 0,
        "subtitle": 1,
        "credit": 2,
        "qupai": 3,
        "entrance": 4,
        "lyric": 5,
        "interlude": 6,
    }
    all_rows = structural_rows + collation_rows
    all_rows.sort(key=lambda r: (r["start_s"], kind_order.get(r["kind"], 9), r["end_s"]))

    OUT_TIMELINE.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "序号", "起点", "终点", "起点秒", "终点秒", "层级类型", "文本",
        "领合", "演唱者", "曲牌", "注记标签", "烧录字幕", "置信度", "备注",
    ]
    with OUT_TIMELINE.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fieldnames)
        for idx, r in enumerate(all_rows, 1):
            w.writerow([
                idx,
                fmt_ass_time(r["start_s"]),
                fmt_ass_time(r["end_s"]),
                f"{r['start_s']:.2f}",
                f"{r['end_s']:.2f}",
                r["kind"],
                r["text"],
                r["role"],
                r["speaker"],
                r["qupai"],
                r["tag"],
                r["burn"],
                r["confidence"],
                r["note"],
            ])

    burned_cnt = sum(1 for r in all_rows if r["burn"] == "是")
    unburned_cnt = len(all_rows) - burned_cnt
    print(f"[OK] Wrote {OUT_TIMELINE}: {len(all_rows)} total rows ({burned_cnt} burned, {unburned_cnt} table-only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
