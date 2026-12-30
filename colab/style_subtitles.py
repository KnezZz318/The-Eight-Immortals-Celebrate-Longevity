"""Typeset the reviewed P15 captions in separate delivery files. No changes to source cues."""
import argparse
import csv
from pathlib import Path
import re
import shutil
import zipfile

SOURCE = Path(__file__).resolve().parents[1] / "Gemini_校勘与画面" / "字幕"
INK, GOLD, PAPER = "16121A", "A3D9F4", "E3F6FF"  # ASS uses BGR
SERIF, BRUSH = "Huiwen-mincho Revised", "STXingkai"
STYLES = {"xingkai": "行楷", "mincho": "汇文明朝"}
BASENAME = "V89_Baxian_R2_consensus"
TITLE = "八仙庆寿"


def plain(s):
    return re.sub(r"\{[^}]*\}", "", s)


def timeline():
    with (SOURCE / "统一时间表.csv").open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def chapter_data(rows):
    tunes = [(round(float(r["起点秒"]) * 1000), r["文本"]) for r in rows if r["层级类型"] == "qupai"]
    if len(tunes) != 12 or tunes != sorted(tunes):
        raise ValueError("请复核曲牌时间表")
    labels = iter(["数唱（一）", "数唱（二）", "数唱（三）"])
    starts = [(0, "片头与报幕")] + [(ms, next(labels) if name == "数唱" else name) for ms, name in tunes]
    result = [";FFMETADATA1", "title=八仙庆寿 · 单弦群曲"]
    for i, (ms, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else 1028040
        result += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={ms}", f"END={end}", f"title={name}"]
    return "\n".join(result) + "\n"


def panel(w, h, cut=6, pad=0):
    # A single mitred outline. Coordinates stay local to the drawing.
    l, t, r, b = pad, pad, w-pad, h-pad
    return (f"m {l+cut} {t} l {r-cut} {t} {r} {t+cut} {r} {b-cut} {r-cut} {b} "
            f"{l+cut} {b} {l} {b-cut} {l} {t+cut} {l+cut} {t}")


def style_ass(source, brush):
    header, raw = source.split("[Events]", 1)
    header = header.replace("Title: 八仙庆寿 · 单弦群曲", "Title: 八仙庆寿 · 单弦群曲 · V8.9")
    main = BRUSH if brush else SERIF
    size = 68 if brush else 70
    lines = []
    for line in header.splitlines():
        if line.startswith(("Style: Solo,", "Style: Reply,")):
            cols = line.split(",")
            cols[2] = str(size)
            cols[3] = "&H00" + (PAPER if "Solo" in cols[0] else "9CE3FF")
            cols[5:7] = ["&H12" + INK, "&H730B090D"]
            cols[13] = "3"
            cols[16:18] = ["2.65", "1.55"]
            line = ",".join(cols)
        lines.append(line)
    lines += ["[Events]", raw.strip().splitlines()[0]]
    cues = [s[10:].split(",", 9) for s in raw.splitlines() if s.startswith("Dialogue: ")]
    if len(cues) != 272:
        raise ValueError("校勘版 ASS 事件数已变化，请复核")
    tunes = [(a, b, plain(txt)) for layer, a, b, sty, *_, txt in cues if sty == "Tune" and layer == "1"]
    if len(tunes) != 12:
        raise ValueError("曲牌数量异常")
    fade = r"\fad(170,180)"

    for layer, begin, end, style, name, *_, body in cues:
        def emit(z, text, kind="Tune", actor=""):
            lines.append(f"Dialogue: {z},{begin},{end},{kind},{actor},0,0,0,,{text}")

        def draw(z, x, y, path, color, alpha="00", effects="", timing=fade):
            emit(z, rf"{{\an7\pos({x},{y})\p1\bord0\shad0\1c&H{color}&\1a&H{alpha}&{effects}{timing}}}" + path)

        def text(z, x, y, value, font, fs, color, sp=2, align=5, border=1.7, timing=fade, actor="", kind="Tune"):
            emit(z, rf"{{\an{align}\pos({x},{y})\fn{font}\fs{fs}\fsp{sp}\i0\1c&H{color}&"
                    rf"\3c&H{INK}&\bord{border}\shad1\blur0.35{timing}}}" + value, kind, actor)

        value = plain(body)
        if style == "Title":
            timing = r"\fad(550,370)"
            draw(0, 287, 676, panel(706, 227, 32), "0E090C", "77", r"\blur57", timing)
            text(3, 631, 740, value, BRUSH, 130, "BCEDFF", 13, border=2.5, timing=timing, kind="Title")
            for x in (313, 830):
                draw(1, x, 848, "m 0 1 l 56 0 137 1 56 2", GOLD, timing=timing)
            for x in (452, 816):
                draw(1, x, 844, "m 6 0 l 12 5 6 10 0 5", GOLD, timing=timing)
            # Four characters, read from top to bottom.
            draw(1, 908, 687, panel(34, 113, 3), "23258D", "0D",
                 r"\3c&H97CAE3&\bord1.2", timing)
            for j, c in enumerate("一九八七"):
                text(3, 925, 705+25*j, c, SERIF, 26, PAPER, 0, border=0, timing=timing)
        elif style == "Sub":
            text(3, 640, 849, value, SERIF, 42, PAPER, 5, border=1.6,
                 timing=r"\fad(550,370)", kind="Sub")
        elif style == "Tune":
            if layer != "1":
                continue
            w = 48 + 40*len(value)
            draw(0, 47, 40, panel(w, 57), "171016", "77", r"\blur4")
            draw(1, 46, 38, panel(w, 57), "211941", "17", r"\3c&H8AB4CA&\bord1.2")
            draw(2, 50, 42, panel(w-8, 49, 4), INK, "FF", r"\3c&H88BAD5&\3a&H64&\bord0.75")
            for x in (57, 46+w-19):
                draw(2, x, 62, "m 4 0 l 8 5 4 10 0 5", GOLD)
            text(3, 46+w//2, 66, value, SERIF, 42, "B7E5FF", 2, border=0)
        elif layer == "3":
            tune = next(t for a, b, t in tunes if a <= begin < b)
            x = 46 + 48 + 40*len(tune) + 24
            text(4, x, 67, "领唱", SERIF, 34, GOLD, 1, 4, 1.8)
            text(4, x+80, 66, name, main, 48, PAPER, 2, 4, 2, actor=name, kind="Solo")
        elif r"\an4" in body:
            label, person = value.split()
            x = 89 + 39*len(label)
            draw(0, 47, 795, panel(x + 166, 98, 16), INK, "76", r"\blur22")
            text(2, 69, 842, label, SERIF, 39, GOLD, 2, 4, 1.5)
            draw(2, x, 820, "m 0 0 l 1 0 1 17 5 22 1 27 1 44 0 44 0 27 -4 22 0 17", GOLD)
            text(3, x+22, 840, person, main, 60, PAPER, 4, 4, 2, actor=person, kind="Solo")
        elif style == "Mark":
            text(3, 640, 872, value, SERIF, 45, GOLD, 4, border=2, kind="Mark")
        else:
            # Keep the six connected half-lines and the upright chorus marker intact.
            new = body.replace(r"\pos(640,871)", r"\pos(640,871)\blur0.35")
            new = new.replace(r"\fs69", rf"\fs{size}").replace("94E2FF", "9CE3FF")
            new = new.replace(r"\i0\fs60" if brush else r"\i0", r"\i0\fs51\fsp1")
            new = new.replace(r"\fnSTXingkai\fs68", r"\fnSTXingkai")
            new = new.replace("（合）{" + rf"\fn{main}", "（合）{" + rf"\fsp3\fs{size}\fn{main}")
            emit(4, new, style, name)
    return "\n".join(lines) + "\n"


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for key, label in STYLES.items():
        original = (SOURCE / f"八仙庆寿 · {label}.ass").read_text(encoding="utf-8-sig")
        (dest / f"{key}.ass").write_text(style_ass(original, key == "xingkai"),
                                         encoding="utf-8-sig", newline="\n")
    shutil.copyfile(SOURCE / "八仙庆寿 · 唱词.srt", dest / "lyrics.srt")
    (dest / "chapters.ffmeta").write_text(chapter_data(timeline()), encoding="utf-8", newline="\n")


def subset_fonts(dest, xingkai, huiwen):
    """Local, private delivery only. Font binaries never enter the source repository."""
    from fontTools import subset
    from fontTools.ttLib import TTFont
    text = "".join(plain(s.split(",", 9)[-1]) for p in dest.glob("*.ass")
                   for s in p.read_text(encoding="utf-8-sig").splitlines()
                   if s.startswith("Dialogue: ") and r"\p1" not in s)
    folder = dest / "fonts"
    folder.mkdir(exist_ok=True)
    for source, filename in [(xingkai, "xingkai.ttf"), (huiwen, "huiwen.otf")]:
        with TTFont(source) as font:
            if font["OS/2"].fsType & 0x302:
                raise ValueError(f"字体嵌入限制，请使用可嵌入的字体 · {source}")
            missing = sorted({c for c in text if not c.isspace() and ord(c) not in font.getBestCmap()})
            if missing:
                raise ValueError(f"{filename} 缺字 {missing}")
            opts = subset.Options()
            opts.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14, 16, 17]
            opts.name_languages = ["*"]
            sub = subset.Subsetter(options=opts)
            sub.populate(text=text)
            sub.subset(font)
            font.save(folder / filename)


def archive(dest):
    """Only include the six named inputs, never other files from the working directory."""
    path = dest / "V89_subtitles.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for item in ("xingkai.ass", "mincho.ass", "lyrics.srt", "chapters.ffmeta",
                     "fonts/xingkai.ttf", "fonts/huiwen.otf"):
            z.write(dest / item, item)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fonts", type=Path, nargs=2, metavar=("XINGKAI", "HUIWEN"))
    args = parser.parse_args()
    prepare(args.dest)
    if args.fonts:
        subset_fonts(args.dest, *args.fonts)
        print(archive(args.dest))
    print(args.dest)
