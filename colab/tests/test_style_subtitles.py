"""Check the reviewed text and timeline independently of any local fonts."""
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import style_subtitles as style
import mux_subtitles as mux


def dialogues(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("Dialogue: "):
            yield line[10:].split(",", 9)


class TestSubtitleDesign(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_reviewed_text_and_centiseconds(self):
        style.prepare(self.root)
        for key, label in style.STYLES.items():
            src = style.SOURCE / f"八仙庆寿 · {label}.ass"
            old = [(r[1], r[2], style.plain(r[9])) for r in dialogues(src)
                   if r[0] == "2" and r[3] in ("Solo", "Reply", "Mark") and r"\an4" not in r[9]]
            out = list(dialogues(self.root / f"{key}.ass"))
            opening = [r[9] for r in out if r[1] == "0:00:02.23"]
            self.assertEqual([style.plain(t) for t in opening if r"\p1" not in t],
                             ["八仙庆寿", "单弦群曲 · 腰截"])
            self.assertFalse(any("23258D" in t for t in opening))
            body = [(r[1], r[2], style.plain(r[9])) for r in out
                    if r[3] in ("Solo", "Reply", "Mark") and not r[4]]
            self.assertEqual(old, body)
            self.assertEqual(len(body), 167 + 41)
            self.assertEqual(sum(bool(r[4]) for r in out), 12 + 14)
            choruses = [r[9] for r in out if "（合）" in r[9]]
            self.assertEqual(len(choruses), 42)
            for line in choruses:
                self.assertRegex(line, r"\\i0[^}]*\}（合）")
                self.assertNotIn(r"\i1", line)
        chapters = (self.root / "chapters.ffmeta").read_text(encoding="utf-8")
        starts = re.findall("START=([0-9]+)", chapters)
        ends = re.findall("END=([0-9]+)", chapters)
        self.assertEqual(len(starts), 13)
        self.assertEqual(starts[1:], ends[:-1])
        self.assertEqual((starts[0], ends[-1]), ("0", "1028040"))
        self.assertEqual((self.root/"lyrics.srt").read_bytes(), (style.SOURCE/"八仙庆寿 · 唱词.srt").read_bytes())

    def test_pack_and_extract_only_named_assets(self):
        style.prepare(self.root)
        (self.root/"fonts").mkdir()
        for item in mux.FONTS:
            (self.root/item).write_bytes(b"test")
        (self.root/"never-pack.txt").touch()
        path = style.archive(self.root)
        self.assertTrue((mux.unpack(path, self.root/"backup")/"lyrics.srt").is_file())
        with zipfile.ZipFile(path, "a") as z:
            z.writestr("../other", b"no")
        with self.assertRaises(ValueError):
            mux.unpack(path, self.root/"invalid")

    def test_multiple_runs_require_explicit_choice(self):
        for key in ("MEGA_A", "MEGA_B", "CHECK_C"):
            clip = self.root / key / "v89" / f"{style.BASENAME}.mp4"
            clip.parent.mkdir(parents=True)
            clip.touch()
            clip.with_suffix(".json").touch()
        with self.assertRaises(RuntimeError):
            mux.locate(self.root)
        self.assertEqual(mux.locate(self.root, "MEGA_A").parents[1].name, "MEGA_A")
        with self.assertRaises(ValueError):
            mux.locate(self.root, "CHECK_C")

    def test_notebook(self):
        nb = json.loads((HERE / "Baxian_Qingshou_V89_Subtitles.ipynb").read_text(encoding="utf-8"))
        self.assertNotIn("accelerator", nb["metadata"])
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                compile("".join(cell["source"]), "cell", "exec")
