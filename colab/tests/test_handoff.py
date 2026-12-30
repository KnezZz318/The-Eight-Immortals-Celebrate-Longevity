"""Exercise the handoff allowlist, version split and integrity checks offline."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import handoff as h


class HandoffTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base, self.out = tmp / "drive", tmp / "export"
        assets = self.base / h.INPUT
        patches = assets / "patches"
        patches.mkdir(parents=True)
        self.enterContext(patch.object(h, "PATCHES", [(3118, 3118)]))
        name = "patch_03118_03118.yuv"
        (patches / "manifest.json").write_text(json.dumps([dict(start=3118, end=3118, file=name)]))
        (patches / name).write_bytes(bytes(460800))
        for path in h.inputs(self.base):
            if not (self.base / path).exists():
                (self.base / path).write_bytes(b"sample")
        for i in range(84):
            v, c = h.pair(i)
            (self.base / c.parent).mkdir(parents=True, exist_ok=True)
            (self.base / v).write_bytes(b"m" * 80)
            (self.base / c).write_text("tag,frame,track_id,fw,raw,ref,score,mar,ear,corr\n")
        self.enterContext(patch.object(h.runner.v85, "_streams", return_value=[
            dict(codec_type="video", nb_read_packets=80, width=1280, height=960, r_frame_rate="25/1")]))

    def test_export_scope_and_tampering(self):
        (self.base / h.INPUT / "unrelated.txt").write_text("private")
        h.pack(self.base, self.out, 83)
        private = self.out / "restricted"
        self.assertEqual(h.verify(private)["last"], 83)
        self.assertFalse(list(self.out.rglob("unrelated.txt")))
        self.assertEqual({p.name for p in (self.out / "index").iterdir()}, {"README.md", "chunks.csv"})
        self.assertEqual(len((self.out / "index/chunks.csv").read_text().splitlines()), 85)
        card = (self.out / "index/README.md").read_text(encoding="utf-8")
        self.assertIn("path: chunks.csv", card)
        self.assertIn("0–6719", card)
        self.assertNotIn("id_logs", card)
        self.assertNotIn(str(self.out), card)
        with self.assertRaises(FileExistsError):
            h.pack(self.base, self.out, 83)
        (private / "MyDrive" / h.pair(83)[0]).write_bytes(b"x"*80)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            h.verify(private)

    def test_never_substitute_another_profile_or_skip_a_gap(self):
        self.assertEqual(h.pair(82, True), h.pair(82))
        self.assertNotEqual(h.pair(83, True), h.pair(83))
        for end, close in [(84, False), (83, True)]:
            with self.assertRaises(FileNotFoundError):
                h.pack(self.base, self.out, end, close)
        self.assertFalse(self.out.exists())

    def test_reject_redirected_patch(self):
        (self.base / h.INPUT / "patches/manifest.json").write_text(
            json.dumps([dict(start=3118, end=3118, file="../secret")]))
        with self.assertRaisesRegex(ValueError, "patch name"):
            h.pack(self.base, self.out, 83)
