"""Exercise the CPU path with real FFmpeg streams, without any private recordings."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "baxian_audio"
spec = importlib.util.spec_from_file_location("finish_v89", HERE / "finish_v89.py")
finish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finish)


class AudioFinish(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.results = self.root / "baxian_audio_r1" / "results" / ("MEGA_" + finish.version())
        self.results.mkdir(parents=True)
        self.audio = self.results / "Baxian_R2_consensus.flac"
        self.master = self.root / finish.MASTER
        self.master.parent.mkdir(parents=True)
        self.master.touch()

    def report(self):
        data = dict(profile="MEGA", code=finish.version(), consensus=dict(hash=finish.sha(self.audio)))
        (self.results / "report.json").write_text(json.dumps(data), encoding="utf-8")

    def test_no_training_in_cpu_mode_and_do_not_use_stale_files(self):
        with self.assertRaisesRegex(FileNotFoundError, "MUX_ONLY"):
            finish.run(self.root, self.root, "MUX_ONLY")
        self.audio.write_bytes(b"new")
        self.report()
        self.audio.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "不一致"):
            finish.run(self.root, self.root)
        with self.assertRaises(FileExistsError):
            finish.publish(self.audio, self.master)
        self.assertEqual(self.master.stat().st_size, 0)

    def test_notebook(self):
        note = json.loads((HERE / "Baxian_Audio_V89.ipynb").read_text(encoding="utf-8"))
        cells = [c for c in note["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 2)
        for c in cells:
            self.assertFalse(c["outputs"])
            compile("".join(c["source"]), "cell", "exec")
        self.assertEqual(finish.SAMPLES, 45336564)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_stream_copy_sample_count_and_reentry(self):
        def make(source, *args):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", source, *args], check=True)
        make("color=s=1280x960:r=25:d=2", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast", self.master)
        make("sine=f=440:r=44100:d=2", "-ac", "2", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", self.audio)
        self.report()
        with self.assertRaises(ValueError):
            finish.check_audio(self.audio)
        with self.assertRaises(ValueError):
            finish.check_picture(self.master)
        before = finish.sha(self.master)
        with patch.multiple(finish, FRAMES=50, SAMPLES=88200):
            dest = finish.run(self.root, self.root, "MUX_ONLY")
            self.assertEqual(dest, finish.run(self.root, self.root))
            self.assertEqual(finish.run(self.root, self.root, "AUDIO_ONLY"), self.audio)
            self.assertEqual(finish.sha(self.master), before)
            self.assertEqual(finish.picture_hash(dest), finish.picture_hash(self.master))
            self.assertEqual(json.loads(dest.with_suffix(".json").read_text())["output_sha256"], finish.sha(dest))
            with self.assertRaises(ValueError):
                finish.check_picture(dest)
