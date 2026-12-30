import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mux_subtitles as sub


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class MuxTest(unittest.TestCase):
    def test_two_second_release(self):
        font = next((p for p in (Path("C:/Windows/Fonts/arial.ttf"),
                     Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                     Path("/System/Library/Fonts/Supplemental/Arial.ttf")) if p.is_file()), None)
        if font is None:
            self.skipTest("a local font is needed")
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(sub, "FRAMES", 50))
        (base / "fonts").mkdir()
        for path in sub.FONTS:
            shutil.copyfile(font, base / path)
        for name in sub.STYLES:
            (base / f"{name}.ass").write_text(
                "[Script Info]\nScriptType: v4.00+\nPlayResX: 1280\nPlayResY: 960\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                f"Dialogue: 0,0:00:00.00,0:00:01.84,Default,,0,0,0,,{name}\n", encoding="utf-8")
        (base / "chapters.ffmeta").write_text(";FFMETADATA1\n" + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={i*150}\nEND={(i+1)*150 if i<12 else 2000}\ntitle=Part {i}\n"
            for i in range(13)), encoding="utf-8")
        src, flac = base / "R2.mp4", base / "R2.flac"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=1280x960:r=25:d=2",
                        "-f", "lavfi", "-i", "sine=f=330:r=44100:d=2", "-c:v", "libx264", "-threads", "2",
                        "-preset", "ultrafast", "-ac", "2", "-c:a", "aac", src,
                        "-vn", "-ac", "2", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", flac], check=True)
        digest = sub._sha(src)
        receipt = src.with_suffix(".json")
        receipt.write_text(json.dumps(dict(output_sha256=digest, audio_flac_sha256=sub._sha(flac))))
        dest = base / "out"
        renders = sub.mux(src, base, dest, "BOTH", flac=flac)
        self.assertEqual([p.suffix for p in renders], [".mp4", ".mkv"])
        self.assertNotEqual(sub._stream_hash(src, "v"), sub._stream_hash(renders[0], "v"))
        with patch.object(sub, "_encode", side_effect=AssertionError("duplicate encode")):
            self.assertEqual(renders, sub.mux(src, base, dest, "BOTH", flac=flac))
        [aac] = sub.mux(src, base, dest, "MKV", style="mincho")
        self.assertEqual(sub._probe(aac)["streams"][3]["disposition"]["default"], 1)
        self.assertEqual(sub._sha(src), digest)
        renders[0].write_bytes(b"conflict")
        with self.assertRaises(FileExistsError):
            sub.mux(src, base, dest)
        self.assertEqual(renders[0].read_bytes(), b"conflict")
        receipt.write_text('{"output_sha256":"bad"}')
        with self.assertRaises(ValueError):
            sub.mux(src, base, dest)
