"""Exercise the real V8.5 resume loop with one byte per frame and no GPU."""
from __future__ import annotations

import ast
import json
import runpy
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


ENGINE = (Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" / "画面_Zerg竞赛"
          / "cinema_sota" / "v80_megacook_a100_titan.py")


def load_render_loop():
    # Importing the complete engine initializes CUDA and third-party model stacks.
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    loop = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_full_v8")

    def concat(command, check):
        lines = Path(command[command.index("-i") + 1]).read_text(encoding="utf-8").splitlines()
        Path(command[-1]).write_bytes(b"".join(Path(line[6:-1]).read_bytes() for line in lines))

    cuda = Mock()
    cuda.get_device_name.return_value = "mock"
    cuda.max_memory_allocated.return_value = 0
    env = dict(TOTAL_FRAMES=25701, json=json, time=time, shutil=shutil, Path=Path,
               torch=SimpleNamespace(cuda=cuda), sp=SimpleNamespace(run=concat),
               set_windows_wake_lock=lambda enabled: None, print=lambda *a, **kw: None,
               _count_frames=lambda p: p.stat().st_size if p.exists() else 0,
               _ffmpeg_writer=lambda p, *a, **kw: SimpleNamespace(stdin=p.open("wb"), wait=lambda: 0),
               _write_id_csv_v8=lambda p, rows, tag, **kw: p.touch())
    exec(compile(ast.Module([loop], []), str(ENGINE), "exec"), env)
    return env["run_full_v8"]


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.chunks, self.stage, self.master = root / "chunks_80", root / "stage", root / "master.mp4"
        logs = self.chunks / "id_logs"
        logs.mkdir(parents=True)
        for i in range(57):
            (self.chunks / f"chunk_{i:03d}.mp4").write_bytes(b"a" * 80)
            (logs / f"chunk_{i:03d}.csv").touch()

    def render(self, **options):
        calls = []

        def process(reader, snow, start, end, return_raw):
            calls.append((start, end))
            return [memoryview(b"b")] * (end - start + 1), []

        pipe = SimpleNamespace(body_engine_name="flashvsr4x", face_engine_name="hypir512",
                               process_chunk=process, last_profile={"wide_frames": 8})
        load_render_loop()(pipe, None, set(), self.chunks, self.master, self.stage,
                           chunk_size=80, **options)
        return calls

    def test_preview_chunks_render_once_and_never_assemble(self):
        request = dict(preview_chunks=[100, 94, 83], protect_first=83)
        self.assertEqual(self.render(**request), [(6640, 6719), (7520, 7599), (8000, 8079)])
        self.assertEqual(self.render(**request), [])
        self.assertFalse(self.master.exists())
        with self.assertRaises(ValueError):
            self.render(preview_chunks=[82], protect_first=83)

    def test_colab_entry_point_keeps_a_output_and_protection(self):
        runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "render_v85.py"))
        command = runner["build_command"]("full", "A", protect_first=57)

        def value(name):
            return command[command.index(name) + 1]

        self.assertEqual(value("--protect-first"), "57")
        self.assertEqual(value("--chunk-size"), "80")
        self.assertEqual(value("--face-engine"), "hypir512")
        self.assertEqual(value("--body-engine"), "flashvsr4x")
        self.assertTrue(Path(value("--chunks-dir")).as_posix().endswith(
            "/baxian_colab_output_v80/runs_v85/flashvsr4x_hypir512/chunks_80"))

    def test_resume_after_57_complete_chunks(self):
        calls = self.render(protect_first=57)
        self.assertEqual(len(calls), 265)
        self.assertEqual(calls[0], (4560, 4639))
        self.assertEqual(calls[-1], (25680, 25700))
        self.assertEqual(sum(end - start + 1 for start, end in calls), 21141)
        self.assertEqual(self.master.read_bytes(), b"a" * 4560 + b"b" * 21141)
        progress = json.loads((self.chunks / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual(progress["rendered_this_run"], 21141)
        self.assertEqual(progress["remaining_in_range"], 0)
        self.assertEqual(progress["wide_frames"], 8)

    def test_protected_chunk_never_overwritten_on_drive_error(self):
        log = self.chunks / "id_logs" / "chunk_056.csv"
        log.unlink()
        with self.assertRaisesRegex(RuntimeError, "chunk_056.mp4"):
            self.render(protect_first=57)
        self.assertFalse(log.exists())
        self.assertFalse((self.chunks / "chunk_057.mp4").exists())
        self.assertFalse((self.chunks / "progress.json").exists())
        self.assertEqual((self.chunks / "chunk_056.mp4").read_bytes(), b"a" * 80)

    def test_repair_only_missing_log_and_short_chunk(self):
        log = self.chunks / "id_logs" / "chunk_002.csv"
        log.unlink()
        short = self.chunks / "chunk_035.mp4"
        short.write_bytes(b"a" * 79)
        self.assertEqual(self.render(end_chunk=57), [(160, 239), (2800, 2879)])
        self.assertTrue(log.exists())
        self.assertEqual(short.stat().st_size, 80)
        self.assertFalse(self.master.exists())


if __name__ == "__main__":
    unittest.main()
