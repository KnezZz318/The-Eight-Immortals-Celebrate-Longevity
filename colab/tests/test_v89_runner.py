"""V8.9 version isolation and restart tests, without a GPU or Google Drive."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_v89 as runner

HEADER = ("tag,frame,track_id,fw_608,arcface_cos_raw,best_1987_ref,"
          "arcface_cos_1987,mar_diff,ear_diff,blur_struct_corr\n")


def make_chunk(folder, i, version=b"A"):
    video, csv = runner._pair(folder, i)
    csv.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(version * min(80, runner.v85.FRAMES - i * 80))
    csv.write_text(HEADER + (f"chunk{i:03d},{i * 80},1,55,,,,,,\n" if i % 2 else ""), encoding="utf-8")
    return video, csv


def streams(path):
    # Stand in for ffprobe with one byte per video packet.
    return [dict(codec_type="video", nb_read_packets=path.stat().st_size, width=1280,
                 height=960, r_frame_rate="25/1")]


class RunnerTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(runner, "STAGE", root / "local_stage"))
        source = root / "source.mp4"
        source.touch()
        self.enterContext(patch.multiple(runner.v85, OUT=root, SOURCE=source, _streams=streams))
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.get_device_properties.return_value = Mock(total_memory=24_000_000_000)
        self.cuda.get_device_properties.return_value.name = "NVIDIA L4"
        self.enterContext(patch.dict(sys.modules, {"torch": Mock(cuda=self.cuda)}))
        self.old = runner.v85.run_dir("A") / runner.CHUNKS
        self.new = runner.run_dir() / runner.CHUNKS

    def test_low_memory_gpu_stops_before_drive_writes(self):
        video, _ = make_chunk(self.new, 83, b"B")
        gpu = self.cuda.get_device_properties.return_value
        gpu.name, gpu.total_memory = "Tesla T4", 16_000_000_000
        with patch.object(runner, "_run_engine") as engine, patch.object(runner, "_seed_prefix") as seed:
            for kwargs in ({}, {"preview": True, "overwrite_preview": True}):
                with self.assertRaisesRegex(RuntimeError, "Tesla T4.*L4.*A100"):
                    runner.run(**kwargs)
            self.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Cell 7"):
                runner.run()
            engine.assert_not_called()
            seed.assert_not_called()
        self.assertEqual(video.read_bytes(), b"B" * 80)
        gpu.name, gpu.total_memory = "NVIDIA A100", 40_000_000_000
        self.cuda.is_available.return_value = True
        runner._check_render_gpu()

    def test_validate_only_does_not_require_cuda_source_or_weights(self):
        runner.v85.SOURCE.unlink()
        self.cuda.is_available.return_value = False
        with patch.object(runner, "validate_outputs") as check, patch.object(runner, "run") as render:
            runner.main(["--validate-only"])
            check.assert_called_once_with(False)
            runner.main(["--validate-only", "--close-first"])
            check.assert_called_with(True)
            render.assert_not_called()
            self.cuda.is_available.assert_not_called()

    def test_real_child_failure_relay_includes_stderr_in_bounded_tail(self):
        script = ("print('old progress')\nprint('line\\n' * 70)\n"
                  "raise RuntimeError('CUDA out of memory')")
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(RuntimeError) as exc:
            runner._run_engine([sys.executable, "-u", "-c", script])
        self.assertIn("old progress", out.getvalue())
        self.assertIn("RuntimeError: CUDA out of memory", out.getvalue())
        self.assertIn("Traceback", str(exc.exception))
        self.assertIn("RuntimeError: CUDA out of memory", str(exc.exception))
        self.assertIn("退出码 1", str(exc.exception))
        self.assertNotIn("old progress", str(exc.exception))

    def test_interrupt_terminates_and_reaps_hung_engine(self):
        with patch.object(runner.subprocess, "Popen") as launch:
            process = launch.return_value.__enter__.return_value
            process.stdout.__iter__.side_effect = KeyboardInterrupt()
            process.poll.return_value = None
            process.wait.side_effect = [runner.subprocess.TimeoutExpired("engine", 5), -9]
            with self.assertRaises(KeyboardInterrupt):
                runner._run_engine(["engine"])
            process.terminate.assert_called_once()
            process.kill.assert_called_once()
            self.assertEqual(process.wait.call_count, 2)

    def test_isolated_prefix_and_full_resume(self):
        for i in range(84):
            make_chunk(self.old, i)
        preview, _ = make_chunk(self.new, 89, version=b"B")
        src, _ = runner._pair(self.old, 82)
        dest, _ = runner._pair(self.new, 82)
        dest.with_suffix(".mp4.partial").write_bytes(b"incomplete")
        with patch.object(runner, "_run_engine") as call, patch.object(runner, "_add_original_audio"):
            runner.run()
        command = call.call_args.args[0]
        self.assertIn("--v89", command)
        self.assertNotIn("--close-first", command)
        self.assertEqual(command[command.index("--protect-first") + 1], "83")
        self.assertEqual(command[command.index("--chunks-dir") + 1], str(self.new))
        self.assertEqual(command[command.index("--out-master") + 1], str(runner.master_path()))
        self.assertNotIn("--start-chunk", command)
        self.assertNotIn(str(self.old), command)
        self.assertEqual(sum(1 for _ in self.new.glob("*.mp4")), 84)
        self.assertEqual(src.read_bytes(), dest.read_bytes())
        self.assertFalse(runner._pair(self.new, 83)[0].exists())
        self.assertEqual(preview.read_bytes(), b"B" * 80)
        with patch.object(runner.shutil, "copyfile", side_effect=AssertionError("unexpected recopy")):
            runner._seed_prefix()
        dest.write_bytes(b"Z" * 80)
        os.utime(dest, (10, 10))
        with self.assertRaisesRegex(RuntimeError, "未覆盖"):
            runner._seed_prefix()
        self.assertEqual(dest.read_bytes(), b"Z" * 80)
        self.assertEqual(src.read_bytes(), b"A" * 80)

    def test_close_first_keeps_legacy_previews_and_stages_separate(self):
        root = runner.run_dir(True)
        close = root / runner.CHUNKS
        self.assertEqual(root.name, "flashvsr4x_hypir512_close")
        self.assertNotEqual(runner.stage_dir(True), runner.STAGE)
        for i in range(83):
            make_chunk(self.old, i)
        for i in runner.PREVIEWS:
            make_chunk(self.new, i, b"B")
        make_chunk(close, 89, b"C")
        with patch.object(runner, "_run_engine") as call, patch.object(runner, "_add_original_audio") as mux:
            runner.run(close_first=True)
        cmd = call.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--v89") + 1], "--close-first")
        self.assertEqual(cmd[cmd.index("--chunks-dir") + 1], str(close))
        self.assertEqual(cmd[cmd.index("--stage-dir") + 1], str(runner.stage_dir(True)))
        self.assertEqual(cmd[cmd.index("--out-master") + 1], str(runner.master_path(True)))
        self.assertEqual(cmd[cmd.index("--protect-first") + 1], "83")
        self.assertNotIn("--preview-chunks", cmd)
        mux.assert_called_once_with(True)
        self.assertEqual(runner._pair(close, 82)[0].read_bytes(), b"A" * 80)
        self.assertFalse(runner._pair(close, 83)[0].exists())
        self.assertEqual(runner._pair(close, 89)[0].read_bytes(), b"C" * 80)

        def render(command, **kwargs):
            self.assertIn("--close-first", command)
            self.assertEqual(command[command.index("--preview-chunks") + 1:], ["83", "94", "98"])
            for i in (83, 94, 98):
                make_chunk(close, i, b"C")

        with patch.object(runner, "_run_engine", side_effect=render) as call:
            runner.run(preview=True, close_first=True)
            runner.run(preview=True, close_first=True)
            self.assertEqual(call.call_count, 1)
        for i in runner.PREVIEWS:
            self.assertEqual(runner._pair(self.new, i)[0].read_bytes(), b"B" * 80)
        with patch.object(runner.v85, "_validate") as master, patch.object(runner, "_validate_audio") as audio:
            runner.validate_outputs(True)
            master.assert_called_once_with(root / runner.master_path().name, with_sound=False)
            audio.assert_called_once_with(root / runner.audio_path().name)

    def test_missing_or_corrupt_source_stops_before_render(self):
        video, csv = make_chunk(self.old, 0)
        with patch.object(runner, "_run_engine") as call:
            video.write_bytes(b"short")
            with self.assertRaisesRegex(RuntimeError, "帧数"):
                runner.run()
            video.write_bytes(b"x" * 80)
            csv.write_text(HEADER + "chunk001,80,1,55,,,,,,\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "日志"):
                runner.run()
            csv.unlink()
            with self.assertRaises(FileNotFoundError):
                runner.run()
            call.assert_not_called()

    def test_estimate_counts_only_missing_v89_pairs_including_short_final_chunk(self):
        for index in runner.PREVIEWS:
            make_chunk(self.new, index)
        make_chunk(self.new, 82)
        report = self.new / "progress.json"
        report.write_text(json.dumps(dict(last_chunk=98, remaining_in_range=0,
                                          rendered_this_run=320, gpu="A100", sec_per_frame=2)))
        estimate = runner._preview_estimate(self.new, runner.PREVIEWS)
        self.assertEqual(estimate, ("A100", 18741, 18741 * 2 / 3600))
        make_chunk(self.new, 321)
        self.assertEqual(runner._preview_estimate(self.new, runner.PREVIEWS)[1], 18720)
        self.assertIsNone(runner._preview_estimate(self.new, []))
        self.assertIsNone(runner._preview_estimate(self.new, [98]))

    def test_preview_only_builds_requested_v89_files(self):
        for i in runner.PREVIEWS:
            make_chunk(self.old, i)
        make_chunk(self.new, 94, version=b"B")
        seen = []

        def render(command, **kwargs):
            self.assertIn("--v89", command)
            indices = list(map(int, command[command.index("--preview-chunks") + 1:]))
            seen.append(indices)
            for i in indices:
                make_chunk(Path(command[command.index("--chunks-dir") + 1]), i, version=b"B")

        with patch.object(runner, "_run_engine", side_effect=render):
            runner.run(preview=True)
            runner.run(preview=True)
        self.assertEqual(seen, [[83, 89, 98]])
        for i in runner.PREVIEWS:
            self.assertEqual(runner._pair(self.new, i)[0].read_bytes(), b"B" * 80)
            self.assertEqual(runner._pair(self.old, i)[0].read_bytes(), b"A" * 80)
        self.assertFalse(runner.master_path().exists())


    def test_last_chunk_21_frames(self):
        video, log = make_chunk(self.new, 321)
        runner._validate_pair(video, log, 321)
        log.write_text(HEADER + "chunk321,25701,1,55,,,,,,\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "日志"):
            runner._validate_pair(video, log, 321)
        video.write_bytes(b"A" * 80)
        with self.assertRaisesRegex(RuntimeError, "帧数"):
            runner._validate_pair(video, log, 321)
        with self.assertRaises(ValueError):
            runner._validate_pair(video, log, 322)

    def test_preview_repair_overwrite_and_hard_audit(self):
        for i in runner.PREVIEWS:
            make_chunk(self.old, i)
            make_chunk(self.new, i, b"B")
        protected, _ = make_chunk(self.new, 82)
        runner._pair(self.new, 83)[0].write_bytes(b"bad")
        runner._pair(self.new, 89)[1].write_text("bad", encoding="utf-8")
        _, missing = runner._pair(self.new, 94)
        missing.rename(missing.with_suffix(".partial.csv"))
        seen = []

        def render(command, **kwargs):
            indices = list(map(int, command[command.index("--preview-chunks") + 1:]))
            seen.append(indices)
            for i in indices:
                self.assertFalse(any(p.exists() for p in runner._pair(self.new, i)))
                make_chunk(self.new, i, b"C")

        with patch.object(runner, "_run_engine", side_effect=render):
            runner.run(preview=True)
            self.assertEqual(seen, [[83, 89, 94]])
            self.assertEqual(runner._pair(self.new, 98)[0].read_bytes(), b"B" * 80)
            self.assertEqual(len(list((runner.run_dir() / "quarantine").iterdir())), 3)
            runner.run(preview=True, overwrite_preview=True)
            self.assertEqual(seen[-1], [83, 89, 94, 98])
            self.assertEqual(len(list((runner.run_dir() / "previous_previews").iterdir())), 4)
            runner.run(hard_audit=True)
            self.assertEqual(seen[-1], [140, 165, 218, 290, 292])
            runner.run(preview=True, hard_audit=True)
            self.assertEqual(len(seen), 3)
        for i in runner.PREVIEWS:
            self.assertEqual(runner._pair(self.old, i)[0].read_bytes(), b"A" * 80)
        with self.assertRaises(ValueError):
            runner._preview_pending(82, True)
        with self.assertRaises(ValueError):
            runner.build_command([82])
        self.assertEqual(protected.read_bytes(), b"A" * 80)

    def test_transient_io_and_persistent_io(self):
        make_chunk(self.new, 83)
        with patch.object(runner.time, "sleep") as delay:
            with patch.object(runner.v85, "_streams", side_effect=[OSError("EIO"), streams(runner._pair(self.new, 83)[0])]):
                self.assertFalse(runner._preview_pending(83))
                delay.assert_called_once()
            with patch.object(runner.v85, "_streams", side_effect=OSError("EIO")) as probe:
                with self.assertRaises(OSError):
                    runner._preview_pending(83)
                self.assertEqual(probe.call_count, 3)
        self.assertFalse((runner.run_dir() / "quarantine").exists())

    def test_prefix_cache_size_check_and_reverification(self):
        src, _ = make_chunk(self.old, 0)
        dest, _ = runner._pair(self.new, 0)
        with patch.object(runner, "FIRST_NEW", 1):
            with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
                runner._seed_prefix()
            cache = json.loads((self.new / ".prefix_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(cache[dest.name]["sha256"], hashlib.sha256(b"A" * 80).hexdigest())
            self.assertEqual(cache[dest.name]["size"], 80)
            with patch.object(runner, "_sha256", side_effect=AssertionError("rehash")), \
                    patch.object(runner.v85, "_streams", side_effect=AssertionError("reprobe")):
                runner._seed_prefix()
                dest.write_bytes(b"short")
                with self.assertRaisesRegex(RuntimeError, "未覆盖"):
                    runner._seed_prefix()
            dest.write_bytes(b"Z" * 80)
            with self.assertRaisesRegex(RuntimeError, "未覆盖"):
                runner._seed_prefix(reverify_prefix=True)
            self.assertEqual(src.read_bytes(), b"A" * 80)
            dest.write_bytes(b"A" * 80)
            (self.new / ".prefix_manifest.json").write_text("{", encoding="utf-8")
            runner._seed_prefix()
            with patch.object(runner, "_sha256", wraps=runner._sha256) as digest:
                runner._seed_prefix(reverify_prefix=True)
                self.assertEqual(digest.call_count, 4)

    def test_local_audio_mux_skip_and_rebuild(self):
        runner.run_dir().mkdir(parents=True)
        master = runner.master_path()
        master.touch()
        clip = runner.audio_path()
        tmp = runner.STAGE / "audio_master.tmp.mp4"

        def encode(command, **kwargs):
            self.assertEqual(command[-1], tmp)
            self.assertEqual(command[command.index("-c") + 1], "copy")
            self.assertIn("1:a:0", command)
            tmp.write_bytes(b"audio")

        with patch.object(runner.v85, "_validate") as validate, \
                patch.object(runner.subprocess, "check_output", return_value="aac\n"), \
                patch.object(runner.subprocess, "run", side_effect=encode) as mux:
            self.assertEqual(runner._add_original_audio(), clip)
            validate.assert_any_call(tmp, with_sound=True)
            validate.assert_any_call(clip.with_suffix(".partial.mp4"), with_sound=True)
            self.assertFalse(tmp.exists())
            self.assertEqual(clip.read_bytes(), b"audio")
            runner._add_original_audio()
            self.assertEqual(mux.call_count, 1)
            os.utime(clip, (1, 1))
            runner._add_original_audio()
            self.assertEqual(mux.call_count, 2)
            with patch.object(runner.subprocess, "check_output", side_effect=["mp3", "aac", "aac"]):
                runner._add_original_audio()
            self.assertEqual(mux.call_count, 3)
            runner.validate_outputs()
            os.utime(clip, (1, 1))
            with patch.object(runner, "_validate_audio", side_effect=RuntimeError("bad")):
                with self.assertRaises(RuntimeError):
                    runner._add_original_audio()
            self.assertEqual(clip.read_bytes(), b"audio")

    def test_notebook_cells_and_runner_controls(self):
        notebook = Path(runner.__file__).with_name("Baxian_Qingshou_V89_MegaCook.ipynb")
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        self.assertEqual(len(code), 5)
        for source in code:
            compile(source, "cell", "exec")
            for nested in source.split('"""')[1::2]:
                compile(nested, "probe", "exec")
        gpu = self.cuda.get_device_properties.return_value
        gpu.name, gpu.total_memory = "Tesla T4", 16_000_000_000
        with patch.object(runner.subprocess, "run") as launch:
            with self.assertRaisesRegex(RuntimeError, "Tesla T4.*L4.*A100"):
                exec(code[0], {})
            launch.assert_not_called()
        self.assertIn("'/content/stage_v89'", code[0])
        api = dict(vars(runner), run=Mock(), STAGE=runner.STAGE)
        make_chunk(self.old, 82)
        display = Mock()
        with patch("runpy.run_path", return_value=api), patch.dict(sys.modules, {"IPython.display": display}), \
                patch.object(runner.subprocess, "run") as call:
            six = code[3].replace("/content/baxian/colab/render_v89.py", Path(runner.__file__).as_posix())
            scope = {}
            exec(six, scope)
            api["run"].assert_called_once_with(preview=False, hard_audit=False, overwrite_preview=False,
                                               reverify_prefix=False, close_first=False)
            self.assertEqual(scope["RUN"], runner.run_dir())
            self.assertEqual(scope["MASTER"], str(runner.master_path()))
            six = six.replace("CLOSE_FIRST = False", "CLOSE_FIRST = True")
            exec(six, scope)
            self.assertTrue(api["run"].call_args.kwargs["close_first"])
            self.assertEqual(scope["RUN"], runner.run_dir(True))
            self.assertEqual(scope["MASTER"], str(runner.master_path(True)))
            six = six.replace("PREVIEW_ONLY = False", "PREVIEW_ONLY = True")
            exec(six, {})
            self.assertEqual(display.Video.call_count, 4)
            self.assertIn("concat", call.call_args_list[0].args[0])
            self.assertEqual(Path(call.call_args_list[0].args[0][-1]).parent, runner.stage_dir(True))
            self.assertIn("scale=640:480:flags=lanczos", call.call_args.args[0])
            self.assertIn("23", call.call_args.args[0])
            exec(six.replace("HARD_AUDIT = False", "HARD_AUDIT = True"), {})
            self.assertEqual(display.Video.call_count, 9)
        for frame in (341, 3118, 19644, 21866, 23279, 23280, 6639, 6640, 7160, 7545, 7865, 25700):
            self.assertIn(f", {frame})", code[4])

    def test_standalone_cell_7_calls_cpu_validator_without_model_setup(self):
        notebook = Path(runner.__file__).with_name("Baxian_Qingshou_V89_MegaCook.ipynb")
        seven = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][-1]["source"])
        seven = seven.replace("/content", runner.v85.OUT.as_posix())
        entry = runner.v85.OUT / "baxian/colab/render_v89.py"
        runner.run_dir().mkdir(parents=True)
        runner.master_path().touch()
        runner.audio_path().touch()
        api = dict(vars(runner), run=Mock(), validate_outputs=Mock(side_effect=RuntimeError("validator reached")))
        def clone(cmd, **kwargs):
            self.assertEqual(cmd[:2], ["git", "clone"])
            self.assertEqual(Path(cmd[-1]), entry.parents[1])
            entry.parent.mkdir(parents=True)
            entry.touch()
        modules = {name: Mock() for name in ("google.colab", "IPython.display", "cv2", "numpy")}
        with patch("runpy.run_path", return_value=api), patch.dict(sys.modules, modules), \
                patch.object(runner.subprocess, "run", side_effect=clone):
            with self.assertRaisesRegex(RuntimeError, "validator reached"):
                exec(seven, {})
        modules["google.colab"].drive.mount.assert_called_once()
        api["validate_outputs"].assert_called_once_with(False)
        api["run"].assert_not_called()
        self.cuda.is_available.assert_not_called()


if __name__ == "__main__":
    unittest.main()
