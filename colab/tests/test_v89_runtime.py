"""Exercise chunk boundaries, model interfaces and failure recovery on CPU."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

SOTA = Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" / "画面_Zerg竞赛" / "cinema_sota"
sys.path.insert(0, str(SOTA))
import v80_megacook_a100_titan as v
import v89_runtime as rt


class RuntimeTests(unittest.TestCase):
    def test_true_context_tail_and_short_last_chunk(self):
        for count, tail in ((80, 8), (21, 0)):
            inputs = [np.full((2, 3, 3), i, np.uint8) for i in range(8 + count + tail)]
            for payload in (29, 40, 80):
                lengths = []
                def run(frames, first, last):
                    lengths.append(len(frames))
                    return frames[first:last]
                out = rt.streaming_windows(inputs, 8, count, payload, run)
                np.testing.assert_array_equal(out, inputs[8:8+count])
                if payload >= count:
                    self.assertEqual(lengths, [len(inputs)])

    def test_fallback_ladder(self):
        modes = []
        def process(*args):
            modes.append((engine.win_payload, engine.layout))
            if engine.layout == 2:
                raise torch.cuda.OutOfMemoryError()
            return [1]
        engine = SimpleNamespace(v89=True, win_payload=80, layout=2, _run_window=process,
                                 offload=lambda: None, pipe=None)
        out = v.FlashVSRNative4xEngine.process_sequence(engine, [1])
        self.assertEqual(out, [1])
        self.assertEqual(modes, [(80, 2), (40, 2), (29, 2), (29, 3)])

    def test_segmentation_visibility_and_boundary(self):
        face = np.ones((512, 512), np.uint8)
        self.assertTrue(rt.valid_track([face], [28]))
        self.assertFalse(rt.valid_track([face * 0], [24]))
        self.assertFalse(rt.valid_track([face], [80]))
        self.assertTrue(rt.hidden_behind([0, 0, 20, 20], [[7, 0, 45, 30]], 61))
        self.assertFalse(rt.hidden_behind([0, 0, 20, 20], [[7, 0, 45, 30]], 28))
        M = np.array([[1., 0., 0.], [0., 1., -600.]])
        mask = rt.valid_pixels(M)
        self.assertEqual(mask[380:].sum(), 0)
        self.assertTrue(mask[300].all())

    def test_no_magenta_from_patched_neighbor(self):
        img = np.full((720, 640), 128, np.uint8)
        bad = img.copy()
        bad[600:620] = 175
        bank = {21864: img, 21866: bad}
        out = v.fix_magenta_bar_yuv(bad, bank, 21865, {21865: (21864, 21866)}, {21866})
        self.assertEqual(out[605, 10], 128)

    def test_zone5_cache_between_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "z5_cache.npy"
            def reader():
                return v.SourceReaderV8("mock", {}, {23284: (23283, 23285)}, z5_cache=cache)
            frames = [np.full((456, 608, 3), i, np.uint8) for i in range(24)]
            with patch.object(v, "read_clean_p15_range_608", return_value=frames) as read, \
                 patch.object(v, "_clean_vhs_horizontal_streaks", return_value=frames), \
                 patch.object(v, "bridge_zone5_raw_608", side_effect=lambda a, b, n, repo: [a] * n):
                left = reader()._build_z5()
                right = reader()._build_z5()
                read.assert_called_once()
                self.assertEqual(len(right), 18)
                for i in left:
                    np.testing.assert_array_equal(left[i], right[i])

    def test_legacy_or_bad_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.csv"
            file.write_bytes(b"junk")
            self.assertFalse(rt.valid_log(file, 83, 6640, 6719))
            v._write_id_csv_v8(file, [], "chunk083", merge_existing=False)
            self.assertTrue(rt.valid_log(file, 83, 6640, 6719))
            with file.open("a") as f:
                f.write("chunk083,6643")
            self.assertFalse(rt.valid_log(file, 83, 6640, 6719))

    def test_stage1_highlight_knee(self):
        im = np.full((64, 128, 3), (176, 211, 248), np.uint8)
        im[18:44, 18:44] = 255
        im[:, 64:] = 255
        base = v.vhs_despeckle_and_filmic_recovery(im)
        new = v.vhs_despeckle_and_filmic_recovery(im, v89=True)
        self.assertLess(new[30, 30].mean(), base[30, 30].mean() - 5)
        np.testing.assert_array_equal(new[:, 112:], base[:, 112:])

    def test_compositor_keeps_context_out_of_output(self):
        # Real pipeline control flow. Stub the networks and temporal denoiser.
        sample = np.full((456, 608, 3), (115, 139, 181), np.uint8)
        raw = SimpleNamespace(read=lambda start, n: [sample] * n)
        keypoints = v.FFHQ_DST_512 * 0.18 + [190, 60]
        box = np.array([195, 70, 268, 150], dtype=np.float32)
        landmarks = np.zeros((68, 2), np.float32)
        landmarks[36:42], landmarks[42:48] = v.FFHQ_DST_512[:2]
        landmarks[[30, 48, 54]] = v.FFHQ_DST_512[2:]
        fe = SimpleNamespace(
            detect=lambda *a, **kw: [dict(kps=keypoints, score=0.95, bbox=box)],
            get_landmarks_68_on_512=lambda a: landmarks,
            get_embedding=lambda *a: np.ones(1))
        seg = np.ones((512, 512), np.uint8)
        parser = SimpleNamespace(kind="onnx", _parse_seg_512=lambda a: (seg, (), 14, 16))
        seen = []
        def restore(frames, median, widths):
            seen.append((len(frames), len(widths)))
            return frames
        hypir = SimpleNamespace(restore_track_512=restore, to=lambda *args: None,
                                fused_lora=True, full_resolution=True, face_bs=12)
        def body(frames, lead_warmup, tail):
            self.assertEqual((len(frames), lead_warmup, tail), (17, 8, 8))
            return [cv2.resize(sample, (1280, 960))]
        flash = SimpleNamespace(layout=2, win_payload=80, process_sequence=body)
        pipe = SimpleNamespace(v89=True, fe=fe, parser=parser, dis=None, xx6=None, yy6=None,
                               body_cache=None, body_engine_name="flashvsr4x", face_engine_name="hypir512",
                               fvsr4x=flash, hypir=hypir, svfr=None, has_rec=True, has_lmk68=True,
                               bidir=False, id_rows=[], ref_1987_bank={}, ort_providers={}, lut_5d=None)
        with patch.object(v, "fuse_5f_strict_fb", side_effect=lambda *a, **kw: sample), \
             patch.object(rt, "finish_frame", side_effect=lambda frame, *args: frame), \
             patch.object(torch.cuda, "is_available", return_value=False):
            images, _ = v.V80MegaCookPipeline.process_chunk(pipe, raw, set(), 6640, 6640)
        self.assertEqual(seen, [(17, 17)])
        self.assertEqual(len(images), 1)
        self.assertEqual([r[0] for r in pipe.id_rows], [6640])

    def test_post_lut_and_grain(self):
        ramp = torch.linspace(0, 1, 4)
        lut = torch.stack(torch.meshgrid(ramp, ramp, ramp, indexing="ij")).flip(0)[None]
        frame = np.full((96, 128, 3), (43, 127, 190), np.uint8)
        for w in (0, 1):
            out = rt.finish_frame(frame, frame, w, np.zeros((96, 128), np.float32), 7800, lut)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.shape, frame.shape)
            np.testing.assert_allclose(out.mean((0, 1)), frame.mean((0, 1)), atol=0.25)


if __name__ == "__main__":
    unittest.main()
