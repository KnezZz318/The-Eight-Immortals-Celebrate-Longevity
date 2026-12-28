"""CPU tests for pan-aware tracking, without importing the CUDA model stack."""
import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


ENGINE = (Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" / "画面_Zerg竞赛"
          / "cinema_sota" / "v70_video_cinema_sota.py")


def load_tracker():
    tree = ast.parse(ENGINE.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and (node.name.startswith("_v89_")
                      or node.name in {"build_continuous_face_tracks", "fuse_5f_strict_fb"})]
    env = dict(np=np, cv2=cv2, gaussian_filter1d=gaussian_filter1d)
    exec(compile(ast.Module(functions, []), str(ENGINE), "exec"), env)
    return env["build_continuous_face_tracks"], env["_v89_pan_shift"], env["fuse_5f_strict_fb"]


track, pan_shift, fuse = load_tracker()


def face(x, width=32, score=0.9):
    return dict(score=score, bbox=[x - width / 2, 64, x + width / 2, 96],
                kps=np.array([[x, 80]] * 5, dtype=np.float32))


def run_tracker(frames, detections, **kwargs):
    detector = Mock()
    detector.detect.side_effect = detections
    return track(detector, frames, **kwargs)[0]


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(89)
        gray = self.rng.integers(0, 192, (456, 608), dtype=np.uint8)
        self.frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def test_pan_with_brief_occlusion_stays_aligned_through_smoothing(self):
        # 48 px over the detection gap exceeds the 36 px uncorrected matching radius.
        offsets = np.arange(7) * 16
        frames = [np.roll(self.frame, dx, axis=1) for dx in offsets]
        detections = [[] if t in (2, 3) else [face(80 + dx)] for t, dx in enumerate(offsets)]
        self.assertEqual(len(run_tracker(frames, detections)), 5)
        result = run_tracker(frames, detections, v89=True)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0]["kps_608"][:, 0, 0], 80 + offsets, atol=0.1)
        np.testing.assert_allclose(result[0]["bboxes"][:, 0], 64 + offsets, atol=0.1)

    def test_subpixel_pan_and_local_motion(self):
        g = cv2.GaussianBlur(self.frame[:, :, 0], (0, 0), 1.1)
        panned = cv2.warpAffine(g, np.float32([[1, 0, 3.5], [0, 1, -1.5]]), (608, 456))
        shift = pan_shift(g, panned, cv2.absdiff(g, panned).mean())
        self.assertIsNotNone(shift)
        self.assertFalse(all(float(v).is_integer() for v in shift))
        np.testing.assert_allclose(shift, (3.5, -1.5), atol=0.65)
        partial = np.roll(self.frame[:, :, 0], 8, axis=1)
        partial[:, 304:] = self.frame[:, 304:, 0]
        base = self.frame[:, :, 0]
        self.assertIsNone(pan_shift(base, partial, cv2.absdiff(base, partial).mean()))
        zoom = cv2.warpAffine(base, cv2.getRotationMatrix2D((304, 228), 0, 1.14), (608, 456))
        self.assertIsNone(pan_shift(base, zoom, cv2.absdiff(base, zoom).mean()))

    def test_hard_cuts_reset_even_with_a_correlated_background(self):
        shifted = np.roll(self.frame, -8, axis=1)
        for other in (self.rng.permutation(self.frame), shifted + 48):
            result = run_tracker([self.frame, other], [[face(100)], [face(92)]], v89=True)
            self.assertEqual(len(result), 2)

    def test_partial_pan_can_preserve_tracks_without_shifting_static_faces(self):
        # The left actor moves, but the right actor stays at the same location.
        mixed = np.roll(self.frame, 8, axis=1)
        mixed[:, 380:] = self.frame[:, 380:]
        g, after = self.frame[:, :, 0], mixed[:, :, 0]
        mad = cv2.absdiff(g, after).mean()
        self.assertGreater(mad, 20)
        self.assertIsNone(pan_shift(g, after, mad))
        result = run_tracker([self.frame, mixed], [[face(500)], [face(500)]], v89=True)
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0]["kps_608"][:, 0, 0], [500, 500])

    def test_neighboring_faces_cannot_share_a_new_track(self):
        dets = [[face(90), face(120)], [face(120), face(90)]]
        result = run_tracker([self.frame] * 2, dets, v89=True)
        self.assertEqual(len(result), 2)
        for tr, x in zip(result, (90, 120)):
            np.testing.assert_array_equal(tr["kps_608"][:, 0, 0], [x, x])

    def test_long_gap_and_wide_frame_end_a_track(self):
        for gap in ([[], [], [], []], [[face(80 + i * 40, 18) for i in range(6)]]):
            dets = [[face(80)], *gap, [face(80)]]
            result = run_tracker([self.frame] * len(dets), dets, v89=True)
            self.assertEqual(len(result), 2)
            self.assertTrue(all(tr["start"] == tr["end"] for tr in result))

    def test_global_matching_avoids_stealing_the_only_eligible_neighbor(self):
        dets = [[face(100), face(130)], [face(116), face(146)]]
        result = run_tracker([self.frame] * 2, dets, v89=True)
        self.assertEqual(len(result), 2)
        for tr, x in zip(result, (100, 130)):
            np.testing.assert_array_equal(tr["kps_608"][:, 0, 0], [x, x + 16])
        too_wide = [[face(100)], [face(100, 50)]]
        self.assertEqual(len(run_tracker([self.frame] * 2, too_wide, v89=True)), 2)

    def test_confidence_dip_and_three_missing_frames(self):
        # Low-confidence detections may continue an established face, never start one.
        dets = [[face(60, score=0.39)], [face(80, 22, 0.40)], [face(90, 22, 0.25)],
                [], [], [], [face(110, 22, 0.39)], [face(120, 22, 0.24)]]
        det = Mock()
        det.detect.side_effect = dets
        tracks, _, visible = track(det, [self.frame] * len(dets), min_fw_608=22, v89=True)
        self.assertEqual([len(d) for d in visible], [0, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual([(tr["start"], tr["end"]) for tr in tracks], [(1, 6)])
        np.testing.assert_allclose(tracks[0]["bboxes"][:, 0], [69, 79, 84, 89, 94, 99])

    def test_cool_curtain_and_isolated_weak_hand_detection(self):
        frame = self.frame.copy()
        frame[:, :300] = (95, 190, 0)
        dets = [[face(80, score=0.96), face(360, score=0.64), face(450, score=0.65)]]
        result = run_tracker([frame], dets, v89=True)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["bboxes"][0, 0], 434)
        legacy = run_tracker([frame], dets)
        self.assertEqual(len(legacy), 3)
        self.assertNotIn("bboxes", legacy[0])

    def test_weak_or_cold_extras_do_not_force_a_wide_cut(self):
        frame = self.frame.copy()
        frame[:, :100] = (100, 180, 0)
        dets = [face(60, 18), face(120, 18, 0.38)] + [face(180 + 50 * i, 18) for i in range(5)]
        det = Mock()
        det.detect.return_value = dets
        _, flags, visible = track(det, [frame], min_fw_608=22, v89=True)
        self.assertEqual(flags, [False])
        self.assertEqual(len(visible[0]), 5)


class FlowTests(unittest.TestCase):
    def test_reuse_both_directions_then_expire_old_frames(self):
        dis = Mock()
        dis.calc.return_value = np.zeros((456, 608, 2), dtype=np.float32)
        xx, yy = np.meshgrid(np.arange(608, dtype=np.float32), np.arange(456, dtype=np.float32))
        frames = [np.full((456, 608, 3), v, np.uint8) for v in range(7)]
        cache = {}
        for i, n in enumerate((8, 14, 18)):
            window = frames[i:i + 5]
            out = fuse(dis, xx, yy, window, flow_cache=cache)
            self.assertEqual(dis.calc.call_count, n)
            live = {id(im) for im in window}
            self.assertTrue(all(set(k) <= live for k in cache))
            self.assertTrue(np.array_equal(out, window[2]))
        window = [frames[0], frames[0] + 24, frames[0], frames[0] + 37, frames[0] + 48]
        dis.reset_mock()
        fuse(dis, xx, yy, window)
        self.assertEqual(dis.calc.call_count, 2)
        dis.reset_mock()
        fuse(dis, xx, yy, window, flow_cache={})
        self.assertEqual(dis.calc.call_count, 4)


if __name__ == "__main__":
    unittest.main()
