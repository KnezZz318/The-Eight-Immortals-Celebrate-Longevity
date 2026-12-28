"""CPU checks for V8.9 frame processing, without production weights."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ENGINE = Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" / "画面_Zerg竞赛" / "cinema_sota"
sys.path.insert(0, str(ENGINE))
import v89_quality as quality


class QualityTest(unittest.TestCase):
    def test_close_first_only_calls_needed_path(self):
        for widths, expected in (([31.9, 42, 54, 39], False), ([85, 94, 110], True)):
            def render(lo, hi, close):
                self.assertEqual(close, expected)
                return list(range(lo, hi))
            self.assertEqual(quality.close_first_track(widths, render), list(range(len(widths))))

    def test_close_first_same_frame_dissolve(self):
        widths = np.arange(48, 100, dtype=np.float32)
        w = quality.close_weights(widths)
        np.testing.assert_allclose(w, quality.close_weights(widths[::-1])[::-1])
        self.assertTrue(np.all((np.diff(w) >= 0) & (np.diff(w) < 0.12)))
        def render(lo, hi, close):
            return [np.full((2, 2, 3), i + 100 * close, np.uint8) for i in range(lo, hi)]
        out = quality.close_first_track(widths, render)
        np.testing.assert_allclose([f[0,0,0] for f in out], np.arange(len(w)) + 100*w, atol=.51)
        self.assertAlmostEqual(w[27], .5)
        self.assertEqual(quality.close_weights([42, 42, 90, 42, 42]).max(), 0)

    def test_zoom_ramp_and_dropouts(self):
        def face(w):
            return [{"bbox": [2, 3, 2 + w, 80], "score": 0.7}]
        ws = quality.shot_weights([face(63), face(58), [], face(44), face(40),
                                   face(32), face(28), face(16), face(17)])
        np.testing.assert_array_equal(ws[:5], 0)
        self.assertTrue(np.all(np.diff(ws) >= 0))
        self.assertEqual(ws[-1], 1)
        r = [quality.transition(f) for f in range(6639, 6667)]
        self.assertEqual(r[1], 0)
        self.assertEqual(r[-2], 1)
        self.assertTrue(np.all(np.diff(r) >= 0))
        self.assertTrue(0 < r[18] < 1)
        self.assertAlmostEqual(quality.transition(6645, span=10), 0.5)
        gap = [face(39)] + [[]] * 8 + [face(42)]
        np.testing.assert_array_equal(quality.shot_weights(gap), 0)
        np.testing.assert_array_equal(quality.shot_weights([[]] * 80), 0)
        weak = {"bbox": [0, 0, 61, 70], "score": 0.37}
        np.testing.assert_array_equal(quality.shot_weights([face(17) + [weak]] * 9), 1)

    def test_no_gap_between_dat_and_hypir(self):
        widths = np.linspace(15.0, 50.0, 351)
        shots = [[{"bbox": [0, 0, w, 60], "score": 0.55}] for w in widths]
        dat = quality.dat_gain(quality.shot_weights(shots))
        self.assertGreater(np.min(dat + quality.face_gain(widths)), 0.70)
        np.testing.assert_array_equal(dat[widths <= 24], 1)
        np.testing.assert_array_equal(dat[widths >= 32], 0)

    def test_zoom_works_across_chunk_boundaries_in_both_directions(self):
        widths = np.linspace(46, 16, 160)
        for series in (widths, widths[::-1]):
            detections = [[{"bbox": [0, 0, w, 50], "score": 0.8}] for w in series]
            detections[79] = []
            whole = quality.shot_weights(detections)
            split = np.r_[quality.shot_weights(detections[:84])[:80],
                          quality.shot_weights(detections[76:])[4:]]
            np.testing.assert_array_equal(whole, split)
            self.assertLess(np.abs(np.diff(split)).max(), 0.05)
            self.assertLess(np.abs(np.diff(quality.dat_gain(split))).max(), 0.12)
            head = quality.face_gain(series)
            self.assertLess(np.abs(np.diff(head)).max(), 0.03)
            self.assertTrue((head[series <= 22] == 0).all())
            self.assertTrue((head[series >= 32] == 1).all())

    def test_tensor_wide_path_matches_opencv(self):
        import torch
        ref = np.full((96, 128, 3), (78, 199, 35), np.uint8)
        ref[:, :60] = (145, 92, 105)
        ai = ref.copy()
        ai[:, 60:68] = (124, 186, 93)
        mask = np.zeros(ai.shape[:2], dtype=np.float32)
        mask[30:50, 55:80] = 1
        def nchw(img):
            return torch.from_numpy(img).permute(2, 0, 1)[None].float()
        tensor = quality.preserve_structure_v3(nchw(ai), nchw(ref), 0.87,
                                               torch.from_numpy(mask)[None, None])
        expected = quality.preserve_structure_v3(ai, ref, 0.87, mask)
        self.assertLessEqual(float((tensor.round() - nchw(expected)).abs().max()), 1.0)

    def test_flat_field_and_source_intact(self):
        frame = np.full((108, 144, 3), (14, 109, 206), np.uint8)
        ref = frame.copy()
        for wide in (0, 1):
            np.testing.assert_array_equal(quality.preserve_structure_v3(frame, ref, wide), frame)
        np.testing.assert_array_equal(frame, ref)

    def test_reject_double_contour_preserve_matching_texture(self):
        src = np.full((96, 96, 3), 40, np.uint8)
        src[:, 48:] = 185
        sr = src.copy()
        sr[:, 61:66] = 85
        corrected = quality.preserve_structure_v3(sr, src, 1)
        self.assertGreater(corrected[:, 63].mean(), 150)
        grain = np.tile([15, -15], (96, 48)).astype(np.int16)
        sr = (src + grain[:, :, None]).astype(np.uint8)
        self.assertIs(quality.preserve_structure_v3(sr, src, 0), sr)

    def test_wide_veil_and_robe_texture(self):
        ref = np.full((170, 260, 3), (86, 186, 27), np.uint8)
        ref[:, :130] = (80, 80, 130)
        ai = ref.copy()
        ai[:, 130:140] = (128, 150, 107)
        ai[:, :130:2] += 13
        result = quality.preserve_structure_v3(ai, ref, 1)
        before = cv2.absdiff(ai, ref)[:, 130:140].mean()
        after = cv2.absdiff(result, ref)[:, 130:140].mean()
        self.assertLess(after, 0.30 * before)
        def texture(im):
            return cv2.Laplacian(im[:, 5:80], cv2.CV_32F).var()
        self.assertGreater(texture(result), 0.85 * texture(ai))
        mask = np.zeros(ref.shape[:2], dtype=np.float32)
        mask[30:110, 110:150] = 1
        guarded = quality.preserve_structure_v3(ai, ref, 1, mask)
        np.testing.assert_array_equal(guarded[mask == 1], ai[mask == 1])

    def test_damped_preconditioning_only_blurry_faces(self):
        ref = np.full((512, 512, 3), 150, np.uint8)
        cv2.line(ref, (180, 235), (227, 235), (50, 50, 50), 6)
        ref = cv2.GaussianBlur(ref, (0, 0), 4)
        ref[:80] = 250
        before = ref.copy()
        self.assertIs(quality.preprocess_face(ref, 55), ref)
        result = quality.preprocess_face(ref, 34)
        self.assertLess(int(result[235, 200, 0]), int(ref[235, 200, 0]))
        np.testing.assert_array_equal(ref, before)
        np.testing.assert_array_equal(result[:80], ref[:80])
        np.testing.assert_array_equal(result[300:], ref[300:])


FFHQ = np.array([[193, 240], [319, 240], [256, 314], [201, 371], [313, 371]], np.float32)


def landmarks(mar, left=48, right=48):
    p = np.zeros((68, 2), np.float32)
    for index, width, center in ((36, left, FFHQ[0]), (42, right, FFHQ[1])):
        shape = np.array([[-.5, 0], [-.25, -.15], [.25, -.15],
                          [.5, 0], [.25, .15], [-.25, .15]])
        p[index:index+6] = center + width * shape
    p[[30, 48, 54]] = FFHQ[2:]
    for upper, lower in ((51, 57), (62, 66)):
        p[upper] = [257, 371 - mar * 56]
        p[lower] = [257, 371 + mar * 56]
    return p


class FaceTests(unittest.TestCase):
    def test_open_mouth_collapse_and_invalid_mesh(self):
        a, b = landmarks(0.40), landmarks(0.12)
        self.assertAlmostEqual(quality.alignment_error(a, FFHQ), 0, places=4)
        self.assertEqual(quality.alignment_error(None, FFHQ), float("inf"))
        self.assertAlmostEqual(quality.expression_metrics(a, b, FFHQ, 75)[0], 0.28, places=5)
        self.assertAlmostEqual(quality.expression_metrics(a, b, FFHQ, 36)[0], 0.28 * 0.55, places=5)
        self.assertEqual(quality.expression_metrics(b, a, FFHQ, 36)[0], 0.0)
        bad = a.copy()
        bad[30] += [38, 0]
        for mismatch in (bad, landmarks(.28, left=36, right=59), landmarks(1.5), None):
            self.assertEqual(quality.expression_metrics(a, mismatch, FFHQ, 75), (0, 0, 0, 0))
            self.assertEqual(quality.expression_metrics(mismatch, b, FFHQ, 75), (0, 0, 0, 0))

    def test_shifted_inner_eyes_and_pale_eye_guard(self):
        anc = np.full((512, 512, 3), (102, 130, 180), np.uint8)
        moved = anc.copy()
        for x in (193, 319):
            cv2.ellipse(anc, (x, 240), (18, 9), 0, 0, 360, (44, 57, 66), -1)
            cv2.ellipse(moved, (x, 266), (18, 9), 0, 0, 360, (44, 57, 66), -1)
        _, corr = quality.fuse_face(moved, anc, 65, 0, 0, None)
        self.assertLess(corr, 0.70)
        exact, corr = quality.fuse_face(anc, anc, 65, 0, 0, landmarks(.2))
        np.testing.assert_array_equal(exact, anc)
        self.assertGreater(corr, 0.99)
        hallucination = anc.copy()
        hallucination[234:247, 182:205] = 220
        for mesh in (None, landmarks(.2)):
            guarded = quality._eye_guard(hallucination.copy(), anc, mesh)
            self.assertLess(int(guarded[240, 193, 0]), 129)
            np.testing.assert_array_equal(guarded[:, 254:], anc[:, 254:])

    def test_sleeve_exclusion_even_when_restoration_matches(self):
        frame = np.full((512, 512, 3), (90, 140, 184), np.uint8)
        frame[200:280, 100:180] = (105, 60, 44)
        frame[320:400, 290:410] = (230, 230, 230)
        frame[100:180, 300:380] = (230, 230, 230)
        guard = quality.occlusion_mask(frame, frame)
        self.assertEqual(guard.dtype, np.float32)
        self.assertLess(guard[240, 145], 0.01)
        self.assertLess(guard[350, 345], 0.01)
        self.assertGreater(guard[135, 345], 0.99)
        self.assertGreater(guard[300, 220], 0.99)

    def test_despill_wide_collar_preserves_neighbors_and_props(self):
        comp = np.full((380, 380, 3), (82, 185, 26), np.float32)
        alpha = np.zeros(comp.shape[:2], np.float32)
        alpha[80:300, 115:265] = 1
        comp[80:300, 115:265] = (90, 130, 190)
        comp[80:300, 98:115] = (107, 162, 105)
        for y, color in [(92, (42, 60, 66)), (113, (161, 162, 164)), (137, (88, 108, 175)),
                         (161, (118, 102, 80)), (183, (198, 200, 188)), (204, (42, 81, 121))]:
            comp[y:y+9, 100:110] = color
        original = comp.copy()
        quality.despill(comp, alpha, 210, (115, 80, 264, 299))
        self.assertLess(comp[242, 108, 2], 80)
        np.testing.assert_array_equal(comp[alpha == 1], original[alpha == 1])
        for y in (92, 113, 137, 161, 183, 204):
            np.testing.assert_array_equal(comp[y:y+9, 100:110], original[y:y+9, 100:110])
        np.testing.assert_array_equal(comp[280:], original[280:])


if __name__ == "__main__":
    unittest.main()
