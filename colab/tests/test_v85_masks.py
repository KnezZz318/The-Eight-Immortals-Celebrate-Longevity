"""CPU regression tests for V8.5 face masks. Only NumPy and OpenCV are needed."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" /
                       "画面_Zerg竞赛" / "cinema_sota"))
from v85_masks import face_mask
from v89_quality import face_gain


SCALE = 1280.0 / 608.0


def full_frame_mask(xx, yy, dets, scale, *, tiny=False):
    """Original full-frame computation before cropping individual ellipses."""
    result = np.zeros((960, 1280), dtype=np.float32)
    for d in dets:
        if not tiny or d["bbox"][2] - d["bbox"][0] < 26.0:
            x1, y1, x2, y2 = [float(v) * scale for v in d["bbox"]]
            cx, cy = 0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1)
            if tiny:
                rx, ry = max((x2 - x1) * 0.75, 16.0), max((y2 - y1) * 0.85, 20.0)
            else:
                rx, ry = max((x2 - x1) * 0.78, 18.0), max((y2 - y1) * 0.88, 22.0)
            dist = np.hypot((xx - cx) / rx, (yy - cy) / ry)
            alpha = cv2.GaussianBlur(np.clip((1.22 - dist) / 0.32, 0.0, 1.0), (0, 0), 3.0)
            result = np.maximum(result, alpha)
    return result


def detection(x, y, w, h, score=0.9):
    return {"bbox": np.array([x, y, x + w, y + h], dtype=np.float32), "score": score}


class FaceMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yy, cls.xx = np.mgrid[:960, :1280].astype(np.float32)

    def check_masks(self, dets):
        for tiny in (False, True):
            with self.subTest(tiny=tiny):
                expected = full_frame_mask(self.xx, self.yy, dets, SCALE, tiny=tiny)
                actual = face_mask(self.xx, self.yy, dets, SCALE, tiny=tiny)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, expected)

    def test_empty_and_tiny_thresholds(self):
        self.check_masks([])
        self.check_masks([detection(66, 85, 26, 44, 0.40), detection(280, 16, 26, 47, 0.39),
                          detection(400, 280, 25.99, 28), detection(300, 400, 1, 2)])

    def test_v89_tiny_mask_uses_size_even_with_low_score(self):
        default = face_mask(self.xx, self.yy, [detection(72, 65, 60, 55, 0.37)], SCALE, tiny=True)
        self.assertEqual(float(default.max()), 0)
        for width in (19, 22, 24, 28, 30, 32, 60, 147):
            mask = face_mask(self.xx, self.yy, [detection(72, 65, width, 55, 0.37)],
                             SCALE, tiny=True, face_gain=face_gain)
            self.assertAlmostEqual(float(mask.max()), float(1 - face_gain(width)), places=5)

    def test_edges_and_offscreen(self):
        self.check_masks([detection(x, y, 18.6, 30.7) for x in (-9.2, 600.8, 700.0)
                          for y in (-16.6, 440.2)] + [detection(-90, 104, 2, 2)])

    def test_overlap_and_closeup(self):
        self.check_masks([detection(220.4, 78.2, 198, 272, 0.25),
                          detection(360, 100, 82.5, 110), detection(370.5, 104, 20, 30)])

    def test_wide_cast(self):
        self.check_masks([detection(32 + 45.25 * i, 128 + 21.3 * (i % 3), 18 + i, 30.1 + i)
                          for i in range(12)])


if __name__ == "__main__":
    unittest.main()
