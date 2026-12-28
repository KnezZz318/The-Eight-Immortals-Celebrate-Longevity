"""Exercise Spandrel's real DAT attention and the V8.9 tile layout on CPU."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from spandrel.architectures.DAT.__arch.DAT import Adaptive_Spatial_Attention

SOTA = Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" / "画面_Zerg竞赛" / "cinema_sota"
sys.path.insert(0, str(SOTA))
from v85_dat import dat_mask_cache


def layer(shift=(2, 4)):
    return Adaptive_Spatial_Attention(dim=64, num_heads=4, reso=8,
                                      split_size=(4, 8), shift_size=shift, b_idx=2)


class DatMaskTest(unittest.TestCase):
    @torch.no_grad()
    def test_cross_layer_reuse_matches_real_forward(self):
        desc = SimpleNamespace(model=torch.nn.ModuleList([layer(), layer()]).eval())
        x = torch.randn(1, 16 * 16, 64)
        expected = [block(x, 16, 16) for block in desc.model]
        with dat_mask_cache(desc) as stats:
            for block, reference in zip(desc.model, expected):
                self.assertTrue(torch.equal(reference, block(x, 16, 16)))
            self.assertEqual(stats, {"builds": 1, "hits": 1})
        for block in desc.model:
            self.assertNotIn("calculate_mask", vars(block))

    def test_key_change_and_exception_cleanup(self):
        a, b = layer(), layer((1, 3))
        desc = SimpleNamespace(model=torch.nn.ModuleList([a, b]).eval())
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with dat_mask_cache(desc) as stats:
                a.calculate_mask(16, 16, torch.float32)
                b.calculate_mask(16, 16, torch.float32)
                b.calculate_mask(16, 24, torch.float32)
                pair = b.calculate_mask(16, 24, torch.bfloat16)
                self.assertEqual(pair[0].dtype, torch.bfloat16)
                self.assertEqual(stats, {"builds": 4, "hits": 0})
                raise RuntimeError("interrupted")
        for block in desc.model:
            self.assertNotIn("calculate_mask", vars(block))

    def test_no_model_no_cache(self):
        with dat_mask_cache(None) as stats:
            self.assertEqual(stats, {"builds": 0, "hits": 0})

    def test_four_geometries_evict_least_recently_used(self):
        a = layer()
        with dat_mask_cache(SimpleNamespace(model=a.eval())) as stats:
            first = a.calculate_mask(16, 16)
            second = a.calculate_mask(16, 24)
            a.calculate_mask(16, 32)
            a.calculate_mask(16, 40)
            self.assertIs(first, a.calculate_mask(16, 16))
            a.calculate_mask(16, 48)
            self.assertIs(first, a.calculate_mask(16, 16))
            self.assertIsNot(second, a.calculate_mask(16, 24))
            self.assertEqual(stats, {"builds": 6, "hits": 2})


def cpu_dat(model):
    # Run the production tile compositor without GPU initialization or weights.
    path = SOTA / "v70_video_cinema_sota.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parts = [n for n in tree.body if getattr(n, "name", None) in
             {"_make_cosine_feather_2d", "DeterministicDATEngine"}]
    env = dict(torch=torch, np=np, Path=Path, F=F)
    exec(compile(ast.Module(parts, []), str(path), "exec"), env)
    engine = object.__new__(env["DeterministicDATEngine"])
    engine.feather = None
    engine.model = model
    return engine


class DatTilesTest(unittest.TestCase):
    def test_batch_fallback_keeps_identical_pixels_and_geometry(self):
        batches = []
        limit = 4

        @torch.inference_mode()
        def model(x):
            batches.append(len(x))
            self.assertEqual(tuple(x.shape[1:]), (3, 256, 320))
            if len(x) > limit:
                raise torch.cuda.OutOfMemoryError("simulated")
            return F.interpolate(x, scale_factor=4, mode="nearest")

        engine = cpu_dat(model)
        inp = F.pad(torch.rand(1, 3, 456, 608), (0, 0, 0, 24), mode="reflect")
        full = engine._tiles_v89(inp)
        self.assertEqual(batches, [4])
        torch.testing.assert_close(full, F.interpolate(inp, scale_factor=4, mode="nearest"))
        limit = 1
        batches.clear()
        self.assertTrue(torch.equal(full, engine._tiles_v89(inp)))
        self.assertEqual(batches, [4, 2, 1, 1, 1, 1])
        limit = 0
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            engine._tiles_v89(inp)


if __name__ == "__main__":
    unittest.main()
