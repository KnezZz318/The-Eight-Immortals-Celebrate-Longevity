"""Exercise Spandrel's real DAT attention path on CPU without checkpoints."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from spandrel.architectures.DAT.__arch.DAT import Adaptive_Spatial_Attention

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Gemini_校勘与画面" /
                       "画面_Zerg竞赛" / "cinema_sota"))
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


if __name__ == "__main__":
    unittest.main()
