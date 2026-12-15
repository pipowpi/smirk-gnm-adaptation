"""Unit tests for the native MediaPipe-to-GNM barycentric landmark regressor."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
    from smirk_gnm.mediapipe_regressor import BarycentricLandmarkRegressor

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, 'Requires torch (run in project-env or server SMIRK env)')
class TestBarycentricLandmarkRegressor(unittest.TestCase):
    def test_forward_gradients_and_npz_roundtrip(self) -> None:
        verts = torch.tensor(
            [[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]],
            dtype=torch.float32,
            requires_grad=True,
        )
        v_idx = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        bary = torch.tensor([[0.5, 0.25, 0.25], [0.0, 0.5, 0.5]], dtype=torch.float32)
        valid = torch.tensor([True, False], dtype=torch.bool)

        reg = BarycentricLandmarkRegressor(v_idx, bary, valid)
        out = reg(verts)
        self.assertEqual(tuple(out.shape), (1, 2, 3))
        self.assertTrue(torch.allclose(out[0, 0], torch.tensor([0.25, 0.25, 0.0])))
        self.assertTrue(torch.allclose(out[0, 1], torch.tensor([0.0, 0.5, 0.5])))
        out.sum().backward()
        self.assertTrue(torch.isfinite(verts.grad).all())
        self.assertGreater(float(verts.grad.abs().sum().item()), 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / 'reg.npz'
            reg.save_npz(npz_path)
            loaded = BarycentricLandmarkRegressor.from_npz(npz_path)
            self.assertTrue(torch.equal(loaded.vertex_indices, v_idx))
            self.assertTrue(torch.allclose(loaded.bary_coords, bary))
            self.assertTrue(torch.equal(loaded.valid_mask, valid))


if __name__ == '__main__':
    unittest.main()
