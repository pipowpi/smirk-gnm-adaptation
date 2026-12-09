"""Unit tests for GNM vertex pixel transfer and expression template bank filtering."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TORCH_AVAILABLE = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(TORCH_AVAILABLE, 'PyTorch not installed in stdlib test environment')
class TestPixelTransferAndTemplateBank(unittest.TestCase):
    """Verify SMIRK-style GNM vertex pixel transfer and template bank selection."""

    def test_transfer_sparse_face_pixels_warps_color_to_target_vertex(self) -> None:
        import torch
        from smirk_gnm.dataset import transfer_sparse_face_pixels

        height, width = 16, 16
        images = torch.zeros((1, 3, height, width), dtype=torch.float32)
        # Place a distinct bright red patch centered around pixel (x=4, y=4) -> NDC (-0.5, -0.5).
        images[:, 0, 3:6, 3:6] = 1.0

        # Single vertex moving from NDC (-0.5, -0.5) to NDC (+0.5, +0.5) -> pixel (12, 12).
        src_verts = torch.tensor([[[-0.5, -0.5, 0.0]]], dtype=torch.float32)
        dst_verts = torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float32)
        target_mask = torch.ones((1, 1, height, width), dtype=torch.float32)

        transferred = transfer_sparse_face_pixels(
            images, src_verts, dst_verts, target_mask, num_points=1, deterministic_seed=42
        )
        self.assertGreater(float(transferred[0, 0, 12, 12]), 0.9)
        self.assertEqual(float(transferred[0, 0, 4, 4]), 0.0)

        # Masking out target pixel (12, 12) must zero out the transferred hint.
        target_mask[:, :, 12, 12] = 0.0
        masked_out = transfer_sparse_face_pixels(
            images, src_verts, dst_verts, target_mask, num_points=1, deterministic_seed=42
        )
        self.assertEqual(float(masked_out.abs().sum()), 0.0)

    def test_transfer_sparse_face_pixels_is_deterministic_with_seed(self) -> None:
        import torch
        from smirk_gnm.dataset import transfer_sparse_face_pixels

        images = torch.rand((2, 3, 32, 32))
        src_verts = torch.rand((2, 64, 3)) * 1.6 - 0.8
        dst_verts = torch.rand((2, 64, 3)) * 1.6 - 0.8
        mask = torch.ones((2, 1, 32, 32))

        out_a = transfer_sparse_face_pixels(images, src_verts, dst_verts, mask, num_points=20, deterministic_seed=7)
        out_b = transfer_sparse_face_pixels(images, src_verts, dst_verts, mask, num_points=20, deterministic_seed=7)
        self.assertTrue(torch.equal(out_a, out_b))

    def test_select_expressive_templates_prefers_highest_norms(self) -> None:
        import torch
        from scripts.build_expression_bank import select_expressive_templates

        expr = torch.zeros((10, 4), dtype=torch.float32)
        for idx in range(10):
            expr[idx, 0] = float(idx)
        selected = select_expressive_templates(expr, top_fraction=0.5, max_templates=3, seed=42)
        self.assertEqual(tuple(selected.shape), (3, 4))
        # Top 50% of 0..9 are norms 5..9; all selected templates must come from >= 5.
        self.assertGreaterEqual(float(selected.norm(dim=-1).min()), 5.0)


if __name__ == '__main__':
    unittest.main()
