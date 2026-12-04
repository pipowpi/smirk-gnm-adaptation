"""Unit tests for GNMEncoder training loss functions."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
    from smirk_gnm.losses import (
        default_landmark_weights,
        gnm_parameter_prior,
        landmark_reprojection_mse,
        masked_gradient_l1_loss,
        masked_l1_loss,
    )
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, 'Requires torch (run in project-env or server SMIRK env)')
class TestLossHelpers(unittest.TestCase):
    def test_masked_l1_ignores_unmasked_region_and_propagates_grad(self) -> None:
        pred = torch.zeros((1, 3, 4, 4), requires_grad=True)
        target = torch.ones((1, 3, 4, 4))
        mask = torch.zeros((1, 1, 4, 4))
        mask[:, :, :2, :2] = 1.0

        loss = masked_l1_loss(pred, target, mask)
        self.assertAlmostEqual(float(loss.item()), 1.0, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(float(pred.grad[:, :, 2:, 2:].abs().sum().item()), 0.0)

    def test_masked_gradient_l1_zero_for_constant_offset(self) -> None:
        base = torch.linspace(0.0, 1.0, 16).reshape(1, 1, 4, 4).repeat(1, 3, 1, 1)
        pred = (base + 0.25).detach().requires_grad_(True)
        loss = masked_gradient_l1_loss(pred, base)
        self.assertAlmostEqual(float(loss.item()), 0.0, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_landmark_reprojection_mse_and_weights(self) -> None:
        weights = default_landmark_weights(68, torch.device('cpu'))
        self.assertEqual(tuple(weights.shape), (68,))
        self.assertAlmostEqual(float(weights[0].item()), 0.25, places=6)
        self.assertAlmostEqual(float(weights[50].item()), 2.0, places=6)

        pred = torch.zeros((2, 68, 2), requires_grad=True)
        target = torch.ones((2, 68, 2))
        loss = landmark_reprojection_mse(pred, target, weights)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_gnm_parameter_prior_penalizes_only_head_joint(self) -> None:
        ident = torch.ones((1, 10), requires_grad=True)
        expr = torch.ones((1, 10), requires_grad=True)
        rot = torch.ones((1, 4, 3), requires_grad=True)
        loss = gnm_parameter_prior(ident, expr, rot, head_joint=1)
        loss.backward()
        self.assertEqual(float(rot.grad[:, 0].abs().sum().item()), 0.0)
        self.assertGreater(float(rot.grad[:, 1].abs().sum().item()), 0.0)


if __name__ == '__main__':
    unittest.main()
