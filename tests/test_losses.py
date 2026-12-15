"""Unit tests for GNMEncoder training loss functions."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import torch
    from smirk_gnm.losses import (
        brow_detail_loss,
        build_midface_roi_mask_batch,
        build_mouth_roi_mask_batch,
        build_uniform_laplacian_edges,
        compute_spectral_expression_weights,
        contact_geometry_loss,
        default_landmark_weights,
        gnm_parameter_prior,
        landmark_reprojection_mse,
        lip_and_eye_detail_loss,
        masked_gradient_l1_loss,
        masked_l1_loss,
        mesh_laplacian_delta_loss,
        nose_mouth_scrunch_loss,
        silhouette_overshoot_loss,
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
        self.assertAlmostEqual(float(weights[0].item()), 0.75, places=6)
        self.assertAlmostEqual(float(weights[50].item()), 2.5, places=6)

        pred = torch.zeros((2, 68, 2), requires_grad=True)
        target = torch.ones((2, 68, 2))
        loss = landmark_reprojection_mse(pred, target, weights)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_lip_and_eye_detail_loss_and_mouth_roi(self) -> None:
        target = torch.zeros((2, 68, 2))
        target[:, 48:68, 1] = 0.2
        pred = (target + 0.05 * torch.randn_like(target)).detach().requires_grad_(True)
        loss = lip_and_eye_detail_loss(pred, target)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

        roi = build_mouth_roi_mask_batch(target, image_size=224)
        self.assertEqual(tuple(roi.shape), (2, 1, 224, 224))
        self.assertGreater(float(roi.sum().item()), 0.0)
        mid_roi = build_midface_roi_mask_batch(target, image_size=224)
        self.assertEqual(tuple(mid_roi.shape), (2, 1, 224, 224))
        self.assertGreaterEqual(float(mid_roi.sum().item()), float(roi.sum().item()))

    def test_silhouette_overshoot_loss_only_penalizes_outside_target(self) -> None:
        pred = torch.ones((1, 3, 4, 4), requires_grad=True)
        target_mask = torch.zeros((1, 1, 4, 4))
        target_mask[:, :, :2, :2] = 1.0
        loss = silhouette_overshoot_loss(pred, target_mask)
        self.assertAlmostEqual(float(loss.item()), 0.75, places=6)
        loss.backward()
        self.assertEqual(float(pred.grad[:, :, :2, :2].abs().sum().item()), 0.0)
        self.assertGreater(float(pred.grad[:, :, 2:, 2:].abs().sum().item()), 0.0)

    def test_gnm_parameter_prior_penalizes_only_head_joint(self) -> None:
        ident = torch.ones((1, 10), requires_grad=True)
        expr = torch.ones((1, 10), requires_grad=True)
        rot = torch.ones((1, 4, 3), requires_grad=True)
        loss = gnm_parameter_prior(ident, expr, rot, head_joint=1)
        loss.backward()
        self.assertEqual(float(rot.grad[:, 0].abs().sum().item()), 0.0)
        self.assertGreater(float(rot.grad[:, 1].abs().sum().item()), 0.0)

    def test_brow_detail_loss_is_shift_invariant_and_detects_furrow(self) -> None:
        target = torch.zeros((2, 68, 2))
        target[:, 17:27, 0] = torch.linspace(-0.4, 0.4, 10)
        shifted = target.clone()
        shifted[:, 17:27, 1] += 0.15
        self.assertAlmostEqual(float(brow_detail_loss(shifted, target).item()), 0.0, places=6)

        furrowed = target.clone().detach().requires_grad_(True)
        with torch.no_grad():
            furrowed[:, 21, 0] += 0.05
            furrowed[:, 22, 0] -= 0.05
        loss = brow_detail_loss(furrowed, target)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(furrowed.grad).all())

    def test_nose_mouth_scrunch_loss_is_shift_invariant_and_detects_scrunch(self) -> None:
        target = torch.zeros((2, 68, 2))
        target[:, [30, 31, 32, 33, 34, 35], 1] = 0.0
        target[:, [48, 50, 51, 52, 54], 1] = 0.25
        target[:, 31, 0] = -0.1
        target[:, 35, 0] = 0.1
        shifted = target + torch.tensor([0.12, -0.08])
        self.assertAlmostEqual(float(nose_mouth_scrunch_loss(shifted, target).item()), 0.0, places=6)

        scrunched = target.clone().detach().requires_grad_(True)
        with torch.no_grad():
            scrunched[:, [50, 51, 52], 1] -= 0.06
        loss = nose_mouth_scrunch_loss(scrunched, target)
        self.assertGreater(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(scrunched.grad).all())

    def test_mesh_laplacian_delta_loss_invariance_and_spike_penalty(self) -> None:
        # 5-vertex wheel: center 0 surrounded by 1, 2, 3, 4 (4 triangles).
        faces = torch.tensor([[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]], dtype=torch.long)
        src, dst, inv_deg = build_uniform_laplacian_edges(faces, num_vertices=5)
        self.assertAlmostEqual(float(inv_deg[0].item()), 0.25, places=6)
        self.assertAlmostEqual(float(inv_deg[1].item()), 1.0 / 3.0, places=6)

        # Constant translation has zero discrete Laplacian everywhere.
        const_delta = torch.full((2, 5, 3), 0.75)
        self.assertAlmostEqual(
            float(mesh_laplacian_delta_loss(const_delta, src, dst, inv_deg, scale=2.0).item()),
            0.0,
            places=6,
        )

        # Single-vertex spike incurs strong positive loss, finite grads, and exact scale invariance.
        spike = torch.zeros((2, 5, 3), requires_grad=True)
        with torch.no_grad():
            spike[:, 0, 2] = 0.1
        loss_s1 = mesh_laplacian_delta_loss(spike, src, dst, inv_deg, scale=1.0)
        loss_s2 = mesh_laplacian_delta_loss(spike * 3.0, src, dst, inv_deg, scale=3.0)
        self.assertGreater(float(loss_s1.item()), 0.0)
        self.assertAlmostEqual(float(loss_s1.item()), float(loss_s2.item()), places=6)
        loss_s1.backward()
        self.assertTrue(torch.isfinite(spike.grad).all())
        self.assertGreater(float(spike.grad[:, 0, 2].abs().sum().item()), 0.0)

    def test_contact_geometry_loss_zero_at_neutral_and_penalizes_y_inversion_and_z_shear(self) -> None:
        neutral = torch.zeros((2, 68, 3))
        neutral[:, [37, 38, 43, 44, 61, 62, 63], 1] = 0.05
        neutral[:, [37, 38, 43, 44, 61, 62, 63], 2] = 0.01
        self.assertAlmostEqual(float(contact_geometry_loss(neutral, neutral, scale=1.0).item()), 0.0, places=6)

        # Closed lips with Z-shear incur Z-alignment penalty without pushing Y open.
        z_shear = neutral.clone()
        z_shear[:, [61, 62, 63], 1] = 0.002
        z_shear[:, [61, 62, 63], 2] = 0.03
        z_shear = z_shear.detach().requires_grad_(True)
        loss_z = contact_geometry_loss(z_shear, neutral, scale=1.0)
        self.assertGreater(float(loss_z.item()), 0.0)
        loss_z.backward()
        self.assertEqual(float(z_shear.grad[:, [61, 62, 63], 1].abs().sum().item()), 0.0)
        self.assertGreater(float(z_shear.grad[:, [61, 62, 63], 2].abs().sum().item()), 0.0)

        # Inverted Y (upper below lower) incurs Y non-penetration gradient.
        inv_y = neutral.clone()
        inv_y[:, [61, 62, 63], 1] = -0.02
        inv_y = inv_y.detach().requires_grad_(True)
        loss_y = contact_geometry_loss(inv_y, neutral, scale=1.0)
        self.assertGreater(float(loss_y.item()), 0.0)
        loss_y.backward()
        self.assertGreater(float(inv_y.grad[:, [61, 62, 63], 1].abs().sum().item()), 0.0)

    def test_spectral_expression_weights_penalize_high_frequency_modes_more_than_smooth_modes(self) -> None:
        faces = torch.tensor([[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]], dtype=torch.long)
        src, dst, inv_deg = build_uniform_laplacian_edges(faces, num_vertices=5)

        # Mode 0: smooth global shift; Mode 1: high-frequency center spike; Mode 2: inactive zero mode.
        basis = torch.zeros((3, 5, 3))
        basis[0, :, 1] = torch.tensor([1.0, 0.9, 0.9, 0.9, 0.9])
        basis[1, 0, 2] = 1.0
        weights = compute_spectral_expression_weights(basis, src, dst, inv_deg, power=1.5)
        self.assertEqual(tuple(weights.shape), (3,))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertLess(float(weights[0].item()), float(weights[1].item()))
        self.assertAlmostEqual(float(weights[2].item()), 1.0, places=6)

        expr = torch.ones((2, 3), requires_grad=True)
        ident = torch.zeros((2, 4))
        rot = torch.zeros((2, 4, 3))
        loss = gnm_parameter_prior(ident, expr, rot, head_joint=1, expression_dim_weights=weights)
        loss.backward()
        self.assertGreater(float(expr.grad[:, 1].abs().mean()), float(expr.grad[:, 0].abs().mean()))


if __name__ == '__main__':
    unittest.main()
