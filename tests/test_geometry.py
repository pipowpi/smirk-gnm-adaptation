"""Unit tests for pure geometry helpers (contact targets, Umeyama, normals, SO(3))."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import numpy as np
    import torch
    from smirk_gnm.geometry import (
        compute_vertex_normals,
        contact_targets,
        error_stats,
        similarity,
        so3_exp,
    )
    _HAS_TORCH_NUMPY = True
except ImportError:
    _HAS_TORCH_NUMPY = False


@unittest.skipUnless(_HAS_TORCH_NUMPY, 'Requires numpy and torch (run in project-env)')
class TestGeometryHelpers(unittest.TestCase):
    def test_contact_targets_clamps_inverted_gaps_and_is_idempotent(self) -> None:
        lm = np.zeros((68, 3), dtype=np.float32)
        # Inverted inner-lip gap on (62, 66): upper Y < lower Y
        lm[62] = [0.01, -0.02, 0.05]
        lm[66] = [0.01, 0.00, 0.05]
        # Valid open gap on (61, 67): upper Y > lower Y
        lm[61] = [-0.01, 0.02, 0.05]
        lm[67] = [-0.01, 0.00, 0.05]

        adjusted, changes = contact_targets(lm)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]['upper'], 62)
        self.assertAlmostEqual(float(adjusted[62, 1]), -0.01, places=6)
        self.assertAlmostEqual(float(adjusted[66, 1]), -0.01, places=6)
        # Open gap and X/Z coordinates remain untouched
        np.testing.assert_allclose(adjusted[61], lm[61])
        np.testing.assert_allclose(adjusted[67], lm[67])
        # Second pass is a no-op (idempotent)
        adjusted2, changes2 = contact_targets(adjusted)
        self.assertEqual(changes2, [])
        np.testing.assert_allclose(adjusted2, adjusted)

    def test_similarity_recovers_exact_transform(self) -> None:
        rng = np.random.default_rng(7)
        src = rng.normal(size=(20, 3))
        angle = 0.45
        rot_true = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        scale_true = 1.35
        trans_true = np.array([0.2, -0.1, 0.5])
        dst = scale_true * (src @ rot_true.T) + trans_true

        s, r, t = similarity(src, dst, scaling=True)
        self.assertAlmostEqual(s, scale_true, places=6)
        np.testing.assert_allclose(r, rot_true, atol=1e-6)
        np.testing.assert_allclose(t, trans_true, atol=1e-6)

    def test_so3_exp_orthogonality_and_zero_gradient(self) -> None:
        w = torch.zeros(3, requires_grad=True)
        r = so3_exp(w)
        torch.testing.assert_close(r, torch.eye(3), atol=1e-6, rtol=0)
        (r * torch.arange(9, dtype=torch.float32).reshape(3, 3)).sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all())

        w2 = torch.tensor([0.2, -0.3, 0.15])
        r2 = so3_exp(w2)
        torch.testing.assert_close(r2 @ r2.T, torch.eye(3), atol=1e-6, rtol=0)
        self.assertAlmostEqual(float(torch.linalg.det(r2)), 1.0, places=5)

    def test_compute_vertex_normals_unit_length_and_grad(self) -> None:
        verts = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], requires_grad=True)
        faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
        normals = compute_vertex_normals(verts, faces)
        expected = torch.tensor([[0.0, 0.0, 1.0]] * 3)
        torch.testing.assert_close(normals, expected, atol=1e-6, rtol=0)
        normals.sum().backward()
        self.assertTrue(torch.isfinite(verts.grad).all())

    def test_error_stats_keys_and_values(self) -> None:
        deltas = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
        res = error_stats(deltas)
        self.assertAlmostEqual(res['mean'], 2.5, places=6)
        self.assertAlmostEqual(res['max'], 5.0, places=6)


if __name__ == '__main__':
    unittest.main()
