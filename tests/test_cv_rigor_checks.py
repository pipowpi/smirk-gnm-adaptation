"""Unit tests for pure-CV rigor checks (multi-view grouping, rigid Procrustes, neutral mm dispersion)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

try:
    import numpy as np
    from eval_cv_rigor_checks import (
        compute_neutral_mesh_dispersion_mm,
        parse_feed_multiview_key,
        rigid_procrustes_error_mm,
        summarize_clustered_paired_delta,
    )
    HAS_CV_RIGOR_DEPS = True
except ImportError:
    HAS_CV_RIGOR_DEPS = False


@unittest.skipUnless(HAS_CV_RIGOR_DEPS, 'numpy/torch not installed in stdlib-only CI')
class TestCVRigorChecks(unittest.TestCase):
    def test_parse_feed_multiview_key_groups_clr_views(self) -> None:
        k_c, v_c, f_c = parse_feed_multiview_key('000012_MAU_mild_C_f000045.jpg', 'ID_7')
        k_l, v_l, f_l = parse_feed_multiview_key('004981_MAU_mild_L_f000046', 'ID_7')
        k_r, v_r, f_r = parse_feed_multiview_key('orig_009102_MAU_mild_R_f000047', 'ID_7')
        self.assertEqual(k_c, k_l)
        self.assertEqual(k_c, k_r)
        self.assertEqual((v_c, v_l, v_r), ('C', 'L', 'R'))
        self.assertEqual((f_c, f_l, f_r), (45, 46, 47))
        self.assertIsNone(parse_feed_multiview_key('000123_celeba_000123.jpg', 'celeba'))

    def test_rigid_procrustes_error_zero_under_rigid_transform(self) -> None:
        rng = np.random.default_rng(0)
        pts = rng.normal(size=(51, 3)) * 50.0
        theta = 0.35
        rot = np.array([
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ])
        trans = np.array([12.0, -5.0, 3.0])
        pts_rot = pts @ rot.T + trans
        err_3d, err_dz = rigid_procrustes_error_mm(pts_rot, pts)
        self.assertLess(err_3d, 1e-8)
        self.assertLess(err_dz, 1e-8)

    def test_neutral_mesh_dispersion_translation_invariant(self) -> None:
        base = np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]])
        shifted = np.concatenate([base, base + np.array([[[5.0, -3.0, 2.0]]])], axis=0)
        stats = compute_neutral_mesh_dispersion_mm(shifted)
        self.assertLess(stats['mean_3d_disp_mm'], 1e-8)

    def test_clustered_paired_delta_wider_than_zero_when_mixed(self) -> None:
        cand = [1.0, 1.1, 3.0, 3.1]
        base = [2.0, 2.0, 2.0, 2.0]
        cids = ['S1', 'S1', 'S2', 'S2']
        out = summarize_clustered_paired_delta(cand, base, cids, num_boot=500, seed=0)
        self.assertEqual(out['n_subjects'], 2)
        self.assertTrue(out['cluster_includes_zero'])


if __name__ == '__main__':
    unittest.main()
