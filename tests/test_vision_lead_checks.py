"""Unit tests for Vision-Lead diagnostic helpers and Tier 2 ablation configs."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

try:
    import numpy as np
    from run_vision_lead_checks import compute_ood_coverage_stats, compute_shape_invariance_stats

    HAS_VISION_DEPS = True
except ImportError:
    HAS_VISION_DEPS = False


class TestVisionLeadChecks(unittest.TestCase):
    @unittest.skipUnless(HAS_VISION_DEPS, 'numpy/torch not installed in stdlib test environment')
    def test_shape_invariance_constant_vs_noisy(self) -> None:
        const = np.tile(np.array([1.0, -2.0, 0.5, 0.25]), (20, 1))
        st_const = compute_shape_invariance_stats(const)
        self.assertAlmostEqual(st_const['rel_l2_dispersion'], 0.0, places=6)
        self.assertAlmostEqual(st_const['mean_cos_to_centroid'], 1.0, places=6)

        rng = np.random.default_rng(0)
        noisy = const + rng.normal(0.0, 0.3, size=const.shape)
        st_noisy = compute_shape_invariance_stats(noisy)
        self.assertGreater(st_noisy['rel_l2_dispersion'], 0.1)
        self.assertLess(st_noisy['mean_cos_to_centroid'], 0.995)

    @unittest.skipUnless(HAS_VISION_DEPS, 'numpy/torch not installed in stdlib test environment')
    def test_ood_coverage_in_dist_vs_far_ood(self) -> None:
        rng = np.random.default_rng(7)
        train = rng.normal(0.0, 1.0, size=(200, 16))
        in_dist = train[0] + 0.05
        far_ood = np.full(16, 6.0)

        st_in = compute_ood_coverage_stats(train, in_dist, pred_vec=in_dist * 0.9)
        st_ood = compute_ood_coverage_stats(train, far_ood, pred_vec=far_ood * 0.5)

        self.assertGreater(st_in['nn_cos_sim_to_train'], 0.95)
        self.assertGreater(st_ood['frac_dims_gt_3sigma'], 0.8)
        self.assertAlmostEqual(st_in['pred_to_query_cos_sim'], 1.0, places=5)
        self.assertAlmostEqual(st_ood['pred_to_query_norm_ratio'], 0.5, places=5)

    def test_tier2_ablation_configs_match_locked_hero(self) -> None:
        cfg_dir = REPO_ROOT / 'configs/experiments'
        hero = json.loads((cfg_dir / 'stage2_contact_w100_lap150_10ep.json').read_text())
        no_dino = json.loads((cfg_dir / 'stage2_hero_no_dinov2_10ep.json').read_text())
        seed2 = json.loads((cfg_dir / 'stage2_hero_seed2_10ep.json').read_text())

        diff_dino = {k: (hero.get(k), no_dino.get(k)) for k in set(hero) | set(no_dino) if hero.get(k) != no_dino.get(k)}
        self.assertEqual(set(diff_dino.keys()), {'run_name', 'semantic_weight'})
        self.assertEqual(no_dino['semantic_weight'], 0.0)

        diff_seed = {k: (hero.get(k), seed2.get(k)) for k in set(hero) | set(seed2) if hero.get(k) != seed2.get(k)}
        self.assertEqual(set(diff_seed.keys()), {'run_name', 'seed'})
        self.assertEqual(seed2['seed'], 2)


if __name__ == '__main__':
    unittest.main()
