"""Unit tests for temporal jitter metrics and expression transfer grid helpers."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch  # noqa: F401
    from PIL import Image  # noqa: F401

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))


def _load_script_module(script_name: str):
    path = REPO_ROOT / 'scripts' / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace('.py', ''), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_DEPS, 'Requires numpy, torch, and PIL (run in project-env or server smirk-gnm)')
class TestTemporalJitterMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_script_module('eval_video_jitter.py')

    def test_constant_velocity_has_zero_acceleration_jitter(self) -> None:
        # 5 consecutive frames moving linearly at (0.02, 0.0) per frame with IOD = 0.5
        t_steps = 5
        lms = np.zeros((t_steps, 68, 2), dtype=np.float64)
        for t in range(t_steps):
            lms[t, :, 0] = 0.02 * t
            lms[t, 36] = np.array([0.02 * t - 0.25, 0.0])
            lms[t, 45] = np.array([0.02 * t + 0.25, 0.0])

        stats = self.mod.compute_temporal_jitter_metrics(lms, list(range(t_steps)))
        self.assertEqual(stats['consecutive_pairs'], 4)
        self.assertEqual(stats['consecutive_triplets'], 3)
        self.assertAlmostEqual(stats['velocity_iod']['inner'], 0.04, places=6)
        self.assertAlmostEqual(stats['jitter_accel_iod']['inner'], 0.0, places=6)

    def test_dropped_frame_gap_is_excluded_from_jitter(self) -> None:
        # Frames [0, 1, 2, 10, 11, 12]: huge jump between 2 and 10 must not pollute jitter
        lms = np.zeros((6, 68, 2), dtype=np.float64)
        for i in range(6):
            offset = 0.0 if i < 3 else 5.0
            lms[i, :, 0] = offset
            lms[i, 36] = np.array([offset - 0.5, 0.0])
            lms[i, 45] = np.array([offset + 0.5, 0.0])

        stats = self.mod.compute_temporal_jitter_metrics(lms, [0, 1, 2, 10, 11, 12])
        self.assertEqual(stats['consecutive_pairs'], 4)
        self.assertEqual(stats['consecutive_triplets'], 2)
        self.assertAlmostEqual(stats['velocity_iod']['inner'], 0.0, places=6)
        self.assertAlmostEqual(stats['jitter_accel_iod']['inner'], 0.0, places=6)


@unittest.skipUnless(HAS_DEPS, 'Requires numpy, torch, and PIL (run in project-env or server smirk-gnm)')
class TestExpressionTransferHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_script_module('make_expression_transfer_grid.py')

    def test_select_diverse_extreme_indices_picks_peak_per_segment(self) -> None:
        norms = [0.1, 0.9, 0.2, 0.3, 0.8, 0.1, 0.2, 0.7]
        chosen = self.mod.select_diverse_extreme_indices(norms, 4)
        self.assertEqual(chosen, [1, 3, 4, 7])

    def test_compose_transfer_matrix_dimensions(self) -> None:
        tile = np.zeros((32, 32, 3), dtype=np.uint8)
        grid = self.mod.compose_transfer_matrix(
            [tile, tile],
            [tile, tile, tile],
            [[tile, tile, tile], [tile, tile, tile]],
        )
        self.assertEqual(grid.size, (4 * 32, 3 * 32))


if __name__ == '__main__':
    unittest.main()
