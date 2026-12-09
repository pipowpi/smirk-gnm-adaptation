"""Regression tests for imports, runtime config validation, and CUDA-safe helpers."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.env import resolve_project_paths

try:
    import cv2  # noqa: F401
    import numpy as np
    import torch
    from smirk_gnm.geometry import get_vertex_group_tensor
    from smirk_gnm.runtime import ProjectConfig, create_face_hull_mask
    _HAS_ML_STACK = True
except ImportError:
    _HAS_ML_STACK = False

FORBIDDEN_TOP_LEVEL_IMPORTS = (
    'smirk_gnm.gnm_renderer',
    'src.renderer',
    'datasets.base_dataset',
    'utils.image_utils',
)


class TestStaticAndStdlibGuards(unittest.TestCase):
    """Fast pure-stdlib guards that run both locally and in lightweight CI."""

    def test_all_json_configs_parse_cleanly(self) -> None:
        config_files = sorted((REPO_ROOT / 'configs').rglob('*.json'))
        self.assertGreaterEqual(len(config_files), 3)
        for path in config_files:
            data = json.loads(path.read_text())
            self.assertIsInstance(data, dict, f'Expected JSON object in {path}')

    def test_scripts_have_no_forbidden_top_level_smirk_imports(self) -> None:
        """Prevent top-level imports that require SMIRK_REPO on sys.path or albumentations."""
        for script_path in sorted((REPO_ROOT / 'scripts').glob('*.py')):
            tree = ast.parse(script_path.read_text())
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module:
                    for forbidden in FORBIDDEN_TOP_LEVEL_IMPORTS:
                        self.assertFalse(
                            node.module.startswith(forbidden),
                            f'{script_path.name}:{node.lineno} has forbidden top-level import: {node.module}',
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        for forbidden in FORBIDDEN_TOP_LEVEL_IMPORTS:
                            self.assertFalse(
                                alias.name.startswith(forbidden),
                                f'{script_path.name}:{node.lineno} has forbidden top-level import: {alias.name}',
                            )

    def test_stdlib_submodules_import_without_external_repos(self) -> None:
        code = (
            'import smirk_gnm.constants, smirk_gnm.env, smirk_gnm.heatmap; '
            'assert smirk_gnm.constants.SMIRK_IMAGE_SIZE == 224'
        )
        env = {'PYTHONPATH': str(REPO_ROOT / 'src')}
        proc = subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Import failed: {proc.stderr}')

    def test_resolve_project_paths_includes_training_keys(self) -> None:
        paths = resolve_project_paths(REPO_ROOT / 'configs/env.example')
        for key in ('smirk_repo', 'gnm_repo', 'gnm_model', 'smirk_checkpoint', 'flame_model', 'data_root', 'output_root'):
            self.assertIn(key, paths)


@unittest.skipUnless(_HAS_ML_STACK, 'Requires torch, numpy, and cv2 (run in project-env or server smirk-gnm)')
class TestRuntimeHelpers(unittest.TestCase):
    """Runtime regression tests for CUDA-safe vertex groups, hull masks, and config validation."""

    def test_get_vertex_group_tensor_avoids_cuda_numpy_crash(self) -> None:
        class FakeCudaGNM:
            def __init__(self) -> None:
                self._vertex_group_names_lookup = {'hockey_mask': 0}
                self.vertex_groups = [torch.tensor([1.0, 0.0, 1.0])]

            def vertex_group(self, name: str) -> object:
                raise TypeError("can't convert cuda:0 device type tensor to numpy")

        result = get_vertex_group_tensor(FakeCudaGNM(), 'hockey_mask')
        torch.testing.assert_close(result, torch.tensor([1.0, 0.0, 1.0]))

    def test_create_face_hull_mask_zeroes_interior_only(self) -> None:
        square_landmarks = np.array([[20, 20], [60, 20], [60, 60], [20, 60]], dtype=np.float32)
        mask = create_face_hull_mask(square_landmarks, (100, 100))
        self.assertEqual(mask.shape, (100, 100))
        self.assertEqual(int(mask[40, 40]), 0)
        self.assertEqual(int(mask[5, 5]), 1)

    def test_project_config_validate_reports_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'does_not_exist'
            cfg = ProjectConfig(
                smirk_repo=missing,
                gnm_repo=missing,
                gnm_model=missing / 'gnm.npz',
                smirk_checkpoint=missing / 'ckpt.pt',
                flame_model=missing / 'flame.pkl',
                data_root=missing,
                output_root=missing,
            )
            with self.assertRaises(FileNotFoundError) as ctx:
                cfg.validate(require_gnm=True, require_smirk_checkpoint=True, require_flame_model=True)
            self.assertIn('SMIRK_REPO', str(ctx.exception))
            self.assertIn('FLAME_MODEL', str(ctx.exception))

    def test_mediapipe_68_mapping_and_flip_involution(self) -> None:
        from smirk_gnm.dataset import (
            IBUG68_FLIP_PERMUTATION,
            MEDIAPIPE_TO_68,
            flip_landmarks_68_horizontal,
            mediapipe_to_68,
        )

        self.assertEqual(len(MEDIAPIPE_TO_68), 68)
        self.assertTrue(all(0 <= idx < 468 for idx in MEDIAPIPE_TO_68))
        self.assertEqual(len(IBUG68_FLIP_PERMUTATION), 68)
        self.assertEqual(sorted(IBUG68_FLIP_PERMUTATION), list(range(68)))
        for idx, mapped in enumerate(IBUG68_FLIP_PERMUTATION):
            self.assertEqual(IBUG68_FLIP_PERMUTATION[mapped], idx)

        pts_478 = np.arange(478 * 2, dtype=np.float32).reshape(478, 2)
        pts_68 = mediapipe_to_68(pts_478)
        self.assertEqual(pts_68.shape, (68, 2))
        double_flipped = flip_landmarks_68_horizontal(flip_landmarks_68_horizontal(pts_68))
        np.testing.assert_allclose(double_flipped, pts_68, atol=1e-5)

    def test_inner_landmark_weights_and_weighted_mse(self) -> None:
        from smirk_gnm.losses import inner_face_landmark_weights, landmark_reprojection_mse

        weights = inner_face_landmark_weights(68, torch.device('cpu'))
        self.assertEqual(float(weights[:17].sum()), 0.0)
        self.assertGreater(float(weights[48:68].mean()), float(weights[17:36].mean()))

        pred = torch.zeros((2, 68, 2))
        target = torch.zeros((2, 68, 2))
        pred[:, :17] = 5.0
        self.assertAlmostEqual(float(landmark_reprojection_mse(pred, target, weights)), 0.0, places=6)
        pred_all = torch.ones((2, 68, 2))
        self.assertAlmostEqual(float(landmark_reprojection_mse(pred_all, target, weights)), 2.0, places=5)


if __name__ == '__main__':
    unittest.main()
