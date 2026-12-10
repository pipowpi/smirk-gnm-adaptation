"""Unit tests for robust affine + encoder-input-only occlusion/blur augmentations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

try:
    import cv2
    import numpy as np
    import torch
    from smirk_gnm.dataset import apply_affine_to_sample, apply_input_occlusion_and_blur
    _HAS_DEPS = True
except ImportError:
    _HAS_DEPS = False


@unittest.skipUnless(_HAS_DEPS, 'Requires numpy, torch, and cv2')
class TestRobustAugment(unittest.TestCase):
    def test_apply_affine_to_sample_matches_exact_translation_and_rotation(self) -> None:
        pixels = np.full((224, 224, 3), 0.5, dtype=np.float32)
        lm_468 = np.array([[111.5, 111.5], [121.5, 111.5]], dtype=np.float32)
        lm_68 = np.array([[111.5, 111.5], [111.5, 131.5]], dtype=np.float32)

        warped, out_468, out_68 = apply_affine_to_sample(
            pixels, lm_468, lm_68, angle_deg=0.0, scale=1.0, tx=5.0, ty=-3.0
        )
        self.assertEqual(warped.shape, pixels.shape)
        self.assertEqual(warped.dtype, np.float32)
        np.testing.assert_allclose(out_468[0], [116.5, 108.5], atol=1e-4)
        np.testing.assert_allclose(out_68[1], [116.5, 128.5], atol=1e-4)

        # 90-degree CCW rotation in OpenCV around center (111.5, 111.5) maps (+10, 0) -> (0, -10).
        _, rot_468, _ = apply_affine_to_sample(
            pixels, lm_468, lm_68, angle_deg=90.0, scale=1.0, tx=0.0, ty=0.0
        )
        np.testing.assert_allclose(rot_468[0], [111.5, 111.5], atol=1e-4)
        np.testing.assert_allclose(rot_468[1], [111.5, 101.5], atol=1e-4)

    def test_apply_input_occlusion_and_blur_preserves_shape_range_and_input(self) -> None:
        torch.manual_seed(0)
        pixels = np.full((224, 224, 3), 0.4, dtype=np.float32)
        original = pixels.copy()
        out = apply_input_occlusion_and_blur(pixels)
        self.assertEqual(out.shape, pixels.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        np.testing.assert_array_equal(pixels, original)


if __name__ == '__main__':
    unittest.main()
