"""Unit tests for SMIRK Table 2 fresh-UNet benchmark helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import numpy as np  # noqa: F401
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))


@unittest.skipUnless(HAS_TORCH, 'Requires torch and numpy (run in project-env or server smirk-gnm)')
class SmirkTable2HelperTests(unittest.TestCase):
    def test_per_sample_vgg_loss_zero_for_identical_and_positive_for_diff(self) -> None:
        from eval_smirk_table2_unet import compute_per_sample_vgg_loss

        class _DummyVGG(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 4, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(4, 4, kernel_size=3, padding=1),
                    nn.ReLU(),
                ).eval()
                self.layer_indices = (1, 3)
                self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        vgg = _DummyVGG()
        x = torch.rand(3, 3, 32, 32)
        mask = torch.ones(3, 1, 32, 32)
        same = compute_per_sample_vgg_loss(vgg, x, x, mask)
        self.assertEqual(tuple(same.shape), (3,))
        self.assertTrue(torch.allclose(same, torch.zeros(3), atol=1e-6))

        y = (x + 0.25).clamp(0.0, 1.0)
        diff = compute_per_sample_vgg_loss(vgg, y, x, mask)
        self.assertTrue(torch.all(diff > 0.0))

    def test_markdown_and_delta_formatters(self) -> None:
        from eval_smirk_table2_unet import format_table2_deltas, format_table2_markdown

        rows = [
            {
                'label': 'SMIRK-FLAME (baseline)',
                'face_l1': 0.04100,
                'vgg_loss': 0.2600,
                'mouth_l1': 0.04900,
                'alexnet_dist': 0.3510,
                'psnr_db': 27.00,
                'ssim': 0.8620,
            },
            {
                'label': 'S2-ContactLap',
                'face_l1': 0.03980,
                'vgg_loss': 0.2540,
                'mouth_l1': 0.04750,
                'alexnet_dist': 0.3490,
                'psnr_db': 27.20,
                'ssim': 0.8650,
                'paired_delta_vs_flame': {
                    'face_l1': {'mean_diff': -0.00120, 'ci95_half': 0.00040, 'includes_zero': False},
                    'vgg_loss': {'mean_diff': -0.0060, 'ci95_half': 0.0020, 'includes_zero': False},
                    'mouth_l1': {'mean_diff': -0.00150, 'ci95_half': 0.00080, 'includes_zero': False},
                    'alexnet_dist': {'mean_diff': -0.0020, 'ci95_half': 0.0025, 'includes_zero': True},
                    'psnr_db': {'mean_diff': 0.200, 'ci95_half': 0.065, 'includes_zero': False},
                },
            },
        ]
        md = format_table2_markdown(rows)
        self.assertIn('Face L1 ↓', md)
        self.assertIn('VGG Loss ↓', md)
        self.assertIn('S2-ContactLap', md)

        deltas = format_table2_deltas(rows)
        self.assertIn('-0.0020 ± 0.0025 (tie)', deltas)
        self.assertIn('+0.200 ± 0.065', deltas)


if __name__ == '__main__':
    unittest.main()
