"""Unit tests for Step 1 Multi-Scale Sapiens 2 ROI Loss and Mask-Weighted Spatial Tokens."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local macOS stdlib test env
    HAS_TORCH = False


class Sapiens2MultiScaleStaticTests(unittest.TestCase):
    """Pure-stdlib static checks verifying CLI flags and native-resolution ROI wiring."""

    def test_train_encoder_exposes_multiscale_sapiens2_flags_and_wiring(self) -> None:
        src = (REPO_ROOT / 'scripts/train_encoder.py').read_text()
        tree = ast.parse(src)
        self.assertIsNotNone(tree)
        for token in (
            '--sapiens2-upper-roi-weight',
            '--sapiens2-mask-weighted-tokens',
            'crop_and_resize_upper_face_roi',
            'upper_roi_sapiens2',
            'mask_weighted_tokens=args.sapiens2_mask_weighted_tokens',
            "getattr(sapiens2_loss_fn, 'img_size', 224)",
            'val_upsap2=',
        ):
            self.assertIn(token, src, f'Missing expected Step 1 wiring token {token!r} in scripts/train_encoder.py')

    def test_losses_exposes_upper_face_roi_and_mask_weighted_tokens(self) -> None:
        src = (REPO_ROOT / 'src/smirk_gnm/losses.py').read_text()
        tree = ast.parse(src)
        self.assertIsNotNone(tree)
        for token in (
            'def crop_and_resize_upper_face_roi(',
            'mask_weighted_tokens: bool = False',
            'token_mask: Optional[Tensor] = None',
        ):
            self.assertIn(token, src, f'Missing expected Step 1 symbol {token!r} in src/smirk_gnm/losses.py')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed in this environment')
class Sapiens2MultiScaleTorchTests(unittest.TestCase):
    """PyTorch numerical tests for upper-face ROI cropping and mask-weighted token cosine."""

    def test_crop_and_resize_upper_face_roi_shape_gradients_and_fallback(self) -> None:
        from smirk_gnm.losses import crop_and_resize_upper_face_roi

        pred = torch.rand(2, 3, 224, 224, requires_grad=True)
        target = torch.rand(2, 3, 224, 224)
        lm_ndc = torch.zeros(2, 68, 2)
        # Place brows (17..26), upper nose (27..29), and eyes (36..47) in upper-middle face.
        lm_ndc[0, 17:30, 0] = torch.linspace(-0.4, 0.4, 13)
        lm_ndc[0, 17:30, 1] = -0.35
        lm_ndc[0, 36:48, 0] = torch.linspace(-0.35, 0.35, 12)
        lm_ndc[0, 36:48, 1] = -0.20
        # Leave sample 1 landmarks degenerate (all 0) to verify fallback box works cleanly.

        pred_crop, target_crop = crop_and_resize_upper_face_roi(pred, target, lm_ndc, out_size=128)
        self.assertEqual(tuple(pred_crop.shape), (2, 3, 128, 128))
        self.assertEqual(tuple(target_crop.shape), (2, 3, 128, 128))

        loss = (pred_crop - target_crop).abs().mean()
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        # Lower edge of sample 0 (below mouth/chin) should receive zero gradient from upper-face ROI.
        self.assertEqual(float(pred.grad[0, :, 180:, :].abs().sum().item()), 0.0)
        # Upper-face region of sample 0 should receive non-zero gradient.
        self.assertGreater(float(pred.grad[0, :, 50:110, 50:174].abs().sum().item()), 0.0)

    def _run_mask_dilution_check(self, backbone: nn.Module) -> None:
        from smirk_gnm.losses import Sapiens2FeatureLoss

        torch.manual_seed(7)
        loss_unweighted = Sapiens2FeatureLoss(
            img_size=64, patch_size=16, backbone=backbone, mask_weighted_tokens=False
        )
        loss_weighted = Sapiens2FeatureLoss(
            img_size=64, patch_size=16, backbone=backbone, mask_weighted_tokens=True
        )

        # Face occupies only 1 quadrant (25% of spatial tokens: 2x2 out of 4x4 grid).
        mask = torch.zeros(2, 1, 64, 64)
        mask[:, :, :32, :32] = 1.0
        target = torch.rand(2, 3, 64, 64)
        pred_u = target.clone()
        pred_u[:, :, :32, :32] = torch.rand(2, 3, 32, 32)
        pred_u.requires_grad_(True)
        pred_w = pred_u.detach().clone().requires_grad_(True)

        d_u = loss_unweighted(pred_u, target, mask=mask)
        d_w = loss_weighted(pred_w, target, mask=mask)
        self.assertTrue(torch.isfinite(d_u) and torch.isfinite(d_w))
        # Mask-weighted cosine eliminates the 75% zero-error background tokens, so loss must be strictly higher.
        self.assertGreater(float(d_w.item()), float(d_u.item()) * 1.5)

        d_u.backward()
        d_w.backward()
        self.assertIsNotNone(pred_u.grad)
        self.assertIsNotNone(pred_w.grad)
        self.assertGreater(
            float(pred_w.grad.abs().sum().item()),
            float(pred_u.grad.abs().sum().item()) * 1.5,
        )

        # Identical inside mask, different outside mask -> ~0 loss for mask-weighted tokens.
        pred_same_inside = torch.rand(2, 3, 64, 64)
        pred_same_inside[:, :, :32, :32] = target[:, :, :32, :32]
        d_zero = loss_weighted(pred_same_inside, target, mask=mask)
        self.assertAlmostEqual(float(d_zero.item()), 0.0, places=5)

    def test_mask_weighted_tokens_4d_feature_map(self) -> None:
        class Dummy4DBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Conv2d(3, 16, kernel_size=16, stride=16)

            def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
                return [self.proj(x)]

        self._run_mask_dilution_check(Dummy4DBackbone())

    def test_mask_weighted_tokens_3d_vit_tokens(self) -> None:
        class Dummy3DBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Conv2d(3, 16, kernel_size=16, stride=16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                feat = self.proj(x)  # (B, 16, 4, 4)
                return feat.flatten(2).transpose(1, 2)  # (B, 16, 16)

        self._run_mask_dilution_check(Dummy3DBackbone())


if __name__ == '__main__':
    unittest.main()
