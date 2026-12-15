"""Unit tests for Option 2 tracks: ClayAdapter, PatchGAN/Anchor/NormFreeze, and Sapiens2FeatureLoss."""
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


class Option2StaticContractTests(unittest.TestCase):
    """Pure-stdlib static checks verifying CLI flags and checkpoint hooks exist cleanly."""

    def test_train_encoder_exposes_all_option2_cli_flags(self) -> None:
        src = (REPO_ROOT / 'scripts/train_encoder.py').read_text()
        tree = ast.parse(src)
        self.assertIsNotNone(tree)
        required_flags = [
            '--use-clay-adapter',
            '--clay-adapter-channels',
            '--clay-adapter-lr',
            '--freeze-generator-norms',
            '--generator-anchor-weight',
            '--gan-weight',
            '--gan-lr',
            '--sapiens2-weight',
            '--sapiens2-roi-weight',
            '--sapiens2-arch',
            '--sapiens2-checkpoint',
            '--sapiens2-code-path',
            '--sapiens2-img-size',
        ]
        for flag in required_flags:
            self.assertIn(flag, src, f'Missing CLI flag {flag} in scripts/train_encoder.py')

    def test_eval_and_demo_autoload_clay_adapter(self) -> None:
        for rel in ('scripts/eval_encoder.py', 'scripts/demo_gnm.py'):
            src = (REPO_ROOT / rel).read_text()
            ast.parse(src)
            self.assertIn('clay_adapter_state_dict', src, f'Missing clay_adapter_state_dict auto-load in {rel}')


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed in this environment')
class Option2TorchModuleTests(unittest.TestCase):
    """PyTorch numerical tests for ClayAdapter, PatchGAN, weight anchor, norm freeze, and Sapiens2."""

    def test_clay_adapter_zero_init_identity_and_background_masking(self) -> None:
        from smirk_gnm.clay_adapter import ClayAdapter

        adapter = ClayAdapter(hidden_channels=16)
        x = torch.zeros(2, 3, 32, 32)
        x[:, :, 8:24, 8:24] = torch.rand(2, 3, 16, 16).clamp(0.1, 0.9)

        # At initialization, output must match input identically.
        out0 = adapter(x)
        self.assertTrue(torch.allclose(out0, x, atol=1e-6))

        # After perturbing weights, background pixels outside clay silhouette must remain strictly 0.
        with torch.no_grad():
            for p in adapter.parameters():
                p.add_(0.05)
        out1 = adapter(x)
        bg_mask = (x.abs().sum(dim=1, keepdim=True) == 0).expand_as(out1)
        self.assertEqual(float(out1[bg_mask].abs().max().item()), 0.0)
        self.assertGreater(float((out1 - x).abs().max().item()), 0.0)
        self.assertGreaterEqual(float(out1.min().item()), 0.0)
        self.assertLessEqual(float(out1.max().item()), 1.0)

    def test_patchgan_discriminator_and_hinge_losses(self) -> None:
        from smirk_gnm.losses import (
            PatchGANDiscriminator,
            patchgan_discriminator_loss,
            patchgan_generator_loss,
        )

        disc = PatchGANDiscriminator(in_channels=3, base_channels=16)
        real = torch.rand(2, 3, 64, 64)
        fake = torch.rand(2, 3, 64, 64, requires_grad=True)

        real_logits = disc(real)
        fake_logits = disc(fake)
        self.assertEqual(real_logits.shape[0], 2)
        self.assertEqual(real_logits.shape[1], 1)

        d_loss = patchgan_discriminator_loss(real_logits, fake_logits.detach())
        g_loss = patchgan_generator_loss(fake_logits)
        self.assertTrue(torch.isfinite(d_loss))
        self.assertTrue(torch.isfinite(g_loss))
        g_loss.backward()
        self.assertIsNotNone(fake.grad)
        self.assertGreater(float(fake.grad.abs().sum().item()), 0.0)

    def test_generator_weight_anchor_and_freeze_norm_layers(self) -> None:
        from smirk_gnm.losses import freeze_norm_layers, generator_weight_anchor_loss

        mod = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
        )
        anchor = {k: v.detach().clone() for k, v in mod.named_parameters()}
        self.assertAlmostEqual(float(generator_weight_anchor_loss(mod, anchor).item()), 0.0, places=7)

        with torch.no_grad():
            mod[0].weight.add_(0.25)
        drift = generator_weight_anchor_loss(mod, anchor)
        self.assertGreater(float(drift.item()), 0.0)
        drift.backward()
        self.assertIsNotNone(mod[0].weight.grad)

        mod.train()
        self.assertTrue(mod[1].training)
        n_frozen = freeze_norm_layers(mod)
        self.assertEqual(n_frozen, 1)
        self.assertFalse(mod[1].training)

    def test_sapiens2_feature_loss_spatial_and_token_contracts(self) -> None:
        from smirk_gnm.losses import Sapiens2FeatureLoss

        class Dummy4DBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Conv2d(3, 16, kernel_size=16, stride=16)

            def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
                return [self.proj(x)]

        loss_fn = Sapiens2FeatureLoss(img_size=64, patch_size=16, backbone=Dummy4DBackbone())
        target = torch.rand(2, 3, 64, 64)
        pred_same = target.clone().requires_grad_(True)
        d_same = loss_fn(pred_same, target)
        self.assertAlmostEqual(float(d_same.item()), 0.0, places=5)

        pred_diff = torch.rand(2, 3, 64, 64, requires_grad=True)
        mask = torch.ones(2, 1, 64, 64)
        d_diff = loss_fn(pred_diff, target, mask=mask)
        self.assertGreater(float(d_diff.item()), 0.0)
        d_diff.backward()
        self.assertIsNotNone(pred_diff.grad)
        self.assertGreater(float(pred_diff.grad.abs().sum().item()), 0.0)


if __name__ == '__main__':
    unittest.main()
