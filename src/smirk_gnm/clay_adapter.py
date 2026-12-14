"""Zero-initialized residual clay-render adapter for GNM-to-SmirkGenerator domain bridging.

Bridges shading, silhouette-rim, and normal-distribution differences between GNM's
17,821-vertex ``hockey_mask`` clay render and FLAME's 5,023-vertex clay render strictly
on the 3-channel clay branch while keeping ``SmirkGenerator`` (31.38M params) frozen.

Because the final convolution is zero-initialized and the residual update is multiplied
by the binary foreground clay mask, ``ClayAdapter(x) == x`` at initialization and
background pixels outside the rendered GNM mesh remain strictly zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ClayAdapter(nn.Module):
    """Lightweight 3-layer GroupNorm+SiLU residual CNN on 3-channel clay renders (~11K params)."""

    def __init__(self, hidden_channels: int = 32, num_groups: int = 8) -> None:
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError(f'hidden_channels must be positive, got {hidden_channels}')
        groups = min(num_groups, hidden_channels)
        while hidden_channels % groups != 0 and groups > 1:
            groups -= 1
        self.hidden_channels = int(hidden_channels)
        self.net = nn.Sequential(
            nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1, bias=True),
        )
        # Exact zero initialization on the final projection guarantees identity mapping at step 0.
        final_conv = self.net[-1]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        assert final_conv.bias is not None
        nn.init.zeros_(final_conv.bias)

    def forward(self, clay_render: Tensor) -> Tensor:
        """Apply foreground-masked residual shading adaptation to ``(B, 3, H, W)`` clay renders."""
        fg_mask = (clay_render.detach().abs().sum(dim=1, keepdim=True) > 0).to(clay_render.dtype)
        delta = self.net(clay_render) * fg_mask
        return (clay_render + delta).clamp(0.0, 1.0)
