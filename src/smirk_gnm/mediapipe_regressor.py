"""Native barycentric MediaPipe-to-GNM 3D landmark regressor (zero FLAME dependency).

Maps each of the 68 canonical MediaPipe facial landmarks (``MEDIAPIPE_TO_68``)
to a fixed triangle and barycentric coordinate triple on GNM's ``hockey_mask``
mesh. Because the 3D landmarks sit directly on the anatomical vertices that
MediaPipe detects in 2D, Stage 2 MediaPipe supervision has zero topology offset
on brows, eyes, nose, and lip corners.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn

from smirk_gnm.dataset import MEDIAPIPE_TO_68


class BarycentricLandmarkRegressor(nn.Module):
    """Differentiably regresses 3D landmarks from ``(B, V, 3)`` mesh vertices via barycentric weights."""

    def __init__(
        self,
        vertex_indices: Tensor,
        bary_coords: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        if vertex_indices.ndim != 2 or vertex_indices.shape[1] != 3:
            raise ValueError(f'Expected vertex_indices shape (K, 3), got {tuple(vertex_indices.shape)}')
        if bary_coords.shape != vertex_indices.shape:
            raise ValueError(
                f'bary_coords shape {tuple(bary_coords.shape)} != vertex_indices shape {tuple(vertex_indices.shape)}'
            )
        num_lm = vertex_indices.shape[0]
        if valid_mask is None:
            valid_mask = torch.ones(num_lm, dtype=torch.bool)
        if valid_mask.shape != (num_lm,):
            raise ValueError(f'Expected valid_mask shape ({num_lm},), got {tuple(valid_mask.shape)}')

        self.register_buffer('vertex_indices', vertex_indices.long())
        self.register_buffer('bary_coords', bary_coords.float())
        self.register_buffer('valid_mask', valid_mask.bool())

    def forward(self, vertices: Tensor) -> Tensor:
        """Regress ``(B, K, 3)`` 3D landmarks from ``(B, V, 3)`` mesh vertices."""
        tri_verts = vertices[:, self.vertex_indices]  # (B, K, 3, 3)
        weights = self.bary_coords.to(vertices.dtype).view(1, -1, 3, 1)
        return (tri_verts * weights).sum(dim=2)

    @classmethod
    def from_npz(cls, path: Path) -> 'BarycentricLandmarkRegressor':
        """Load a saved ``.npz`` barycentric landmark regressor."""
        data = np.load(str(Path(path).resolve()))
        vertex_indices = torch.from_numpy(np.asarray(data['vertex_indices'], dtype=np.int64))
        bary_coords = torch.from_numpy(np.asarray(data['bary_coords'], dtype=np.float32))
        valid_mask = (
            torch.from_numpy(np.asarray(data['valid_mask'], dtype=bool))
            if 'valid_mask' in data
            else torch.ones(vertex_indices.shape[0], dtype=torch.bool)
        )
        return cls(vertex_indices=vertex_indices, bary_coords=bary_coords, valid_mask=valid_mask)

    def save_npz(self, path: Path) -> None:
        """Save regressor buffers to a portable ``.npz`` file."""
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(out),
            vertex_indices=self.vertex_indices.detach().cpu().numpy().astype(np.int64),
            bary_coords=self.bary_coords.detach().cpu().numpy().astype(np.float32),
            valid_mask=self.valid_mask.detach().cpu().numpy().astype(bool),
            mediapipe_indices=np.asarray(MEDIAPIPE_TO_68, dtype=np.int64),
        )
