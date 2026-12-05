"""Dataset loader and standalone GNM masking helper for GNMEncoder training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from smirk_gnm.constants import SMIRK_IMAGE_SIZE


class FaceCropDataset(Dataset):
    """Loads preprocessed 224x224 face crops and 2D MediaPipe landmarks from a manifest."""

    def __init__(self, data_dir: Path, split: str = 'train') -> None:
        """Initialize dataset from ``<data_dir>/manifest.json`` for ``train`` or ``val`` split."""
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f'Missing {manifest_path}. Run scripts/prepare_dataset.py first.'
            )
        manifest = json.loads(manifest_path.read_text())
        records = [item for item in manifest['samples'] if item.get('split', 'train') == split]
        if not records:
            raise ValueError(f'No samples found for split={split!r} in {manifest_path}')
        self.records: List[Dict[str, str]] = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return ``image`` ``(3, 224, 224)`` in ``[0, 1]`` and ``landmarks_px`` ``(K, 2)``."""
        record = self.records[index]
        img_path = self.data_dir / record['crop']
        lm_path = self.data_dir / record['landmarks']

        pixels = np.array(Image.open(img_path).convert('RGB'), dtype=np.float32) / 255.0
        image = torch.from_numpy(pixels).permute(2, 0, 1)
        landmarks_px = torch.from_numpy(np.load(lm_path).astype(np.float32))
        return {
            'image': image,
            'landmarks_px': landmarks_px,
            'name': record['name'],
        }


def pixels_to_ndc(landmarks_px: Tensor, image_size: int = SMIRK_IMAGE_SIZE) -> Tensor:
    """Convert pixel coordinates in ``[0, image_size]`` to SMIRK NDC coordinates in ``[-1, 1]``."""
    return (landmarks_px / (image_size / 2.0)) - 1.0


def build_gnm_masked_input(
    images: Tensor,
    landmarks_px: Tensor,
    rendered_gnm: Tensor,
    create_mask_fn: Any,
    masking_module: Any,
    sparse_point_ratio: float = 0.01,
) -> Tensor:
    """Build SMIRK translator's masked-photo input using only GNM's render and 2D landmarks.

    Zero FLAME dependency: samples sparse appearance hint pixels uniformly inside
    GNM's rendered face silhouette instead of FLAME triangle probabilities.
    """
    batch_size, _, height, width = images.shape
    device = images.device

    hulls = []
    for idx in range(batch_size):
        lm_np = landmarks_px[idx].detach().cpu().numpy()
        hulls.append(torch.from_numpy(create_mask_fn(lm_np, (height, width))).float())
    hull_mask = torch.stack(hulls, dim=0).unsqueeze(1).to(device)

    render_mask = (rendered_gnm.detach().abs().sum(dim=1, keepdim=True) > 0).float()

    # Sample sparse RGB hint pixels strictly inside GNM's rendered face region.
    rand_mask = (torch.rand((batch_size, 1, height, width), device=device) < sparse_point_ratio).float()
    point_mask = rand_mask * render_mask

    return masking_module.masking(images, hull_mask, images * point_mask, 10, rendered_mask=render_mask)
