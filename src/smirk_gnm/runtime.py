"""Centralized runtime configuration, external-repo bootstrap, and SMIRK loaders."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from smirk_gnm.env import resolve_project_paths


@dataclass(frozen=True)
class ProjectConfig:
    """Validated local paths for SMIRK, GNM, checkpoints, datasets, and outputs."""

    smirk_repo: Path
    gnm_repo: Path
    gnm_model: Path
    smirk_checkpoint: Path
    flame_model: Path
    data_root: Path
    output_root: Path

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> 'ProjectConfig':
        """Load project paths from OS environment variables and ``.env``."""
        paths = resolve_project_paths(env_path)
        return cls(
            smirk_repo=paths['smirk_repo'],
            gnm_repo=paths['gnm_repo'],
            gnm_model=paths['gnm_model'],
            smirk_checkpoint=paths['smirk_checkpoint'],
            flame_model=paths['flame_model'],
            data_root=paths['data_root'],
            output_root=paths['output_root'],
        )

    def validate(
        self,
        require_gnm: bool = True,
        require_smirk_checkpoint: bool = True,
        require_flame_model: bool = False,
    ) -> None:
        """Fail fast with a clear error listing any missing files or directories."""
        checks = [('SMIRK_REPO', self.smirk_repo, True)]
        if require_gnm:
            checks.extend([
                ('GNM_REPO', self.gnm_repo, True),
                ('GNM_MODEL', self.gnm_model, False),
            ])
        if require_smirk_checkpoint:
            checks.append(('SMIRK_CHECKPOINT', self.smirk_checkpoint, False))
        if require_flame_model:
            checks.append(('FLAME_MODEL', self.flame_model, False))

        missing = []
        for env_key, path, expect_dir in checks:
            exists = path.is_dir() if expect_dir else path.is_file()
            if not exists:
                missing.append(f'{env_key}={path}')
        if missing:
            raise FileNotFoundError(
                'Missing configured project paths (check .env or CLI flags): ' + ', '.join(missing)
            )


def bootstrap_external_repos(
    smirk_repo: Path,
    gnm_repo: Optional[Path] = None,
    chdir_smirk: bool = True,
) -> None:
    """Idempotently prepend external SMIRK and GNM checkouts to ``sys.path``."""
    smirk_str = str(smirk_repo.resolve())
    if smirk_str not in sys.path:
        sys.path.insert(0, smirk_str)
    if gnm_repo is not None:
        gnm_str = str(gnm_repo.resolve())
        if gnm_str not in sys.path:
            sys.path.insert(0, gnm_str)
    if chdir_smirk:
        # Upstream SMIRK resolves assets/ paths relative to the working directory.
        os.chdir(smirk_str)


def create_face_hull_mask(landmarks: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Build SMIRK's convex-hull face mask (0 inside face, 1 outside) without importing albumentations.

    Matches upstream ``datasets.base_dataset.create_mask`` exactly while avoiding
    its unused ``albumentations`` module-level dependency.
    """
    pts = np.asarray(landmarks, dtype=np.int32)[..., :2]
    hull = cv2.convexHull(pts)
    mask = np.ones(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 0)
    return mask


def load_torch_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a PyTorch checkpoint safely across PyTorch 1.x and 2.x versions."""
    import torch

    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def preload_gnm_landmarks_on_device(gnm: Any, landmark_type: Any, device: Any) -> None:
    """Cache GNM landmark barycentric indices and weights on ``device`` (CUDA-safe).

    Upstream ``gnm.vertices_and_landmarks()`` caches ``config.indices`` and
    ``config.weights`` on CPU, causing a device mismatch inside ``torch.index_select``
    when ``gnm`` runs on CUDA. Pre-populating ``gnm._landmarks`` on ``device`` fixes
    this without modifying upstream ``gnm_source``.
    """
    import torch
    from gnm.shape import gnm_landmarks

    config = gnm_landmarks.load_landmarks(landmark_type)
    gnm._landmarks[landmark_type] = (
        torch.as_tensor(config.indices, dtype=torch.long, device=device),
        torch.as_tensor(config.weights, dtype=torch.float32, device=device),
    )


def ensure_numpy2_flame_compat() -> None:
    """Restore NumPy 1.x aliases read by unmodified upstream ``src/FLAME/FLAME.py`` under NumPy 2.x.

    Allows importing unmodified upstream SMIRK FLAME in Python 3.12 / NumPy 2 environments
    without editing any files in the SMIRK repository.
    """
    compat_aliases = (
        ('bool_', np.bool_),
        ('int_', np.int_),
        ('float_', np.float64),
        ('complex_', np.complex128),
        ('object_', object),
        ('unicode_', np.str_),
        ('str_', np.str_),
    )
    for attr_name, target in compat_aliases:
        if not hasattr(np, attr_name):
            setattr(np, attr_name, target)


def load_frozen_smirk_generator(checkpoint: Dict[str, Any], device: Any) -> Any:
    """Instantiate SMIRK's neural translator, load pretrained weights strictly, and freeze it."""
    from src.smirk_generator import SmirkGenerator

    generator = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5).to(device).eval()
    prefix = 'smirk_generator.'
    weights = {key[len(prefix):]: val for key, val in checkpoint.items() if key.startswith(prefix)}
    if not weights:
        raise ValueError(f'No {prefix!r} weights found in SMIRK checkpoint')
    generator.load_state_dict(weights, strict=True)
    for param in generator.parameters():
        param.requires_grad_(False)
    return generator
