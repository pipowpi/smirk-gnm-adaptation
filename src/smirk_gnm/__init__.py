"""SMIRK-GNM core package.

Submodules:
    - ``smirk_gnm.env``: Environment path resolution and Git provenance (stdlib only).
    - ``smirk_gnm.heatmap``: Pure-stdlib PNG I/O and FLAME vs. GNM error heatmaps.
    - ``smirk_gnm.geometry``: Pure PyTorch/NumPy mesh and alignment utilities.
    - ``smirk_gnm.gnm_encoder``: MobileNetV3-based GNM parameter encoder.
    - ``smirk_gnm.gnm_renderer``: Standalone GNM ``hockey_mask`` adapter for SMIRK's renderer.
    - ``smirk_gnm.losses``: Differentiable losses for two-stage ``GNMEncoder`` training.
    - ``smirk_gnm.dataset``: Preprocessed face-crop dataset and standalone GNM masking helper.
"""
from smirk_gnm.env import git_metadata, load_env_file, resolve_project_paths

__all__ = [
    'git_metadata',
    'load_env_file',
    'resolve_project_paths',
]
