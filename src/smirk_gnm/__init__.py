"""SMIRK-GNM core package: GNM encoder, truncated GNM renderer, geometry, and env helpers."""
from .env import git_metadata, load_env_file, resolve_project_paths
from .geometry import (
    LIP_CONTACT_PAIRS,
    compute_vertex_normals,
    contact_targets,
    error_stats,
    similarity,
    so3_exp,
)

# GNMEncoder and GNMRenderer depend on timm / SMIRK's Renderer; import lazily or directly.
__all__ = [
    'LIP_CONTACT_PAIRS',
    'compute_vertex_normals',
    'contact_targets',
    'error_stats',
    'git_metadata',
    'load_env_file',
    'resolve_project_paths',
    'similarity',
    'so3_exp',
]
