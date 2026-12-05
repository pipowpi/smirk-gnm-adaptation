"""Pure geometry and mesh-math utilities shared across SMIRK-GNM fitting and training."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from smirk_gnm.constants import INTERNAL_MOUTH_GROUPS

# Inner-lip landmark index pairs (upper, lower) in standard 68-landmark topology.
LIP_CONTACT_PAIRS: Tuple[Tuple[int, int], ...] = ((61, 67), (62, 66), (63, 65))


def contact_targets(landmarks: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Clamp inverted canonical-Y inner-lip gaps to their vertical midpoint.

    Neutral FLAME targets can exhibit slightly negative vertical gaps between
    inner upper and lower lip landmarks. Rather than permuting landmark IDs,
    this clamps negative gaps to contact while preserving open gaps and X/Z.

    Args:
        landmarks: Array of shape ``(68, 3)`` in canonical coordinates.

    Returns:
        Tuple of ``(adjusted_landmarks, changes)`` where ``changes`` lists each
        clamped pair and its original signed Y gap.
    """
    target = np.array(landmarks, copy=True)
    changed: List[Dict[str, float]] = []
    for upper, lower in LIP_CONTACT_PAIRS:
        gap = float(target[upper, 1] - target[lower, 1])
        if gap < 0.0:
            midpoint = 0.5 * (target[upper, 1] + target[lower, 1])
            target[upper, 1] = midpoint
            target[lower, 1] = midpoint
            changed.append({'upper': upper, 'lower': lower, 'original_signed_gap': gap})
    return target, changed


def similarity(
    source: np.ndarray,
    target: np.ndarray,
    scaling: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Estimate Umeyama 3D similarity (or rigid) alignment from source to target.

    Computes ``(scale, rotation, translation)`` minimizing
    ``||scale * (source @ rotation.T) + translation - target||_F^2`` with
    ``det(rotation) == +1`` (no reflection).

    Args:
        source: Point set of shape ``(N, 3)``.
        target: Corresponding point set of shape ``(N, 3)``.
        scaling: If ``False``, fix ``scale = 1.0`` (rigid Procrustes).

    Returns:
        Tuple ``(scale, rotation, translation)`` with shapes ``(), (3, 3), (3,)``.
    """
    source_pts = np.asarray(source, dtype=np.float64)
    target_pts = np.asarray(target, dtype=np.float64)
    source_mean = source_pts.mean(axis=0)
    target_mean = target_pts.mean(axis=0)
    centered_source = source_pts - source_mean
    centered_target = target_pts - target_mean

    left_singular, singular_vals, right_singular_t = np.linalg.svd(centered_source.T @ centered_target)
    reflection_fix = np.eye(3)
    reflection_fix[2, 2] = np.sign(np.linalg.det(right_singular_t.T @ left_singular.T))
    rotation = right_singular_t.T @ reflection_fix @ left_singular.T

    if scaling:
        source_energy = float(np.sum(centered_source * centered_source))
        if source_energy <= 0.0:
            raise ValueError('Cannot estimate scale from zero-variance source points')
        scale = float(np.sum(singular_vals * np.diag(reflection_fix)) / source_energy)
    else:
        scale = 1.0

    translation = target_mean - scale * (source_mean @ rotation.T)
    return scale, rotation, translation


def error_stats(deltas: np.ndarray) -> Dict[str, float]:
    """Summarize Euclidean error norms for an ``(..., 3)`` residual array."""
    distances = np.linalg.norm(deltas, axis=-1)
    return {
        'mean': float(distances.mean()),
        'rms': float(np.sqrt(np.mean(distances * distances))),
        'p95': float(np.quantile(distances, 0.95)),
        'max': float(distances.max()),
    }


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute differentiable area-weighted unit vertex normals.

    Args:
        vertices: Vertex coordinates of shape ``(V, 3)``.
        faces: Triangle vertex indices of shape ``(F, 3)`` (dtype ``long``).

    Returns:
        Unit vertex normals of shape ``(V, 3)``.
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)

    normals = torch.zeros_like(vertices)
    normals.index_add_(0, faces[:, 0], face_normals)
    normals.index_add_(0, faces[:, 1], face_normals)
    normals.index_add_(0, faces[:, 2], face_normals)
    return normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def so3_exp(axis_angle: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues map from axis-angle ``(3,)`` to SO(3) ``(3, 3)``.

    Uses a 2nd-order Taylor expansion near ``theta == 0`` to keep gradients
    finite and well-conditioned at the identity rotation.
    """
    theta2 = (axis_angle * axis_angle).sum()
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-6

    coeff_a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    coeff_b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))

    zero = axis_angle.new_zeros(())
    skew = torch.stack([
        torch.stack([zero, -axis_angle[2], axis_angle[1]]),
        torch.stack([axis_angle[2], zero, -axis_angle[0]]),
        torch.stack([-axis_angle[1], axis_angle[0], zero]),
    ])
    eye = torch.eye(3, dtype=axis_angle.dtype, device=axis_angle.device)
    return eye + coeff_a * skew + coeff_b * (skew @ skew)


def get_vertex_group_tensor(model: object, name: str) -> torch.Tensor:
    """Read a GNM vertex group safely whether ``model`` is on CPU or CUDA.

    Upstream ``model.vertex_group(name)`` calls ``np.array(...)`` on the stored
    tensor, which fails once ``model`` has been moved to CUDA.
    """
    if hasattr(model, 'vertex_groups') and hasattr(model, '_vertex_group_names_lookup'):
        group_idx = model._vertex_group_names_lookup[name]
        return torch.as_tensor(model.vertex_groups[group_idx]).detach()
    return torch.as_tensor(model.vertex_group(name)).detach()


def build_skin_exterior_mask(
    model: object,
    exclude_eyes: bool = True,
    exclude_ears: bool = True,
) -> np.ndarray:
    """Return a boolean mask over GNM vertices for exterior facial skin.

    Excludes internal oral cavity groups (mouth sock, tongue, gums, teeth)
    and optionally eyes and ears.
    """
    def _group_cpu(name: str) -> np.ndarray:
        return get_vertex_group_tensor(model, name).cpu().numpy()

    mask = _group_cpu('skin_exterior') > 0.5
    excluded = list(INTERNAL_MOUTH_GROUPS)
    if exclude_eyes:
        excluded.append('eyes')
    if exclude_ears:
        excluded.append('ears')
    for group_name in excluded:
        mask &= _group_cpu(group_name) < 0.5
    return mask
