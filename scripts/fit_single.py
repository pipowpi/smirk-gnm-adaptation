"""Single-image FLAME-to-GNM fitting with normal-aligned surface loss and render refinement.

Fits GNM identity, expression, and alignment parameters to match a FLAME mesh
and its SMIRK render, then evaluates the rendered GNM mesh through the frozen
SMIRK image-to-image translator.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.transform import estimate_transform, warp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.constants import SMIRK_ALBEDO_GRAY, SMIRK_IMAGE_SIZE
from smirk_gnm.runtime import create_face_hull_mask, ensure_numpy2_flame_compat
from smirk_gnm.geometry import (
    build_skin_exterior_mask,
    compute_vertex_normals,
    contact_targets as apply_lip_contact,
    error_stats,
    get_vertex_group_tensor,
    similarity,
    so3_exp,
)

# Landmark index groups in the standard 68-point facial topology.
ANCHOR_LANDMARKS = [27, 30, 36, 39, 42, 45, 48, 54]
HELD_OUT_LANDMARKS = [20, 24, 28, 32, 40, 44, 50, 56, 62, 66]
EXPRESSION_PREFIXES = ('left_eye_region_', 'right_eye_region_', 'lower_face_region_')
EYE_LIP_UPPER_IDS = [37, 38, 43, 44, 61, 62, 63]
EYE_LIP_LOWER_IDS = [41, 40, 47, 46, 67, 66, 65]
OUTER_LIP_IDS = list(range(48, 60))
OUTER_LIP_NEXT_IDS = OUTER_LIP_IDS[1:] + OUTER_LIP_IDS[:1]
FLAME_PARAM_DIMS = (
    ('shape_params', 300),
    ('expression_params', 50),
    ('pose_params', 3),
    ('jaw_params', 3),
    ('eyelid_params', 2),
)


@dataclass
class FlameTargets:
    """Neutral, canonical, and posed FLAME geometry plus rigid global pose."""

    posed_output: Dict[str, torch.Tensor]
    neutral_vertices: np.ndarray
    canonical_vertices: np.ndarray
    posed_vertices: np.ndarray
    neutral_landmarks_raw: torch.Tensor
    neutral_landmarks: torch.Tensor
    canonical_landmarks: torch.Tensor
    pose_rotation: np.ndarray
    pose_translation: np.ndarray
    lip_contact_changes: List[Dict[str, float]]


@dataclass
class SurfaceSelection:
    """Subsampled facial and perioral vertex indices shared between FLAME and GNM."""

    flame_face_ids: np.ndarray
    gnm_face_ids: np.ndarray
    flame_mouth_ids: np.ndarray
    gnm_mouth_ids: np.ndarray


@dataclass
class CorrespondencePairs:
    """Bidirectional nearest-neighbor vertex index pairs passing distance and normal gates."""

    forward_target_ids: np.ndarray
    forward_keep: np.ndarray
    reverse_source_ids: np.ndarray
    reverse_keep: np.ndarray


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Detach a PyTorch tensor and convert it to a CPU NumPy array."""
    return tensor.detach().cpu().numpy()


def to_float_tensor(values: Any) -> torch.Tensor:
    """Convert an array-like object to a float32 PyTorch tensor."""
    return torch.as_tensor(values, dtype=torch.float32)


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON payload with 2-space indentation and a trailing newline."""
    path.write_text(json.dumps(payload, indent=2) + '\n')


def load_flame_params(path: Path) -> Dict[str, torch.Tensor]:
    """Load and validate saved FLAME parameter arrays from an ``.npz`` file."""
    data = np.load(path)
    params: Dict[str, torch.Tensor] = {}
    for key, expected_dim in FLAME_PARAM_DIMS:
        arr = np.asarray(data[key], dtype=np.float32)
        if arr.shape == (expected_dim,):
            arr = arr[None]
        if arr.shape != (1, expected_dim) or not np.isfinite(arr).all():
            raise ValueError(f'{key}: expected finite (1,{expected_dim}), got {arr.shape}')
        params[key] = to_float_tensor(arr)
    if 'cam' in data:
        params['cam'] = to_float_tensor(np.asarray(data['cam']).reshape(1, 3))
    return params


def match_bidirectional_surface(
    gnm_vertices: np.ndarray,
    gnm_normals: np.ndarray,
    target_vertices: np.ndarray,
    target_normals: np.ndarray,
    max_quantile: float,
    max_distance: float,
    min_normal_dot: float,
    allow_normal_fallback: bool = True,
) -> CorrespondencePairs:
    """Compute gated bidirectional nearest-neighbor correspondences between two point sets."""
    dist_fwd, idx_fwd = cKDTree(target_vertices).query(gnm_vertices)
    dist_rev, idx_rev = cKDTree(gnm_vertices).query(target_vertices)

    dot_fwd = (gnm_normals * target_normals[idx_fwd]).sum(axis=-1)
    dot_rev = (gnm_normals[idx_rev] * target_normals).sum(axis=-1)

    dist_ok_fwd = dist_fwd <= min(np.quantile(dist_fwd, max_quantile), max_distance)
    dist_ok_rev = dist_rev <= min(np.quantile(dist_rev, max_quantile), max_distance)

    keep_fwd = np.flatnonzero(dist_ok_fwd & (dot_fwd >= min_normal_dot))
    keep_rev = np.flatnonzero(dist_ok_rev & (dot_rev >= min_normal_dot))

    if allow_normal_fallback and min(len(keep_fwd), len(keep_rev)) < 30:
        keep_fwd = np.flatnonzero(dist_ok_fwd)
        keep_rev = np.flatnonzero(dist_ok_rev)

    return CorrespondencePairs(
        forward_target_ids=idx_fwd,
        forward_keep=keep_fwd,
        reverse_source_ids=idx_rev,
        reverse_keep=keep_rev,
    )


def bidirectional_surface_and_normal_loss(
    gnm_vertices: torch.Tensor,
    gnm_normals: torch.Tensor,
    gnm_indices: np.ndarray,
    target_points: torch.Tensor,
    target_normals: torch.Tensor,
    pairs: CorrespondencePairs,
    scale_norm: torch.Tensor,
    p2plane_weight: float,
    p2point_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute symmetric point-to-plane, point-to-point, and normal-cosine losses."""
    kf = pairs.forward_keep
    jf = pairs.forward_target_ids
    kr = pairs.reverse_keep
    jr = pairs.reverse_source_ids

    diff_fwd = (gnm_vertices[gnm_indices[kf]] - target_points[jf[kf]]) / scale_norm
    norm_target_fwd = target_normals[jf[kf]]
    p2plane_fwd = (diff_fwd * norm_target_fwd).sum(dim=-1).square().mean()
    p2point_fwd = diff_fwd.square().sum(dim=-1).mean()
    normal_fwd = (1.0 - (gnm_normals[gnm_indices[kf]] * norm_target_fwd).sum(dim=-1).clamp(-1.0, 1.0)).mean()

    diff_rev = (gnm_vertices[gnm_indices[jr[kr]]] - target_points[kr]) / scale_norm
    norm_target_rev = target_normals[kr]
    p2plane_rev = (diff_rev * norm_target_rev).sum(dim=-1).square().mean()
    p2point_rev = diff_rev.square().sum(dim=-1).mean()
    normal_rev = (1.0 - (gnm_normals[gnm_indices[jr[kr]]] * norm_target_rev).sum(dim=-1).clamp(-1.0, 1.0)).mean()

    surface_loss = 0.5 * (
        p2plane_weight * (p2plane_fwd + p2plane_rev)
        + p2point_weight * (p2point_fwd + p2point_rev)
    )
    normal_loss = 0.5 * (normal_fwd + normal_rev)
    return surface_loss, normal_loss


def compute_surface_distance_stats(
    gnm_vertices: np.ndarray,
    target_vertices: np.ndarray,
    flame_indices: np.ndarray,
    gnm_indices: np.ndarray,
    gnm_normals: Optional[np.ndarray] = None,
    target_normals: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Report symmetric nearest-vertex distances and unsigned normal angles."""
    dist_g2f, idx_g2f = cKDTree(target_vertices[flame_indices]).query(gnm_vertices[gnm_indices])
    dist_f2g, idx_f2g = cKDTree(gnm_vertices[gnm_indices]).query(target_vertices[flame_indices])
    result = {
        'mean_nearest_vertex': float((dist_g2f.mean() + dist_f2g.mean()) / 2.0),
        'rms_nearest_vertex': float(np.sqrt((np.mean(dist_g2f * dist_g2f) + np.mean(dist_f2g * dist_f2g)) / 2.0)),
    }
    if gnm_normals is not None and target_normals is not None:
        cos_g2f = np.abs((gnm_normals[gnm_indices] * target_normals[flame_indices[idx_g2f]]).sum(axis=-1)).clip(0.0, 1.0)
        cos_f2g = np.abs((gnm_normals[gnm_indices[idx_f2g]] * target_normals[flame_indices]).sum(axis=-1)).clip(0.0, 1.0)
        angles_deg = np.degrees(np.arccos(np.concatenate([cos_g2f, cos_f2g])))
        result['mean_unsigned_normal_angle_deg'] = float(angles_deg.mean())
    return result


class FitterV2:
    """Two-stage FLAME-to-GNM geometric fitter (coarse-to-fine identity, then expression)."""

    def __init__(
        self,
        flame: object,
        gnm: object,
        identity_steps: int = 300,
        expression_steps: int = 350,
        head_dims: int = 170,
        normal_weight: float = 0.15,
        normal_min_dot: float = 0.5,
        p2plane_weight: float = 1.0,
        p2point_weight: float = 0.15,
        tail_prior_mult: float = 4.0,
        refine_alignment: bool = True,
        use_lip_contact: bool = True,
        expression_detail: bool = True,
    ) -> None:
        """Configure Stage 1 (identity/alignment) and Stage 2 (expression) fitting weights."""
        self.flame = flame
        self.gnm = gnm
        self.identity_steps = identity_steps
        self.expression_steps = expression_steps
        self.normal_weight = normal_weight
        self.normal_min_dot = normal_min_dot
        self.p2plane_weight = p2plane_weight
        self.p2point_weight = p2point_weight
        self.tail_prior_mult = tail_prior_mult
        self.refine_alignment = refine_alignment
        self.use_lip_contact = use_lip_contact
        self.expression_detail = expression_detail

        all_head = [idx for idx, name in enumerate(gnm.identity_names) if name.startswith('head_')]
        self.head_dims = min(head_dims, len(all_head))
        self.coarse_dims = min(80, self.head_dims)
        self.fine_dims = max(0, self.head_dims - self.coarse_dims)
        self.head_indices = torch.tensor(all_head[:self.head_dims], dtype=torch.long)
        self.expr_indices = torch.tensor(
            [idx for idx, name in enumerate(gnm.expression_names) if name.startswith(EXPRESSION_PREFIXES)],
            dtype=torch.long,
        )
        self.held_landmarks = list(HELD_OUT_LANDMARKS)
        self.fit_landmarks = [idx for idx in range(17, 68) if idx not in self.held_landmarks]
        self.mouth_fit_landmarks = [idx for idx in self.fit_landmarks if idx >= 48]

        self.skin_mask = build_skin_exterior_mask(gnm, exclude_eyes=True, exclude_ears=True)
        self.flame_faces = torch.as_tensor(flame.faces_tensor, dtype=torch.long)
        self.gnm_faces = torch.as_tensor(gnm.triangles, dtype=torch.long)

    def _extract_flame_targets(self, params: Dict[str, torch.Tensor]) -> FlameTargets:
        """Evaluate FLAME in neutral, canonical, and posed configurations and recover rigid pose."""
        neutral = {key: val.clone() for key, val in params.items()}
        for key in ('expression_params', 'jaw_params', 'eyelid_params', 'pose_params'):
            neutral[key].zero_()

        canonical = {key: val.clone() for key, val in params.items()}
        canonical['pose_params'].zero_()

        # Recover rigid global pose with eyelids zeroed (SMIRK applies eyelid offsets post-skinning).
        clean_canonical = {key: val.clone() for key, val in canonical.items()}
        clean_canonical['eyelid_params'].zero_()
        clean_posed = {key: val.clone() for key, val in params.items()}
        clean_posed['eyelid_params'].zero_()

        with torch.no_grad():
            neutral_out = self.flame(neutral)
            posed_out = self.flame(params)
            clean_canon_out = self.flame(clean_canonical)
            clean_posed_out = self.flame(clean_posed)

        clean_canon_verts = to_numpy(clean_canon_out['vertices'])[0]
        clean_posed_verts = to_numpy(clean_posed_out['vertices'])[0]
        _, pose_rot, pose_trans = similarity(clean_canon_verts, clean_posed_verts, scaling=False)
        rigid_residual = float(np.max(np.linalg.norm(clean_canon_verts @ pose_rot.T + pose_trans - clean_posed_verts, axis=1)))
        if rigid_residual > 1e-5:
            raise RuntimeError(f'Unexpected nonrigid clean pose: {rigid_residual}')

        neutral_lm_raw = to_numpy(neutral_out['landmarks_fan_3d'][0])
        if self.use_lip_contact:
            neutral_lm_adj, lip_changes = apply_lip_contact(neutral_lm_raw)
        else:
            neutral_lm_adj, lip_changes = neutral_lm_raw, []

        posed_verts = to_numpy(posed_out['vertices'])[0]
        canonical_verts = (posed_verts - pose_trans) @ pose_rot
        canonical_lm = (to_numpy(posed_out['landmarks_fan_3d'])[0] - pose_trans) @ pose_rot

        return FlameTargets(
            posed_output=posed_out,
            neutral_vertices=to_numpy(neutral_out['vertices'])[0],
            canonical_vertices=canonical_verts,
            posed_vertices=posed_verts,
            neutral_landmarks_raw=to_float_tensor(neutral_lm_raw),
            neutral_landmarks=to_float_tensor(neutral_lm_adj),
            canonical_landmarks=to_float_tensor(canonical_lm),
            pose_rotation=pose_rot,
            pose_translation=pose_trans,
            lip_contact_changes=lip_changes,
        )

    def _select_surface_indices(
        self,
        neutral_landmarks: np.ndarray,
        initial_gnm_landmarks: np.ndarray,
        flame_neutral_verts: np.ndarray,
        gnm_initial_verts: np.ndarray,
    ) -> SurfaceSelection:
        """Select subsampled facial skin and perioral vertices for surface alignment."""
        xlim = 0.9 * max(abs(neutral_landmarks[0, 0]), abs(neutral_landmarks[16, 0]))
        y_low = neutral_landmarks[8, 1]
        y_high = neutral_landmarks[17:27, 1].max() + 0.03
        z_low = neutral_landmarks[[36, 39, 42, 45], 2].mean() - 0.015

        excluded_boxes = []
        for feature_ids in (list(range(36, 42)), list(range(42, 48)), list(range(48, 68))):
            pts = np.concatenate([neutral_landmarks[feature_ids, :2], initial_gnm_landmarks[feature_ids, :2]])
            excluded_boxes.append((pts.min(axis=0) - 0.004, pts.max(axis=0) + 0.004))

        def crop_face(verts: np.ndarray) -> np.ndarray:
            mask = (
                (np.abs(verts[:, 0]) < xlim)
                & (verts[:, 1] > y_low)
                & (verts[:, 1] < y_high)
                & (verts[:, 2] > z_low)
            )
            for box_low, box_high in excluded_boxes:
                mask &= ~np.all((verts[:, :2] >= box_low) & (verts[:, :2] <= box_high), axis=1)
            return mask

        mouth_pts = np.concatenate([neutral_landmarks[48:68, :2], initial_gnm_landmarks[48:68, :2]])
        mouth_low = mouth_pts.min(axis=0) - np.array([0.012, 0.018])
        mouth_high = mouth_pts.max(axis=0) + np.array([0.012, 0.008])

        def crop_mouth(verts: np.ndarray) -> np.ndarray:
            return np.all((verts[:, :2] >= mouth_low) & (verts[:, :2] <= mouth_high), axis=1) & (verts[:, 2] > z_low)

        rng = np.random.default_rng(42)
        flame_face_ids = np.flatnonzero(crop_face(flame_neutral_verts))
        gnm_face_ids = np.flatnonzero(crop_face(gnm_initial_verts) & self.skin_mask)
        if min(len(flame_face_ids), len(gnm_face_ids)) < 100:
            raise ValueError('Insufficient shared facial points')
        flame_face_ids = np.sort(rng.choice(flame_face_ids, min(1000, len(flame_face_ids)), replace=False))
        gnm_face_ids = np.sort(rng.choice(gnm_face_ids, min(1000, len(gnm_face_ids)), replace=False))

        flame_mouth_ids = np.flatnonzero(crop_mouth(flame_neutral_verts))
        gnm_mouth_ids = np.flatnonzero(crop_mouth(gnm_initial_verts) & self.skin_mask)
        if min(len(flame_mouth_ids), len(gnm_mouth_ids)) >= 30:
            flame_mouth_ids = np.sort(rng.choice(flame_mouth_ids, min(400, len(flame_mouth_ids)), replace=False))
            gnm_mouth_ids = np.sort(rng.choice(gnm_mouth_ids, min(400, len(gnm_mouth_ids)), replace=False))
        else:
            flame_mouth_ids = np.array([], dtype=int)
            gnm_mouth_ids = np.array([], dtype=int)

        return SurfaceSelection(
            flame_face_ids=flame_face_ids,
            gnm_face_ids=gnm_face_ids,
            flame_mouth_ids=flame_mouth_ids,
            gnm_mouth_ids=gnm_mouth_ids,
        )

    def _compute_expression_loss(
        self,
        landmarks: torch.Tensor,
        target_landmarks: torch.Tensor,
        reference_landmarks: torch.Tensor,
        neutral_landmarks_raw: torch.Tensor,
        canonical_landmarks: torch.Tensor,
        scale_norm: torch.Tensor,
        expression: torch.Tensor,
        absolute_loss: torch.Tensor,
        surface_loss: torch.Tensor,
        normal_loss: torch.Tensor,
        mouth_surface_loss: torch.Tensor,
        mouth_normal_loss: torch.Tensor,
    ) -> torch.Tensor:
        """Combine motion, absolute, eye/lip detail, surface, and prior terms for Stage 2."""
        motion_delta = (landmarks - reference_landmarks) - (canonical_landmarks - neutral_landmarks_raw)
        motion_loss = (motion_delta[self.fit_landmarks] / scale_norm).square().sum(dim=-1).mean()
        reg_loss = (0.001 / 150.0) * expression.square().sum()

        if self.expression_detail:
            eyes_loss = ((landmarks[36:48] - target_landmarks[36:48]) / scale_norm).square().sum(dim=-1).mean()
            lips_loss = ((landmarks[48:68] - target_landmarks[48:68]) / scale_norm).square().sum(dim=-1).mean()
            pred_gaps = landmarks[EYE_LIP_UPPER_IDS] - landmarks[EYE_LIP_LOWER_IDS]
            target_gaps = target_landmarks[EYE_LIP_UPPER_IDS] - target_landmarks[EYE_LIP_LOWER_IDS]
            gaps_loss = ((pred_gaps - target_gaps) / scale_norm).square().sum(dim=-1).mean()
            pred_edges = landmarks[OUTER_LIP_NEXT_IDS] - landmarks[OUTER_LIP_IDS]
            target_edges = target_landmarks[OUTER_LIP_NEXT_IDS] - target_landmarks[OUTER_LIP_IDS]
            lip_edges_loss = ((pred_edges - target_edges) / scale_norm).square().sum(dim=-1).mean()
            return (
                0.25 * motion_loss
                + 0.5 * absolute_loss
                + 3.0 * eyes_loss
                + 4.0 * lips_loss
                + 3.0 * gaps_loss
                + 3.0 * lip_edges_loss
                + 0.25 * surface_loss
                + self.normal_weight * normal_loss
                + 0.5 * mouth_surface_loss
                + 0.3 * mouth_normal_loss
                + reg_loss
            )

        mouth_loss = ((landmarks[self.mouth_fit_landmarks] - target_landmarks[self.mouth_fit_landmarks]) / scale_norm).square().sum(dim=-1).mean()
        return (
            motion_loss
            + 0.5 * absolute_loss
            + mouth_loss
            + 0.25 * surface_loss
            + self.normal_weight * normal_loss
            + 0.5 * mouth_surface_loss
            + 0.3 * mouth_normal_loss
            + reg_loss
        )

    def run(
        self,
        params: Dict[str, torch.Tensor],
        output_dir: Path,
        initial_neutral: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Fit GNM identity, alignment, and expression to FLAME parameters and export results."""
        output_dir.mkdir(parents=True, exist_ok=True)
        start_time = time.perf_counter()

        targets = self._extract_flame_targets(params)

        identity_coarse = torch.nn.Parameter(torch.zeros(self.coarse_dims))
        identity_fine = torch.nn.Parameter(torch.zeros(self.fine_dims))
        expression = torch.nn.Parameter(torch.zeros(len(self.expr_indices)))
        rotations = torch.zeros(1, self.gnm.num_joints, 3)
        translation = torch.zeros(1, 3)

        seed = None
        if initial_neutral is not None:
            seed = np.load(initial_neutral)
            if (
                not np.allclose(seed['expression'], 0)
                or not np.allclose(seed['rotations'], 0)
                or not np.allclose(seed['translation'], 0)
            ):
                raise ValueError('Refined neutral initialization must have zero expression, rotation, and translation')
            with torch.no_grad():
                init_vec = to_float_tensor(seed['identity'][0, to_numpy(self.head_indices)])
                identity_coarse.copy_(init_vec[:self.coarse_dims])
                if self.fine_dims > 0:
                    identity_fine.copy_(init_vec[self.coarse_dims:])

        def full_identity() -> torch.Tensor:
            return torch.cat([identity_coarse, identity_fine]) if self.fine_dims > 0 else identity_coarse

        def eval_native_gnm() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ident = torch.zeros(1, self.gnm.identity_dim).index_copy(1, self.head_indices, full_identity()[None])
            expr = torch.zeros(1, self.gnm.expression_dim).index_copy(1, self.expr_indices, expression[None])
            verts, landmarks = self.gnm.vertices_and_landmarks(
                self.gnm.LANDMARK_TYPE,
                identity=ident,
                expression=expr,
                rotations=rotations,
                translation=translation,
            )
            return ident, expr, verts[0], landmarks[0]

        with torch.no_grad():
            _, _, _, init_gnm_landmarks = eval_native_gnm()

        if seed is None:
            base_scale, base_rot, base_trans = similarity(
                to_numpy(init_gnm_landmarks)[ANCHOR_LANDMARKS],
                to_numpy(targets.neutral_landmarks)[ANCHOR_LANDMARKS],
            )
        else:
            base_scale = float(seed['scale'])
            base_rot = seed['canonical_rotation']
            base_trans = seed['canonical_translation']

        base_rot_t = to_float_tensor(base_rot)
        base_trans_t = to_float_tensor(base_trans)
        log_scale = torch.nn.Parameter(torch.zeros(()))
        rot_delta = torch.nn.Parameter(torch.zeros(3))
        trans_delta = torch.nn.Parameter(torch.zeros(3))

        def current_alignment() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Clamp log-scale residual so alignment refinement cannot absorb shape scale.
            eff_scale = base_scale * torch.exp(log_scale.clamp(-0.2, 0.2))
            eff_rot = so3_exp(rot_delta) @ base_rot_t
            eff_trans = base_trans_t + trans_delta
            return eff_scale, eff_rot, eff_trans

        def eval_aligned_gnm() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ident, expr, native_verts, native_lm = eval_native_gnm()
            eff_scale, eff_rot, eff_trans = current_alignment()
            aligned_verts = eff_scale * (native_verts @ eff_rot.T) + eff_trans
            aligned_lm = eff_scale * (native_lm @ eff_rot.T) + eff_trans
            return ident, expr, native_verts, aligned_verts, aligned_lm

        with torch.no_grad():
            _, _, _, initial_verts_t, initial_lm_t = eval_aligned_gnm()
        initial_lm = to_numpy(initial_lm_t).copy()
        initial_verts = to_numpy(initial_verts_t).copy()

        interocular_norm = torch.linalg.vector_norm(
            targets.neutral_landmarks[36] - targets.neutral_landmarks[45]
        ).detach()
        if interocular_norm < 1e-6:
            raise ValueError('Degenerate landmark scale')

        selection = self._select_surface_indices(
            to_numpy(targets.neutral_landmarks),
            initial_lm,
            targets.neutral_vertices,
            initial_verts,
        )

        # Penalize high-frequency identity tail components more strongly to prevent overfitting.
        prior_weights = torch.ones(self.head_dims)
        if self.fine_dims > 0:
            prior_weights[self.coarse_dims:] = self.tail_prior_mult

        histories: Dict[str, List[float]] = {}

        def run_stage(
            stage_name: str,
            steps: int,
            param_groups: List[Dict[str, Any]],
            target_vertices_np: np.ndarray,
            target_landmarks: torch.Tensor,
            reference_landmarks: Optional[torch.Tensor] = None,
            lr_min_ratio: float = 0.1,
        ) -> None:
            optimizer = torch.optim.Adam(param_groups)
            min_lr = min(group['lr'] for group in param_groups) * lr_min_ratio
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, steps), eta_min=min_lr
            )

            target_verts_t = to_float_tensor(target_vertices_np)
            target_face_pts = target_verts_t[selection.flame_face_ids]
            target_normals_all = compute_vertex_normals(target_verts_t, self.flame_faces).detach()
            target_face_normals = target_normals_all[selection.flame_face_ids]
            target_face_normals_np = to_numpy(target_face_normals)

            use_mouth_surface = (
                not stage_name.startswith('identity')
                and len(selection.flame_mouth_ids) >= 30
                and len(selection.gnm_mouth_ids) >= 30
            )
            if use_mouth_surface:
                target_mouth_pts = target_verts_t[selection.flame_mouth_ids]
                target_mouth_normals = target_normals_all[selection.flame_mouth_ids]
                target_mouth_normals_np = to_numpy(target_mouth_normals)

            variables = [param for group in param_groups for param in group['params']]
            history: List[float] = []
            face_pairs: Optional[CorrespondencePairs] = None
            mouth_pairs: Optional[CorrespondencePairs] = None

            for step in range(steps + 1):
                optimizer.zero_grad()
                _, _, _, aligned_verts, aligned_lm = eval_aligned_gnm()
                gnm_normals_all = compute_vertex_normals(aligned_verts, self.gnm_faces)

                if step % 10 == 0:
                    verts_np = to_numpy(aligned_verts)
                    normals_np = to_numpy(gnm_normals_all)
                    face_pairs = match_bidirectional_surface(
                        verts_np[selection.gnm_face_ids],
                        normals_np[selection.gnm_face_ids],
                        target_vertices_np[selection.flame_face_ids],
                        target_face_normals_np,
                        max_quantile=0.8,
                        max_distance=0.04,
                        min_normal_dot=self.normal_min_dot,
                        allow_normal_fallback=True,
                    )
                    if min(len(face_pairs.forward_keep), len(face_pairs.reverse_keep)) < 30:
                        raise ValueError('Too few valid surface pairs')

                    if use_mouth_surface:
                        mouth_pairs = match_bidirectional_surface(
                            verts_np[selection.gnm_mouth_ids],
                            normals_np[selection.gnm_mouth_ids],
                            target_vertices_np[selection.flame_mouth_ids],
                            target_mouth_normals_np,
                            max_quantile=0.75,
                            max_distance=0.02,
                            min_normal_dot=0.65,
                            allow_normal_fallback=False,
                        )

                assert face_pairs is not None
                surface_loss, normal_loss = bidirectional_surface_and_normal_loss(
                    aligned_verts,
                    gnm_normals_all,
                    selection.gnm_face_ids,
                    target_face_pts,
                    target_face_normals,
                    face_pairs,
                    interocular_norm,
                    self.p2plane_weight,
                    self.p2point_weight,
                )
                absolute_loss = (
                    (aligned_lm[self.fit_landmarks] - target_landmarks[self.fit_landmarks]) / interocular_norm
                ).square().sum(dim=-1).mean()

                if stage_name.startswith('identity'):
                    id_vec = full_identity()
                    reg_loss = (0.001 / 30.0) * (prior_weights * id_vec.square()).sum()
                    align_reg = 0.01 * (log_scale.square() + rot_delta.square().sum() + trans_delta.square().sum())
                    loss = absolute_loss + surface_loss + self.normal_weight * normal_loss + reg_loss + align_reg
                else:
                    mouth_surf_loss = aligned_verts.new_zeros(())
                    mouth_norm_loss = aligned_verts.new_zeros(())
                    if (
                        use_mouth_surface
                        and mouth_pairs is not None
                        and min(len(mouth_pairs.forward_keep), len(mouth_pairs.reverse_keep)) >= 15
                    ):
                        mouth_surf_loss, mouth_norm_loss = bidirectional_surface_and_normal_loss(
                            aligned_verts,
                            gnm_normals_all,
                            selection.gnm_mouth_ids,
                            target_mouth_pts,
                            target_mouth_normals,
                            mouth_pairs,
                            interocular_norm,
                            p2plane_weight=1.0,
                            p2point_weight=0.15,
                        )
                    assert reference_landmarks is not None
                    loss = self._compute_expression_loss(
                        aligned_lm,
                        target_landmarks,
                        reference_landmarks,
                        targets.neutral_landmarks_raw,
                        targets.canonical_landmarks,
                        interocular_norm,
                        expression,
                        absolute_loss,
                        surface_loss,
                        normal_loss,
                        mouth_surf_loss,
                        mouth_norm_loss,
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite loss in stage {stage_name}')
                history.append(float(loss.detach()))
                if step % 100 == 0 or step == steps:
                    print(
                        f'  {stage_name} {step}/{steps}: '
                        f'total={history[-1]:.6f} norm={float(normal_loss.detach()):.4f}',
                        flush=True,
                    )
                if step < steps:
                    loss.backward()
                    if any(param.grad is None or not torch.isfinite(param.grad).all() for param in variables):
                        raise RuntimeError(f'Invalid parameter gradient in stage {stage_name}')
                    torch.nn.utils.clip_grad_norm_(variables, 5.0)
                    optimizer.step()
                    scheduler.step()
            histories[stage_name] = history

        # Stage 1: Coarse-to-fine identity plus optional alignment refinement.
        expression.requires_grad_(False)
        if seed is None:
            align_params = [log_scale, rot_delta, trans_delta]
            for param in align_params:
                param.requires_grad_(self.refine_alignment)

            if self.fine_dims > 0:
                coarse_steps = max(1, self.identity_steps // 2)
                fine_steps = max(1, self.identity_steps - coarse_steps)
                identity_fine.requires_grad_(False)
                groups_coarse = [{'params': [identity_coarse], 'lr': 0.03}]
                if self.refine_alignment:
                    groups_coarse.append({'params': align_params, 'lr': 1e-3})
                run_stage('identity_coarse', coarse_steps, groups_coarse, targets.neutral_vertices, targets.neutral_landmarks)

                identity_fine.requires_grad_(True)
                groups_fine = [
                    {'params': [identity_coarse], 'lr': 0.015},
                    {'params': [identity_fine], 'lr': 0.015},
                ]
                if self.refine_alignment:
                    groups_fine.append({'params': align_params, 'lr': 5e-4})
                run_stage('identity_fine', fine_steps, groups_fine, targets.neutral_vertices, targets.neutral_landmarks)
            else:
                groups_id = [{'params': [identity_coarse], 'lr': 0.03}]
                if self.refine_alignment:
                    groups_id.append({'params': align_params, 'lr': 1e-3})
                run_stage('identity_coarse', self.identity_steps, groups_id, targets.neutral_vertices, targets.neutral_landmarks)

        # Stage 2: Freeze identity and alignment, optimize expression.
        identity_coarse.requires_grad_(False)
        identity_fine.requires_grad_(False)
        for param in (log_scale, rot_delta, trans_delta):
            param.requires_grad_(False)
        expression.requires_grad_(True)

        with torch.no_grad():
            _, _, _, neutral_gnm_verts, neutral_gnm_lm = eval_aligned_gnm()
            neutral_gnm_verts = neutral_gnm_verts.clone()
            neutral_gnm_lm = neutral_gnm_lm.clone()

        run_stage(
            'expression',
            self.expression_steps,
            [{'params': [expression], 'lr': 0.03}],
            targets.canonical_vertices,
            targets.canonical_landmarks,
            reference_landmarks=neutral_gnm_lm,
        )

        with torch.no_grad():
            ident_final, expr_final, native_verts, canonical_gnm_verts, canonical_gnm_lm = eval_aligned_gnm()
            eff_scale, eff_rot, eff_trans = current_alignment()
            final_scale = float(eff_scale.item())
            final_rot = to_numpy(eff_rot)
            final_trans = to_numpy(eff_trans)
            gnm_normals_final = to_numpy(compute_vertex_normals(canonical_gnm_verts, self.gnm_faces))
            flame_normals_final = to_numpy(
                compute_vertex_normals(to_float_tensor(targets.canonical_vertices), self.flame_faces)
            )

        pose_residual = float(
            np.max(np.linalg.norm(
                targets.canonical_vertices @ targets.pose_rotation.T + targets.pose_translation - targets.posed_vertices,
                axis=1,
            ))
        )
        if pose_residual > 1e-5:
            raise RuntimeError(f'Global pose is not rigid as assumed: {pose_residual}')

        world_rot = targets.pose_rotation @ final_rot
        world_trans = final_trans @ targets.pose_rotation.T + targets.pose_translation
        world_verts = final_scale * to_numpy(native_verts) @ world_rot.T + world_trans
        np.testing.assert_allclose(
            world_verts,
            to_numpy(canonical_gnm_verts) @ targets.pose_rotation.T + targets.pose_translation,
            atol=2e-6,
        )

        gnm_faces_np = to_numpy(self.gnm.triangles)
        flame_faces_np = to_numpy(self.flame.faces_tensor)

        np.savez(
            output_dir / 'gnm_params.npz',
            identity=to_numpy(ident_final),
            expression=to_numpy(expr_final),
            rotations=to_numpy(rotations),
            translation=to_numpy(translation),
            scale=final_scale,
            rotation=world_rot,
            alignment_translation=world_trans,
            canonical_rotation=final_rot,
            canonical_translation=final_trans,
            pose_rotation=targets.pose_rotation,
            pose_translation=targets.pose_translation,
        )
        np.savez(output_dir / 'flame_params.npz', **{key: to_numpy(val) for key, val in params.items()})
        for mesh_name, verts_exp, faces_exp in (('flame', targets.posed_vertices, flame_faces_np), ('gnm', world_verts, gnm_faces_np)):
            trimesh.Trimesh(vertices=verts_exp, faces=faces_exp, process=False).export(output_dir / f'{mesh_name}.ply')

        np.savez(
            output_dir / 'geometry.npz',
            flame_canonical=targets.canonical_vertices,
            gnm_canonical=to_numpy(canonical_gnm_verts),
            flame_neutral=targets.neutral_vertices,
            gnm_neutral=to_numpy(neutral_gnm_verts),
            flame_landmarks=to_numpy(targets.canonical_landmarks),
            gnm_landmarks=to_numpy(canonical_gnm_lm),
            gnm_world=world_verts,
        )
        np.savez(
            output_dir / 'surface_selection.npz',
            flame_indices=selection.flame_face_ids,
            gnm_indices=selection.gnm_face_ids,
        )

        neutral_lm_raw_np = to_numpy(targets.neutral_landmarks_raw)
        canonical_lm_np = to_numpy(targets.canonical_landmarks)
        report = {
            'version': 'fit_pipeline_v2',
            'seconds': time.perf_counter() - start_time,
            'units': 'Native FLAME coordinates',
            'identity_components': self.head_dims,
            'coarse_dims': self.coarse_dims,
            'fine_dims': self.fine_dims,
            'expression_components': len(self.expr_indices),
            'normal_weight': self.normal_weight,
            'normal_min_dot': self.normal_min_dot,
            'p2plane_weight': self.p2plane_weight,
            'p2point_weight': self.p2point_weight,
            'tail_prior_mult': self.tail_prior_mult,
            'refine_alignment': self.refine_alignment,
            'lip_contact_applied': targets.lip_contact_changes,
            'expression_detail': self.expression_detail,
            'aligned_neutral_landmarks': error_stats(initial_lm[17:] - neutral_lm_raw_np[17:]),
            'fitted_neutral_landmarks': error_stats(to_numpy(neutral_gnm_lm)[17:] - neutral_lm_raw_np[17:]),
            'target_landmarks_before_expression': error_stats(to_numpy(neutral_gnm_lm - targets.canonical_landmarks)[17:]),
            'target_landmarks_after_expression': error_stats(to_numpy(canonical_gnm_lm - targets.canonical_landmarks)[17:]),
            'mouth_after_expression': error_stats(to_numpy(canonical_gnm_lm - targets.canonical_landmarks)[48:68]),
            'eyes_after_expression': error_stats(to_numpy(canonical_gnm_lm - targets.canonical_landmarks)[36:48]),
            'target_surface_after_expression': compute_surface_distance_stats(
                to_numpy(canonical_gnm_verts),
                targets.canonical_vertices,
                selection.flame_face_ids,
                selection.gnm_face_ids,
                gnm_normals_final,
                flame_normals_final,
            ),
            'identity_norm': float(ident_final.norm()),
            'expression_norm': float(expr_final.norm()),
            'pose_recovery_max_error': pose_residual,
            'saved_mesh_reproduction_checked': True,
        }
        write_json(output_dir / 'fit_report.json', report)
        write_json(output_dir / 'loss_history.json', histories)
        return {
            'params': params,
            'flame_output': targets.posed_output,
            'world_vertices': to_float_tensor(world_verts)[None],
            'canonical_vertices': to_numpy(canonical_gnm_verts),
            'target_canonical': targets.canonical_vertices,
            'report': report,
            'faces': gnm_faces_np,
            'neutral_gnm': to_numpy(neutral_gnm_verts),
            'neutral_flame': targets.neutral_vertices,
        }


def build_gnm_face_colors(gnm: object, faces: torch.Tensor) -> torch.Tensor:
    """Build SMIRK's neutral gray (180/255) per-face vertex color tensor for GNM."""
    from src.renderer.util import face_vertices

    colors = torch.full((1, len(gnm.template_vertex_positions), 3), SMIRK_ALBEDO_GRAY)
    return face_vertices(colors, faces)


def select_gnm_render_faces(
    gnm: object,
    all_faces: np.ndarray,
    hockey_mask: bool = False,
    raw_triangle_mask: bool = False,
    neutral_flame: Optional[np.ndarray] = None,
    neutral_gnm: Optional[np.ndarray] = None,
    flame_final_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Select GNM front-face triangles for SMIRK-compatible rendering."""
    if hockey_mask:
        keep = get_vertex_group_tensor(gnm, 'hockey_mask').cpu().numpy() > 0.5
        mask_mode = 'standalone_gnm_hockey_mask'
    elif raw_triangle_mask:
        assert neutral_flame is not None and neutral_gnm is not None and flame_final_mask is not None
        distances, nearest = cKDTree(neutral_flame).query(neutral_gnm)
        face_set = np.zeros(len(neutral_flame), dtype=bool)
        face_set[np.asarray(flame_final_mask)] = True
        skin = build_skin_exterior_mask(gnm, exclude_eyes=False, exclude_ears=False)
        keep = skin & face_set[nearest] & (distances < 0.025)
        mask_mode = 'nearest_neighbor_triangle_transfer'
    else:
        keep = build_skin_exterior_mask(gnm, exclude_eyes=True, exclude_ears=True)
        mask_mode = 'broad_skin_exterior_flame_silhouette'

    selected = all_faces[np.all(keep[all_faces], axis=1)]
    if len(selected) < 100:
        raise ValueError(f'Too few GNM rendering faces selected ({len(selected)})')
    return selected, mask_mode


def build_mouth_roi_mask(
    target_landmarks: torch.Tensor,
    cam: torch.Tensor,
    ref_mask: torch.Tensor,
) -> torch.Tensor:
    """Build a 224x224 binary mask covering the projected mouth and chin region."""
    from src.renderer.util import batch_orth_proj

    with torch.no_grad():
        projected = batch_orth_proj(target_landmarks[:, 48:68], cam)[0, :, :2]
        projected = projected * projected.new_tensor([1.0, -1.0])
        pixels = (projected + 1.0) * (SMIRK_IMAGE_SIZE / 2.0)
        x0 = max(0, int(pixels[:, 0].min().item()) - 18)
        x1 = min(SMIRK_IMAGE_SIZE, int(pixels[:, 0].max().item()) + 18)
        y0 = max(0, int(pixels[:, 1].min().item()) - 12)
        y1 = min(SMIRK_IMAGE_SIZE, int(pixels[:, 1].max().item()) + 24)
        roi = torch.zeros((1, 1, SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), dtype=torch.float32)
        roi[:, :, y0:y1, x0:x1] = 1.0
        return roi * ref_mask[:, None]


def compute_shading_gradient_l1(
    rendered: torch.Tensor,
    reference: torch.Tensor,
    pixel_weights: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute weighted spatial gradient L1 inside the rendered face mask."""
    gx_pred = rendered[:, :, :, 1:] - rendered[:, :, :, :-1]
    gx_ref = reference[:, :, :, 1:] - reference[:, :, :, :-1]
    wx = pixel_weights[:, :, :, 1:] * mask[:, :, :, :-1]

    gy_pred = rendered[:, :, 1:, :] - rendered[:, :, :-1, :]
    gy_ref = reference[:, :, 1:, :] - reference[:, :, :-1, :]
    wy = pixel_weights[:, :, 1:, :] * mask[:, :, :-1, :]

    grad_x = ((gx_pred - gx_ref).abs() * wx).sum() / (3.0 * wx.sum().clamp_min(1.0))
    grad_y = ((gy_pred - gy_ref).abs() * wy).sum() / (3.0 * wy.sum().clamp_min(1.0))
    return 0.5 * (grad_x + grad_y)


def render_refine_stage3(
    result: Dict[str, Any],
    renderer: object,
    gnm: object,
    output_dir: Path,
    steps: int = 100,
    mouth_boost: float = 3.0,
    grad_weight: float = 0.8,
    hockey_mask: bool = False,
    render_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Optional Stage 3: mouth-ROI boosted render L1 plus shading-gradient refinement."""
    device = render_device or torch.device('cpu')
    saved = dict(np.load(output_dir / 'gnm_params.npz'))
    flame_params = result['params']
    cam_dev = flame_params['cam'].to(device)
    with torch.no_grad():
        target_verts = result['flame_output']['vertices'].detach().to(device)
        ref_img = renderer(target_verts, cam_dev)['rendered_img'].detach().cpu()
    ref_mask = (ref_img.abs().sum(dim=1) > 0).float()

    selected_faces, _ = select_gnm_render_faces(
        gnm, np.asarray(gnm.triangles), hockey_mask=hockey_mask
    )
    faces_tensor = torch.as_tensor(selected_faces, dtype=torch.long)[None]

    gnm_renderer = copy.deepcopy(renderer).to(device)
    gnm_renderer.render_full_head = True
    gnm_renderer.faces = faces_tensor.to(device)
    gnm_renderer.face_colors = build_gnm_face_colors(gnm, faces_tensor).to(device)

    rotation = to_float_tensor(saved['rotation'])
    offset = to_float_tensor(saved['alignment_translation'])
    scale = float(saved['scale'])
    ident0 = to_float_tensor(saved['identity'])
    expr0 = to_float_tensor(saved['expression'])
    rot0 = to_float_tensor(saved['rotations'])
    trans = to_float_tensor(saved['translation'])

    head_ids = torch.tensor(
        [idx for idx, name in enumerate(gnm.identity_names) if name.startswith('head_')],
        dtype=torch.long,
    )
    expr_ids = torch.tensor(
        [idx for idx, name in enumerate(gnm.expression_names) if name.startswith(EXPRESSION_PREFIXES)],
        dtype=torch.long,
    )

    delta_ident = torch.zeros(1, len(head_ids), requires_grad=True)
    delta_expr = torch.zeros(1, len(expr_ids), requires_grad=True)
    delta_rot = torch.zeros_like(rot0, requires_grad=True)
    head_joint_mask = torch.zeros_like(rot0)
    head_joint_mask[:, list(gnm.joint_names).index('head')] = 1.0

    def evaluate() -> Tuple[torch.Tensor, ...]:
        ident = ident0.clone()
        ident[:, head_ids] = ident[:, head_ids] + delta_ident
        expr = expr0.clone()
        expr[:, expr_ids] = expr[:, expr_ids] + delta_expr
        rot = rot0 + delta_rot * head_joint_mask
        verts, landmarks = gnm.vertices_and_landmarks(
            gnm.LANDMARK_TYPE, identity=ident, expression=expr, rotations=rot, translation=trans
        )
        world_verts = scale * verts @ rotation.T + offset
        world_lm = scale * landmarks @ rotation.T + offset
        rendered_img = gnm_renderer(world_verts.to(device), cam_dev)['rendered_img'].cpu()
        if not hockey_mask:
            rendered_img = rendered_img * ref_mask[:, None]
        return rendered_img, world_verts, world_lm, ident, expr, rot

    target_lm = result['flame_output']['landmarks_fan_3d'].detach()
    if target_lm.ndim == 2:
        target_lm = target_lm[None]
    lm_weights = torch.ones(68)
    lm_weights[:17] = 0.25
    lm_weights[48:68] = 2.0
    mouth_roi = build_mouth_roi_mask(target_lm, flame_params['cam'], ref_mask)

    initial_state = evaluate()
    initial_lmk = float(((((initial_state[2] - target_lm) / 0.06).square().sum(dim=-1)) * lm_weights).mean().detach())
    regions = {'nose': slice(27, 36), 'mouth': slice(48, 68)}
    region_baselines = {
        name: float((initial_state[2][:, idx] - target_lm[:, idx]).norm(dim=-1).mean().detach())
        for name, idx in regions.items()
    }

    def compute_objective(state: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        img, _, lm, ident, expr, rot = state
        mask = ((img.detach().abs().sum(dim=1) > 0) | (ref_mask > 0)).float()[:, None]
        pixel_weights = mask * (1.0 + mouth_boost * mouth_roi)
        render_l1 = ((img - ref_img).abs() * pixel_weights).sum() / (3.0 * pixel_weights.sum().clamp_min(1.0))
        mouth_l1 = ((img - ref_img).abs() * mouth_roi).sum() / (3.0 * mouth_roi.sum().clamp_min(1.0))
        grad_l1 = compute_shading_gradient_l1(img, ref_img, pixel_weights, mask)

        lmk_mse = (((lm - target_lm) / 0.06).square().sum(dim=-1) * lm_weights).mean()
        reg_loss = (
            (ident - ident0).square().mean()
            + (expr - expr0).square().mean()
            + (rot - rot0).square().mean()
        )
        # Penalize landmark drift above the Stage 2 fit so shading refinement stays geometrically anchored.
        drift_penalty = torch.relu(lmk_mse - initial_lmk)
        region_errs = {
            name: (lm[:, idx] - target_lm[:, idx]).norm(dim=-1).mean()
            for name, idx in regions.items()
        }
        ratios = torch.stack([region_errs[name] / max(region_baselines[name], 1e-8) for name in regions])
        region_loss = 0.01 * ratios.sum() + 0.5 * torch.relu(ratios - 1.0).square().sum()

        total = render_l1 + grad_weight * grad_l1 + 3.0 * lmk_mse + 10.0 * drift_penalty + 0.001 * reg_loss + region_loss
        metrics = {
            'total': float(total.item()),
            'render_l1': float(render_l1.item()),
            'mouth_render_l1': float(mouth_l1.item()),
            'grad_l1': float(grad_l1.item()),
            'lmk_mse': float(lmk_mse.item()),
            **{f'{name}_err': float(val.item()) for name, val in region_errs.items()},
        }
        return total, metrics

    optimizer = torch.optim.Adam([
        {'params': [delta_ident], 'lr': 0.006},
        {'params': [delta_expr], 'lr': 0.005},
        {'params': [delta_rot], 'lr': 0.0002},
    ])
    best_total = float('inf')
    best_deltas = [torch.zeros_like(param) for param in (delta_ident, delta_expr, delta_rot)]
    best_step = 0
    feasible_steps = 0

    for step in range(steps + 1):
        optimizer.zero_grad()
        state = evaluate()
        loss, metrics = compute_objective(state)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite render refinement loss')
        feasible = all(metrics[f'{name}_err'] <= region_baselines[name] + 1e-10 for name in regions)
        feasible_steps += int(feasible)
        if feasible and metrics['total'] < best_total:
            best_total = metrics['total']
            best_step = step
            best_deltas = [param.detach().clone() for param in (delta_ident, delta_expr, delta_rot)]
        if step % 20 == 0 or step == steps:
            print(f'  render_refine {step}/{steps}: l1={metrics["render_l1"]:.5f} feasible={feasible}', flush=True)
        if step < steps:
            loss.backward()
            torch.nn.utils.clip_grad_norm_([delta_ident, delta_expr, delta_rot], 1.0)
            optimizer.step()

    with torch.no_grad():
        for param, best_val in zip((delta_ident, delta_expr, delta_rot), best_deltas):
            param.copy_(best_val)
        final_state = evaluate()
        world_verts_np = final_state[1][0].cpu().numpy()
        saved['identity'] = final_state[3].cpu().numpy()
        saved['expression'] = final_state[4].cpu().numpy()
        saved['rotations'] = final_state[5].cpu().numpy()
        np.savez(output_dir / 'gnm_params.npz', **saved)
        trimesh.Trimesh(vertices=world_verts_np, faces=result['faces'], process=False).export(output_dir / 'gnm.ply')
        result['world_vertices'] = final_state[1].detach().cpu()

    _, init_metrics = compute_objective([item.detach() for item in initial_state])
    _, final_metrics = compute_objective([item.detach() for item in final_state])
    refine_report = {
        'steps': steps,
        'selected_step': best_step,
        'feasible_steps': feasible_steps,
        'initial': init_metrics,
        'final': final_metrics,
    }
    write_json(output_dir / 'render_refine_report.json', refine_report)
    return refine_report


def crop_face_image(path: Path, run_mediapipe: Any) -> Tuple[torch.Tensor, np.ndarray]:
    """Detect face landmarks with MediaPipe and warp to a 224x224 RGB crop."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    landmarks = run_mediapipe(image)
    if landmarks is None:
        raise ValueError(f'No face detected: {path}')
    landmarks = landmarks[:, :2]
    left, top = landmarks.min(axis=0)
    right, bottom = landmarks.max(axis=0)
    crop_size = int(((right - left + bottom - top) / 2.0) * 1.4)
    center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
    src_pts = np.array([
        [center_x - crop_size / 2.0, center_y - crop_size / 2.0],
        [center_x - crop_size / 2.0, center_y + crop_size / 2.0],
        [center_x + crop_size / 2.0, center_y - crop_size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    transform = estimate_transform('similarity', src_pts, dst_pts)
    warped = warp(image, transform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), preserve_range=True).astype(np.uint8)
    warped_lm = (transform.params @ np.column_stack([landmarks, np.ones(len(landmarks))]).T).T[:, :2]
    rgb_tensor = to_float_tensor(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None] / 255.0
    return rgb_tensor, warped_lm


def save_rgb_tensor(path: Path, tensor: torch.Tensor) -> None:
    """Save a ``(1, 3, H, W)`` float tensor in ``[0, 1]`` as an 8-bit RGB PNG."""
    pixels = to_numpy(tensor)[0].transpose(1, 2, 0)
    Image.fromarray(np.uint8(np.clip(pixels, 0.0, 1.0) * 255.0)).save(path)


def translator_test(
    result: Dict[str, Any],
    image: torch.Tensor,
    landmarks_2d: np.ndarray,
    renderer: object,
    generator: object,
    gnm: object,
    flame: object,
    output_dir: Path,
    masking: Any,
    create_mask: Any,
    face_vertices: Any,
    raw_triangle_mask: bool = False,
    hockey_mask: bool = False,
    render_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Render fitted GNM mesh and compare frozen SMIRK translator output against FLAME."""
    device = render_device or torch.device('cpu')
    with torch.no_grad():
        cam_dev = result['params']['cam'].to(device)
        baseline = renderer(result['flame_output']['vertices'].to(device), cam_dev)
        ref_img = baseline['rendered_img'].cpu()
        ref_mask = (ref_img.abs().sum(dim=1, keepdim=True) > 0).float()

        selected_faces, mask_mode = select_gnm_render_faces(
            gnm,
            result['faces'],
            hockey_mask=hockey_mask,
            raw_triangle_mask=raw_triangle_mask,
            neutral_flame=result['neutral_flame'],
            neutral_gnm=result['neutral_gnm'],
            flame_final_mask=getattr(renderer, 'final_mask', None),
        )
        gnm_renderer = copy.deepcopy(renderer).to(device)
        gnm_renderer.render_full_head = True
        faces_tensor = torch.tensor(selected_faces, dtype=torch.long)[None]
        gnm_renderer.faces = faces_tensor.to(device)
        colors = torch.full_like(result['world_vertices'], SMIRK_ALBEDO_GRAY)
        gnm_renderer.face_colors = face_vertices(colors, faces_tensor).to(device)
        rendered_raw = gnm_renderer(result['world_vertices'].to(device), cam_dev)['rendered_img'].cpu()
        rendered = rendered_raw if (hockey_mask or raw_triangle_mask) else rendered_raw * ref_mask

        torch.manual_seed(42)
        np.random.seed(42)
        hull = torch.from_numpy(create_mask(landmarks_2d, (SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE))).float().unsqueeze(0)
        render_mask = 1.0 - (ref_img == 0).all(dim=1, keepdim=True).float()
        points, _ = masking.mesh_based_mask_uniform_faces(
            baseline['transformed_vertices'].cpu(),
            flame_faces=flame.faces_tensor,
            face_probabilities=masking.load_probabilities_per_FLAME_triangle(),
            mask_ratio=0.05,
        )
        point_mask = torch.zeros_like(render_mask)
        sign = torch.randint(0, 2, (points.size(0),)) * 2 - 1
        scale_rand = torch.rand((points.size(0),)) * 4 + 1
        bound = (points.size(1) * 0.2 * (scale_rand ** sign)).long()
        for idx in range(points.size(0)):
            point_mask[idx, :, points[idx, :bound[idx], 1], points[idx, :bound[idx], 0]] = 1
        masked_input = masking.masking(image, hull, image * point_mask, 10, rendered_mask=render_mask)

        rec_flame = generator(torch.cat([ref_img, masked_input], dim=1).to(device)).cpu()
        rec_gnm = generator(torch.cat([rendered, masked_input], dim=1).to(device)).cpu()

        for name, img_tensor in (
            ('input', image),
            ('masked_input', masked_input),
            ('flame_render', ref_img),
            ('gnm_render', rendered),
            ('flame_reconstruction', rec_flame),
            ('gnm_reconstruction', rec_gnm),
        ):
            save_rgb_tensor(output_dir / f'{name}.png', img_tensor)

        def image_mae(pred: torch.Tensor, region: Optional[torch.Tensor] = None) -> float:
            delta = (pred - image).abs()
            if region is None:
                return float(delta.mean())
            return float((delta * region).sum() / (region.sum() * 3.0).clamp_min(1.0))

        gnm_cov = rendered_raw.abs().sum(dim=1, keepdim=True) > 0
        target_cov = ref_mask > 0
        silhouette_iou = float((gnm_cov & target_cov).sum() / (gnm_cov | target_cov).sum().clamp_min(1))
        report = {
            'render_mask_mode': mask_mode,
            'silhouette_iou': silhouette_iou,
            'flame_full_image_mae': image_mae(rec_flame),
            'gnm_full_image_mae': image_mae(rec_gnm),
            'flame_hull_mae': image_mae(rec_flame, hull),
            'gnm_hull_mae': image_mae(rec_gnm, hull),
            'reconstruction_difference_mae': float((rec_gnm - rec_flame).abs().mean()),
            'reconstruction_vs_flame_face_mae': float(
                ((rec_gnm - rec_flame).abs() * ref_mask).sum() / (3.0 * ref_mask.sum().clamp_min(1.0))
            ),
            'render_difference_mae': float((rendered - ref_img).abs().mean()),
            'render_face_mae': float(
                ((rendered - ref_img).abs() * ref_mask).sum() / (3.0 * ref_mask.sum().clamp_min(1.0))
            ),
            'target_missing_pixels': int((target_cov & ~gnm_cov).sum()),
            'gnm_render_faces': len(selected_faces),
        }
        write_json(output_dir / 'translator_report.json', report)
        np.savez(output_dir / 'gnm_render_faces.npz', faces=selected_faces)
        return report


def load_torch_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a PyTorch checkpoint across PyTorch 1.x and 2.x versions."""
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def resolve_checkpoint_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK trained_models/SMIRK_em1.pt, falling back to pretrained_models/."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'trained_models/SMIRK_em1.pt'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'pretrained_models/SMIRK_em1.pt'
    return fallback if fallback.is_file() else baseline


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for single-image FLAME-to-GNM fitting and translator evaluation."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smirk', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--images', nargs='+', type=Path)
    parser.add_argument('--params', type=Path)
    parser.add_argument('--out', type=Path, default=REPO_ROOT / 'outputs/phase1_fit')
    parser.add_argument('--identity-steps', type=int, default=300)
    parser.add_argument('--expression-steps', type=int, default=350)
    parser.add_argument('--head-dims', type=int, default=170)
    parser.add_argument('--normal-weight', type=float, default=0.15)
    parser.add_argument('--normal-min-dot', type=float, default=0.5)
    parser.add_argument('--p2plane-weight', type=float, default=1.0)
    parser.add_argument('--p2point-weight', type=float, default=0.15)
    parser.add_argument('--tail-prior-mult', type=float, default=4.0)
    parser.add_argument('--no-refine-alignment', action='store_true')
    parser.add_argument('--no-lip-contact', action='store_true')
    parser.add_argument('--no-expression-detail', action='store_true')
    parser.add_argument('--render-refine-steps', type=int, default=100)
    parser.add_argument(
        '--hockey-mask',
        action='store_true',
        help='Use GNM native hockey_mask truncation with zero FLAME 2D silhouette clipping (standalone mode)',
    )
    parser.add_argument(
        '--raw-triangle-mask',
        action='store_true',
        help='Use old nearest-neighbor triangle transfer instead of clean broad skin + FLAME silhouette mask',
    )
    args = parser.parse_args()
    if args.params and args.images:
        parser.error('Choose --params or --images')
    return args


def resolve_sample_images(smirk_repo: Path, output_dir: Path, explicit_images: Optional[List[Path]]) -> List[Path]:
    """Return user-specified image paths or extract the default 3-sample SMIRK benchmark set."""
    if explicit_images is not None:
        return [path.resolve() for path in explicit_images]
    sources = [smirk_repo / 'samples/test_image1.png', smirk_repo / 'samples/test_image2.png']
    capture = cv2.VideoCapture(str(smirk_repo / 'samples/skarsgard.mp4'))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 74)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError('Cannot extract third sample frame')
    extracted = output_dir / 'skarsgard_frame74.png'
    cv2.imwrite(str(extracted), frame)
    sources.append(extracted)
    return sources


def save_comparison_sheet(output_dir: Path, completed: Sequence[Dict[str, Any]]) -> None:
    """Assemble a 5-column side-by-side contact sheet across all completed samples."""
    labels = ('Input', 'FLAME render', 'GNM render', 'FLAME reconstruction', 'GNM reconstruction')
    files = ('input', 'flame_render', 'gnm_render', 'flame_reconstruction', 'gnm_reconstruction')
    row_height = SMIRK_IMAGE_SIZE + 30
    sheet = Image.new('RGB', (SMIRK_IMAGE_SIZE * len(files), row_height * len(completed)), 'white')
    draw = ImageDraw.Draw(sheet)
    for row_idx, record in enumerate(completed):
        for col_idx, (label, file_stem) in enumerate(zip(labels, files)):
            draw.text(
                (SMIRK_IMAGE_SIZE * col_idx + 4, row_height * row_idx + 3),
                f'{record["sample"]} / {label}',
                fill='black',
            )
            tile = Image.open(output_dir / record['sample'] / f'{file_stem}.png')
            sheet.paste(tile, (SMIRK_IMAGE_SIZE * col_idx, row_height * row_idx + 30))
    sheet.save(output_dir / 'comparison.png')


def main() -> None:
    """Run single-image FLAME-to-GNM fitting, optional Stage 3 render refinement, and translator evaluation."""
    args = parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.smirk = args.smirk.resolve()
    args.gnm_repo = args.gnm_repo.resolve()
    args.gnm_model = args.gnm_model.resolve()
    if args.params:
        args.params = args.params.resolve()

    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    sys.path.insert(0, str(args.smirk))
    sys.path.insert(0, str(args.gnm_repo))
    os.chdir(args.smirk)

    ensure_numpy2_flame_compat()
    from gnm.shape import gnm_pytorch
    from src.FLAME.FLAME import FLAME

    flame_model_path = resolve_flame_model_path(args.smirk, args.flame_model)
    flame = FLAME(flame_model_path=str(flame_model_path)).cpu().eval()
    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model)).cpu().eval()
    gnm.LANDMARK_TYPE = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68

    fitter = FitterV2(
        flame,
        gnm,
        identity_steps=args.identity_steps,
        expression_steps=args.expression_steps,
        head_dims=args.head_dims,
        normal_weight=args.normal_weight,
        normal_min_dot=args.normal_min_dot,
        p2plane_weight=args.p2plane_weight,
        p2point_weight=args.p2point_weight,
        tail_prior_mult=args.tail_prior_mult,
        refine_alignment=not args.no_refine_alignment,
        use_lip_contact=not args.no_lip_contact,
        expression_detail=not args.no_expression_detail,
    )

    if args.params:
        result = fitter.run(load_flame_params(args.params), args.out)
        print(json.dumps(result['report'], indent=2))
        return

    render_device = torch.device(args.device)
    if render_device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested via --device cuda, but no GPU is available')

    import src.smirk_encoder as smirk_enc
    import timm

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        model = timm.create_model(name, pretrained=False, features_only=True)
        return model, model.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone
    import src.utils.masking as masking
    from src.renderer.renderer import Renderer
    from src.renderer.util import face_vertices
    from src.smirk_generator import SmirkGenerator
    create_mask = create_face_hull_mask
    from utils.mediapipe_utils import run_mediapipe

    checkpoint_path = resolve_checkpoint_path(args.smirk, args.checkpoint)
    checkpoint = load_torch_checkpoint(checkpoint_path)
    encoder = smirk_enc.SmirkEncoder().cpu().eval()
    generator = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5).to(render_device).eval()
    for prefix, module in (('smirk_encoder.', encoder), ('smirk_generator.', generator)):
        weights = {key[len(prefix):]: val for key, val in checkpoint.items() if key.startswith(prefix)}
        module.load_state_dict(weights, strict=True)
        for param in module.parameters():
            param.requires_grad_(False)
    renderer = Renderer().to(render_device).eval()

    sources = resolve_sample_images(args.smirk, args.out, args.images)
    summary: List[Dict[str, Any]] = []
    for index, path in enumerate(sources):
        sample_name = f'{index + 1:02d}_{path.stem}'
        sample_out = args.out / sample_name
        sample_out.mkdir(exist_ok=True)
        print(f'Processing {sample_name}: {path}', flush=True)
        try:
            image, landmarks_2d = crop_face_image(path, run_mediapipe)
            with torch.no_grad():
                flame_params = encoder(image)
            fit_result = fitter.run(flame_params, sample_out)
            refine_report = None
            if args.render_refine_steps > 0:
                refine_report = render_refine_stage3(
                    fit_result,
                    renderer,
                    gnm,
                    sample_out,
                    steps=args.render_refine_steps,
                    hockey_mask=args.hockey_mask,
                    render_device=render_device,
                )
            translator_report = translator_test(
                fit_result,
                image,
                landmarks_2d,
                renderer,
                generator,
                gnm,
                flame,
                sample_out,
                masking,
                create_mask,
                face_vertices,
                raw_triangle_mask=args.raw_triangle_mask,
                hockey_mask=args.hockey_mask,
                render_device=render_device,
            )
            summary.append({
                'sample': sample_name,
                'source': str(path),
                'status': 'completed',
                'fit': fit_result['report'],
                'render_refine': refine_report,
                'translator': translator_report,
            })
        except (RuntimeError, ValueError, OSError) as exc:
            (sample_out / 'error.log').write_text(traceback.format_exc())
            summary.append({'sample': sample_name, 'status': 'failed', 'error': str(exc)})
            print(traceback.format_exc(), flush=True)

        write_json(args.out / 'summary.json', {
            'version': 'fit_single',
            'git': git_metadata(REPO_ROOT),
            'samples': summary,
            'checkpoint': str(checkpoint_path),
            'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        })

    completed = [record for record in summary if record['status'] == 'completed']
    if completed:
        save_comparison_sheet(args.out, completed)
    print(f'Completed {len(completed)}/{len(sources)} samples. Output: {args.out}', flush=True)
    if len(completed) != len(sources):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
