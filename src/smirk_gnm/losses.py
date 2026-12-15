"""Differentiable loss functions for two-stage GNMEncoder training."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from smirk_gnm.constants import SMIRK_IMAGE_SIZE

EYE_LIP_UPPER_IDS = [37, 38, 43, 44, 61, 62, 63]
EYE_LIP_LOWER_IDS = [41, 40, 47, 46, 67, 66, 65]
OUTER_LIP_IDS = list(range(48, 60))
OUTER_LIP_NEXT_IDS = OUTER_LIP_IDS[1:] + OUTER_LIP_IDS[:1]
BROW_EDGE_START_IDS = [17, 18, 19, 20, 22, 23, 24, 25]
BROW_EDGE_END_IDS = [18, 19, 20, 21, 23, 24, 25, 26]


def masked_l1_loss(pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Compute weighted mean L1 error over ``(B, C, H, W)`` tensors, optionally weighted by ``mask``."""
    delta = (pred - target).abs()
    if mask is None:
        return delta.mean()
    channels = pred.shape[1]
    denom = (mask.sum() * channels).clamp_min(1.0)
    return (delta * mask).sum() / denom


def masked_gradient_l1_loss(pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Compute spatial X/Y finite-difference L1 error to preserve crisp shading creases."""
    gx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gx_target = target[:, :, :, 1:] - target[:, :, :, :-1]
    gy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gy_target = target[:, :, 1:, :] - target[:, :, :-1, :]

    if mask is None:
        return 0.5 * ((gx_pred - gx_target).abs().mean() + (gy_pred - gy_target).abs().mean())

    channels = pred.shape[1]
    mask_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    mask_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    loss_x = ((gx_pred - gx_target).abs() * mask_x).sum() / (mask_x.sum() * channels).clamp_min(1.0)
    loss_y = ((gy_pred - gy_target).abs() * mask_y).sum() / (mask_y.sum() * channels).clamp_min(1.0)
    return 0.5 * (loss_x + loss_y)


def landmark_reprojection_mse(
    pred_ndc: Tensor,
    target_ndc: Tensor,
    weights: Optional[Tensor] = None,
) -> Tensor:
    """Compute 2D landmark MSE in ``[-1, 1]`` NDC coordinates with optional per-landmark weights."""
    sq_err = (pred_ndc - target_ndc).square().sum(dim=-1)
    if weights is None:
        return sq_err.mean()
    weight_sum = weights.sum().clamp_min(1e-8)
    return ((sq_err * weights).sum(dim=-1) / weight_sum).mean()


def _pair_diff_loss(diff: Tensor, huber_beta: float = 0.0) -> Tensor:
    """Compute per-point 2D error (squared L2 by default, or L2-calibrated Huber when ``huber_beta > 0``)."""
    if huber_beta <= 0.0:
        return diff.square().sum(dim=-1).mean()
    # Multiply by 2*beta so small errors (|d| <= beta) match d^2 exactly while outliers grow linearly.
    return (2.0 * huber_beta * F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=huber_beta, reduction='none')).sum(dim=-1).mean()


def lip_and_eye_detail_loss(
    pred_ndc: Tensor,
    target_ndc: Tensor,
    huber_beta: float = 0.0,
) -> Tensor:
    """Supervise inner-lip/eye vertical openings and outer-lip edge curvature in NDC space.

    Captures frown/smile lip curvature and mouth opening directly rather than relying
    solely on independent per-point landmark MSE. When ``huber_beta > 0``, uses
    L2-calibrated Smooth-L1 so noisy 2D MediaPipe closed-lid/lip outliers cannot
    corrugate GNM's 350-dim local expression mesh.
    """
    pred_gaps = pred_ndc[:, EYE_LIP_UPPER_IDS] - pred_ndc[:, EYE_LIP_LOWER_IDS]
    target_gaps = target_ndc[:, EYE_LIP_UPPER_IDS] - target_ndc[:, EYE_LIP_LOWER_IDS]
    gap_loss = _pair_diff_loss(pred_gaps - target_gaps, huber_beta=huber_beta)

    pred_edges = pred_ndc[:, OUTER_LIP_NEXT_IDS] - pred_ndc[:, OUTER_LIP_IDS]
    target_edges = target_ndc[:, OUTER_LIP_NEXT_IDS] - target_ndc[:, OUTER_LIP_IDS]
    edge_loss = _pair_diff_loss(pred_edges - target_edges, huber_beta=huber_beta)
    return gap_loss + edge_loss


def brow_detail_loss(pred_ndc: Tensor, target_ndc: Tensor) -> Tensor:
    """Supervise translation-invariant brow furrow, arch slope, and inner-vs-outer brow tilt.

    Every term is a difference between brow landmarks (17..26), making it mathematically
    invariant to constant vertical brow offset between MediaPipe and FLAME/GNM while
    penalizing flattened scowls, brow furrows, and asymmetric raises.
    """
    pred_pinch = pred_ndc[:, 22] - pred_ndc[:, 21]
    target_pinch = target_ndc[:, 22] - target_ndc[:, 21]
    pinch_loss = (pred_pinch - target_pinch).square().sum(dim=-1).mean()

    pred_edges = pred_ndc[:, BROW_EDGE_END_IDS] - pred_ndc[:, BROW_EDGE_START_IDS]
    target_edges = target_ndc[:, BROW_EDGE_END_IDS] - target_ndc[:, BROW_EDGE_START_IDS]
    edge_loss = (pred_edges - target_edges).square().sum(dim=-1).mean()

    pred_left_tilt = (pred_ndc[:, 19] - pred_ndc[:, 37]) - (pred_ndc[:, 21] - pred_ndc[:, 39])
    target_left_tilt = (target_ndc[:, 19] - target_ndc[:, 37]) - (target_ndc[:, 21] - target_ndc[:, 39])
    pred_right_tilt = (pred_ndc[:, 24] - pred_ndc[:, 44]) - (pred_ndc[:, 22] - pred_ndc[:, 42])
    target_right_tilt = (target_ndc[:, 24] - target_ndc[:, 44]) - (target_ndc[:, 22] - target_ndc[:, 42])
    tilt_loss = 0.5 * (
        (pred_left_tilt - target_left_tilt).square().sum(dim=-1).mean()
        + (pred_right_tilt - target_right_tilt).square().sum(dim=-1).mean()
    )
    return pinch_loss + edge_loss + tilt_loss


def nose_mouth_scrunch_loss(
    pred_ndc: Tensor,
    target_ndc: Tensor,
    huber_beta: float = 0.0,
) -> Tensor:
    """Supervise translation-invariant nose-to-lip scrunch, nostril flare, and mouth-corner drop.

    Targets mid/lower-face expression cues (scowls, disgust, sneers) that sparse
    per-point MSE misses because nose landmarks carry low weight and global offsets
    mask relative compression between the nose base and upper lip.
    """
    # Nose-base to upper-lip vertical/2D compression: (32->50, 33->51, 34->52).
    pred_scrunch = pred_ndc[:, [50, 51, 52]] - pred_ndc[:, [32, 33, 34]]
    target_scrunch = target_ndc[:, [50, 51, 52]] - target_ndc[:, [32, 33, 34]]
    scrunch_loss = _pair_diff_loss(pred_scrunch - target_scrunch, huber_beta=huber_beta)

    # Nostril flare width (35 - 31) and mouth-corner vectors relative to nose tip (48 - 30, 54 - 30).
    pred_flare = pred_ndc[:, 35] - pred_ndc[:, 31]
    target_flare = target_ndc[:, 35] - target_ndc[:, 31]
    flare_loss = _pair_diff_loss(pred_flare - target_flare, huber_beta=huber_beta)

    pred_corners = pred_ndc[:, [48, 54]] - pred_ndc[:, [30, 30]]
    target_corners = target_ndc[:, [48, 54]] - target_ndc[:, [30, 30]]
    corner_loss = _pair_diff_loss(pred_corners - target_corners, huber_beta=huber_beta)
    return scrunch_loss + flare_loss + corner_loss


def build_mouth_roi_mask_batch(
    target_ndc: Tensor,
    image_size: int = SMIRK_IMAGE_SIZE,
    pad_x: int = 16,
    pad_top: int = 12,
    pad_bottom: int = 20,
) -> Tensor:
    """Build a ``(B, 1, H, W)`` binary mask around projected mouth landmarks (indices 48..67)."""
    batch_size = target_ndc.shape[0]
    roi = target_ndc.new_zeros((batch_size, 1, image_size, image_size))
    with torch.no_grad():
        mouth_px = (target_ndc[:, 48:68] + 1.0) * (image_size / 2.0)
        for idx in range(batch_size):
            pts = mouth_px[idx]
            x0 = max(0, int(pts[:, 0].min().item()) - pad_x)
            x1 = min(image_size, int(pts[:, 0].max().item()) + pad_x)
            y0 = max(0, int(pts[:, 1].min().item()) - pad_top)
            y1 = min(image_size, int(pts[:, 1].max().item()) + pad_bottom)
            if x1 > x0 and y1 > y0:
                roi[idx, 0, y0:y1, x0:x1] = 1.0
    return roi


def build_midface_roi_mask_batch(
    target_ndc: Tensor,
    image_size: int = SMIRK_IMAGE_SIZE,
    pad_x: int = 24,
    pad_top: int = 12,
    pad_bottom: int = 20,
) -> Tensor:
    """Build a ``(B, 1, H, W)`` binary mask covering nose, nasolabial folds, and mouth (27..35, 48..67)."""
    batch_size = target_ndc.shape[0]
    roi = target_ndc.new_zeros((batch_size, 1, image_size, image_size))
    with torch.no_grad():
        midface_pts = torch.cat([target_ndc[:, 27:36], target_ndc[:, 48:68]], dim=1)
        midface_px = (midface_pts + 1.0) * (image_size / 2.0)
        for idx in range(batch_size):
            pts = midface_px[idx]
            x0 = max(0, int(pts[:, 0].min().item()) - pad_x)
            x1 = min(image_size, int(pts[:, 0].max().item()) + pad_x)
            y0 = max(0, int(pts[:, 1].min().item()) - pad_top)
            y1 = min(image_size, int(pts[:, 1].max().item()) + pad_bottom)
            if x1 > x0 and y1 > y0:
                roi[idx, 0, y0:y1, x0:x1] = 1.0
    return roi


def crop_and_resize_midface_roi(
    pred: Tensor,
    target: Tensor,
    target_ndc: Tensor,
    out_size: int = 112,
    pad_x: int = 18,
    pad_top: int = 10,
    pad_bottom: int = 16,
) -> tuple[Tensor, Tensor]:
    """Differentiably crop & upsample the nose+mouth midface ROI to ``(B, 3, out_size, out_size)``.

    Boosts effective VGG16 and DINOv2 (patch14) spatial resolution over the lips,
    nostrils, and nasolabial folds by ~10x (from ~2x3 patches to 8x8 patches at
    ``out_size=112``) with zero inference overhead.
    """
    batch_size, _, height, width = pred.shape
    pred_crops = []
    target_crops = []
    with torch.no_grad():
        midface_pts = torch.cat([target_ndc[:, 27:36], target_ndc[:, 48:68]], dim=1)
        midface_px = (midface_pts + 1.0) * (width / 2.0)
        boxes = []
        for idx in range(batch_size):
            pts = midface_px[idx]
            x0 = max(0, int(pts[:, 0].min().item()) - pad_x)
            x1 = min(width, int(pts[:, 0].max().item()) + pad_x)
            y0 = max(0, int(pts[:, 1].min().item()) - pad_top)
            y1 = min(height, int(pts[:, 1].max().item()) + pad_bottom)
            if (x1 - x0) < 8 or (y1 - y0) < 8:
                x0, x1 = width // 4, (3 * width) // 4
                y0, y1 = height // 4, (3 * height) // 4
            boxes.append((x0, y0, x1, y1))

    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        p_crop = F.interpolate(
            pred[idx:idx + 1, :, y0:y1, x0:x1],
            size=(out_size, out_size),
            mode='bilinear',
            align_corners=False,
        )
        t_crop = F.interpolate(
            target[idx:idx + 1, :, y0:y1, x0:x1],
            size=(out_size, out_size),
            mode='bilinear',
            align_corners=False,
        )
        pred_crops.append(p_crop)
        target_crops.append(t_crop)
    return torch.cat(pred_crops, dim=0), torch.cat(target_crops, dim=0)


def crop_and_resize_upper_face_roi(
    pred: Tensor,
    target: Tensor,
    target_ndc: Tensor,
    out_size: int = 224,
    pad_x: int = 16,
    pad_top: int = 18,
    pad_bottom: int = 10,
) -> tuple[Tensor, Tensor]:
    """Differentiably crop & upsample the brows+eyes+glabella ROI to ``(B, 3, out_size, out_size)``.

    Pairs with :func:`crop_and_resize_midface_roi` to give frozen Sapiens2 high
    spatial token density over brow furrows, eyelid creases, and squints without
    any extra inference latency.
    """
    batch_size, _, height, width = pred.shape
    pred_crops = []
    target_crops = []
    with torch.no_grad():
        upper_pts = torch.cat([target_ndc[:, 17:30], target_ndc[:, 36:48]], dim=1)
        upper_px = (upper_pts + 1.0) * (width / 2.0)
        boxes = []
        for idx in range(batch_size):
            pts = upper_px[idx]
            x0 = max(0, int(pts[:, 0].min().item()) - pad_x)
            x1 = min(width, int(pts[:, 0].max().item()) + pad_x)
            y0 = max(0, int(pts[:, 1].min().item()) - pad_top)
            y1 = min(height, int(pts[:, 1].max().item()) + pad_bottom)
            if (x1 - x0) < 8 or (y1 - y0) < 8:
                x0, x1 = width // 6, (5 * width) // 6
                y0, y1 = height // 6, (3 * height) // 5
            boxes.append((x0, y0, x1, y1))

    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        p_crop = F.interpolate(
            pred[idx:idx + 1, :, y0:y1, x0:x1],
            size=(out_size, out_size),
            mode='bilinear',
            align_corners=False,
        )
        t_crop = F.interpolate(
            target[idx:idx + 1, :, y0:y1, x0:x1],
            size=(out_size, out_size),
            mode='bilinear',
            align_corners=False,
        )
        pred_crops.append(p_crop)
        target_crops.append(t_crop)
    return torch.cat(pred_crops, dim=0), torch.cat(target_crops, dim=0)


def silhouette_overshoot_loss(pred_render: Tensor, target_mask: Tensor) -> Tensor:
    """Penalize rendered GNM pixels extending outside the target face silhouette.

    Differentiable through ``pred_render`` so excess cheek, jaw, and forehead width
    receives inward-shrinking gradients.
    """
    outside = (1.0 - target_mask).clamp(0.0, 1.0)
    return (pred_render.abs() * outside).mean()


def default_landmark_weights(num_landmarks: int, device: torch.device) -> Tensor:
    """Weight mouth, eyes, and face contour in 68-point topology for width and lip fidelity."""
    weights = torch.ones(num_landmarks, device=device)
    if num_landmarks == 68:
        weights[:17] = 0.75
        weights[36:48] = 1.5
        weights[48:68] = 2.5
    return weights


def inner_face_landmark_weights(num_landmarks: int, device: torch.device) -> Tensor:
    """Weight well-aligned facial landmarks (27..67) for zero-FLAME MediaPipe supervision.

    Zeros out the sliding jawline contour (0..16) and MediaPipe-offset eyebrows (17..26,
    verified at ~0.081 NME even on baseline SMIRK-FLAME) so Stage 2 anchors nose (0.5),
    eyes (2.0), and lips (3.0) without pulling brows off SmirkGenerator's shading manifold.
    """
    weights = torch.ones(num_landmarks, device=device)
    if num_landmarks == 68:
        weights[:27] = 0.0
        weights[27:36] = 0.5
        weights[36:48] = 2.0
        weights[48:68] = 3.0
    return weights


def gnm_parameter_prior(
    identity: Tensor,
    expression: Tensor,
    rotations: Tensor,
    head_joint: int,
    identity_weight: float = 3e-5,
    expression_weight: float = 3e-5,
    rotation_weight: float = 1e-3,
    expression_dim_weights: Optional[Tensor] = None,
) -> Tensor:
    """L2 regularization keeping predicted GNM coefficients and head pose well-conditioned.

    When ``expression_dim_weights`` ``(E,)`` is supplied (e.g. from
    :func:`compute_spectral_expression_weights`), applies a spectral/Mahalanobis
    weighted penalty that leaves smooth global modes unconstrained while damping
    high-frequency local corrugation modes in basis space.
    """
    head_rot = rotations[:, head_joint]
    if expression_dim_weights is not None:
        expr_term = (
            expression.square() * expression_dim_weights.to(expression.dtype).view(1, -1)
        ).mean()
    else:
        expr_term = expression.square().mean()
    return (
        identity_weight * identity.square().mean()
        + expression_weight * expr_term
        + rotation_weight * head_rot.square().mean()
    )


def compute_spectral_expression_weights(
    basis_displacements: Tensor,
    src_idx: Tensor,
    dst_idx: Tensor,
    inv_deg: Tensor,
    power: float = 1.5,
    min_weight: float = 0.25,
    max_weight: float = 25.0,
) -> Tensor:
    """Compute Graph-Fourier spectral prior weights for each 3DMM expression basis mode.

    Measures each basis mode's intrinsic spatial roughness via the discrete
    Laplacian Rayleigh quotient ``rho_k = ||L B_k||_F^2 / ||B_k||_F^2`` on the
    active mesh, normalized by the median across active modes and raised to
    ``power``. Smooth global modes (jaw, frown, smile, brow furrow) receive low
    weights while high-frequency local tail modes receive strong damping.
    """
    if basis_displacements.ndim != 3 or basis_displacements.shape[-1] != 3:
        raise ValueError(
            f'Expected basis_displacements of shape (E, V, 3), got {tuple(basis_displacements.shape)}'
        )
    neighbor_sum = torch.zeros_like(basis_displacements)
    neighbor_sum.index_add_(1, src_idx, basis_displacements[:, dst_idx])
    lap = basis_displacements - neighbor_sum * inv_deg.view(1, -1, 1)
    active = (inv_deg > 0).to(basis_displacements.dtype).view(1, -1, 1)

    lap_energy = (lap * active).square().sum(dim=(1, 2))
    disp_energy = (basis_displacements * active).square().sum(dim=(1, 2))
    valid = disp_energy > 1e-12
    if not bool(valid.any()):
        return torch.ones(basis_displacements.shape[0], dtype=basis_displacements.dtype, device=basis_displacements.device)

    rayleigh = torch.where(valid, lap_energy / disp_energy.clamp_min(1e-12), torch.zeros_like(disp_energy))
    median_rho = rayleigh[valid].median().clamp_min(1e-12)
    raw_weights = (rayleigh / median_rho).pow(float(power)).clamp(min=float(min_weight), max=float(max_weight))
    return torch.where(valid, raw_weights, torch.ones_like(raw_weights)).detach()


def build_uniform_laplacian_edges(
    faces: Tensor,
    num_vertices: Optional[int] = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Precompute deduplicated directed edges ``(src, dst)`` and inverse vertex degrees.

    Deduplicating undirected triangle edges ensures boundary rims (eyelids, lips,
    and the ``hockey_mask`` border) receive exact uniform neighbor weights rather
    than half-weighted boundary edges.
    """
    tri = faces[0] if faces.ndim == 3 else faces
    tri = tri.long()
    n_verts = int(num_vertices) if num_vertices is not None else int(tri.max().item()) + 1
    edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], dim=0)
    undirected = torch.stack([edges.amin(dim=1), edges.amax(dim=1)], dim=1)
    undirected = torch.unique(undirected, dim=0)
    src = torch.cat([undirected[:, 0], undirected[:, 1]], dim=0)
    dst = torch.cat([undirected[:, 1], undirected[:, 0]], dim=0)
    deg = torch.zeros(n_verts, dtype=torch.float32, device=tri.device)
    deg.index_add_(0, src, torch.ones(src.shape[0], dtype=torch.float32, device=tri.device))
    inv_deg = torch.where(deg > 0, 1.0 / deg.clamp_min(1.0), torch.zeros_like(deg))
    return src, dst, inv_deg


def mesh_laplacian_delta_loss(
    delta_verts: Tensor,
    src_idx: Tensor,
    dst_idx: Tensor,
    inv_deg: Tensor,
    scale: float = 1.0,
    vertex_weights: Optional[Tensor] = None,
) -> Tensor:
    """Frequency-selective discrete Laplacian smoothness on canonical expression displacement ``ΔV``.

    Penalizes high-frequency local mesh kinks (closed-eyelid pinches, inner-lip seam
    corrugations) without shrinking low-frequency expression amplitudes (jaw, smile,
    brow furrow). ``delta_verts`` has shape ``(B, V, 3)``; dividing by ``scale``
    (neutral front-face XY span) makes the penalty dimensionless and unit-invariant.
    Optional ``vertex_weights`` ``(V,)`` boosts smoothness selectively on specific
    regions (e.g. ``upper_lip_region`` + ``lower_lip_region``).
    """
    if scale <= 0.0:
        raise ValueError(f'scale must be positive, got {scale}')
    norm_delta = delta_verts / float(scale)
    neighbor_sum = torch.zeros_like(norm_delta)
    neighbor_sum.index_add_(1, src_idx, norm_delta[:, dst_idx])
    lap = norm_delta - neighbor_sum * inv_deg.view(1, -1, 1)
    active = (inv_deg > 0).to(norm_delta.dtype).view(1, -1, 1)
    lap_sq = (lap * active).square().sum(dim=-1)
    if vertex_weights is not None:
        lap_sq = lap_sq * vertex_weights.to(norm_delta.dtype).view(1, -1)
    denom = active.sum().clamp_min(1.0) * norm_delta.shape[0]
    return lap_sq.sum() / denom


def contact_geometry_loss(
    expr_lm3d: Tensor,
    neutral_lm3d: Tensor,
    scale: float = 1.0,
    z_gate_tau: float = 0.03,
) -> Tensor:
    """Canonical 3D cross-boundary lip & eyelid non-penetration and closed-contact depth alignment.

    Supervises opposing eyelid (``37,38,43,44`` vs ``41,40,47,46``) and inner-lip
    (``61,62,63`` vs ``67,66,65``) pairs in canonical zero-pose 3D space (normalized by
    ``scale``):
    1. Vertical non-penetration hinge: penalizes ``ReLU(-dY / scale)^2`` when upper
       crosses below lower, with zero penalty when open or cleanly touching.
    2. Closed-contact Z-shear alignment: gated by detached ``exp(-ReLU(dY / scale) / tau)``,
       penalizes expression-induced depth shear ``((dZ - dZ_neutral) / scale)^2`` when
       lips or eyelids are closed, preventing orthographic-blind Z drift while leaving
       wide-open expressions unconstrained and giving exact zero loss at neutral.
    """
    if scale <= 0.0:
        raise ValueError(f'scale must be positive, got {scale}')
    dy = (expr_lm3d[:, EYE_LIP_UPPER_IDS, 1] - expr_lm3d[:, EYE_LIP_LOWER_IDS, 1]) / float(scale)
    dz = (expr_lm3d[:, EYE_LIP_UPPER_IDS, 2] - expr_lm3d[:, EYE_LIP_LOWER_IDS, 2]) / float(scale)
    dz_neutral = (
        neutral_lm3d[:, EYE_LIP_UPPER_IDS, 2] - neutral_lm3d[:, EYE_LIP_LOWER_IDS, 2]
    ).detach() / float(scale)

    pen_loss = F.relu(-dy).square().mean()
    # Detach close_gate so Z-alignment gradients fix depth shear rather than forcing closed lips open.
    close_gate = torch.exp(-F.relu(dy).detach() / float(z_gate_tau))
    z_align_loss = (close_gate * (dz - dz_neutral).square()).mean()
    return pen_loss + z_align_loss


class VGGPerceptualLoss(nn.Module):
    """Frozen multi-scale VGG16 perceptual L1 loss for self-supervised Stage 2 training."""

    def __init__(self, layer_indices: Sequence[int] = (3, 8, 15)) -> None:
        """Load pretrained ImageNet VGG16 feature slices (relu1_2, relu2_2, relu3_3)."""
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        features = vgg16(weights=VGG16_Weights.DEFAULT).features
        max_idx = max(layer_indices) + 1
        self.backbone = nn.Sequential(*list(features.children())[:max_idx]).eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.layer_indices = tuple(layer_indices)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute multi-scale VGG feature L1 distance on ``(B, 3, H, W)`` images in ``[0, 1]``."""
        if mask is not None:
            pred = pred * mask + target * (1.0 - mask)
        x_pred = (pred - self.mean) / self.std
        x_target = (target - self.mean) / self.std

        loss = pred.new_zeros(())
        for idx, layer in enumerate(self.backbone):
            x_pred = layer(x_pred)
            with torch.no_grad():
                x_target = layer(x_target)
            if idx in self.layer_indices:
                loss = loss + F.l1_loss(x_pred, x_target)
        return loss / len(self.layer_indices)


class DINOv2SemanticLoss(nn.Module):
    """Frozen Apache-2.0 DINOv2 semantic cosine loss for expression-aware Stage 2 training.

    Used strictly as a training-time perceptual/semantic loss (never as the inference
    encoder, which stays MobileNetV3) to penalize flattened scowls, nose scrunches,
    and softened expressions that pixel L1 and shallow VGG layers miss.
    """

    def __init__(self, model_name: str = 'vit_small_patch14_dinov2.lvd142m') -> None:
        """Load a frozen timm DINOv2 ViT-S/14 backbone with dynamic 224x224 support."""
        super().__init__()
        import timm

        try:
            self.backbone = timm.create_model(
                model_name, pretrained=True, num_classes=0, dynamic_img_size=True
            ).eval()
        except RuntimeError:
            # Older timm's has_hf_hub() fails against huggingface_hub>=1.x/2.x;
            # fetch the exact timm weights directly via hf_hub_download instead.
            from huggingface_hub import hf_hub_download

            self.backbone = timm.create_model(
                model_name, pretrained=False, num_classes=0, dynamic_img_size=True
            ).eval()
            repo_id = f'timm/{model_name}'
            try:
                from safetensors.torch import load_file

                weights_path = hf_hub_download(repo_id=repo_id, filename='model.safetensors')
                state = load_file(weights_path)
            except Exception:
                weights_path = hf_hub_download(repo_id=repo_id, filename='pytorch_model.bin')
                state = torch.load(weights_path, map_location='cpu')
            state = {k: v for k, v in state.items() if not k.startswith('head.')}
            self.backbone.load_state_dict(state, strict=True)
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute cosine distance between frozen DINOv2 embeddings of ``pred`` and ``target``."""
        if mask is not None:
            pred = pred * mask + target * (1.0 - mask)
        x_pred = (pred - self.mean) / self.std
        x_target = (target - self.mean) / self.std

        feat_pred = self.backbone(x_pred)
        with torch.no_grad():
            feat_target = self.backbone(x_target)
        return (1.0 - F.cosine_similarity(feat_pred, feat_target, dim=-1)).mean()


class DynamicGradBalancer:
    """EMA gradient-norm balancer across Stage 2 loss groups on ``expression_encoder``.

    Periodically measures each group's exact L2 gradient norm with respect to the
    expression encoder parameters and updates per-group scalar multipliers so each
    group contributes its target share of the total expression gradient norm, even
    as individual losses (such as lip contact) decay across epochs.
    """

    def __init__(
        self,
        target_shares: dict[str, float],
        update_interval: int = 25,
        ema: float = 0.85,
        min_scale: float = 0.15,
        max_scale: float = 8.0,
    ) -> None:
        total = sum(float(v) for v in target_shares.values())
        if total <= 0.0:
            raise ValueError('target_shares must sum to a positive value')
        self.target_shares = {k: float(v) / total for k, v in target_shares.items()}
        self.update_interval = max(1, int(update_interval))
        self.ema = float(ema)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.multipliers = {k: 1.0 for k in self.target_shares}
        self._step = 0

    def maybe_update(
        self,
        group_losses: dict[str, Tensor],
        params: Sequence[Tensor],
    ) -> bool:
        """Update EMA multipliers every ``update_interval`` steps; return True if updated."""
        should_update = (self._step % self.update_interval) == 0
        self._step += 1
        if not should_update:
            return False

        trainable = [p for p in params if p.requires_grad]
        if not trainable:
            return False

        norms: dict[str, float] = {}
        for name, loss in group_losses.items():
            if name not in self.target_shares or not loss.requires_grad:
                continue
            grads = torch.autograd.grad(
                loss, trainable, retain_graph=True, allow_unused=True
            )
            sq = sum(float(g.detach().square().sum().item()) for g in grads if g is not None)
            norm = sq ** 0.5
            if norm > 1e-8 and torch.isfinite(torch.tensor(norm)):
                norms[name] = norm

        if len(norms) < 2:
            return False

        ref_norm = sum(norms.values()) / len(norms)
        for name, norm in norms.items():
            desired = (self.target_shares[name] * len(norms)) * (ref_norm / norm)
            desired = min(max(desired, self.min_scale), self.max_scale)
            self.multipliers[name] = self.ema * self.multipliers[name] + (1.0 - self.ema) * desired
        return True

    def combine(self, group_losses: dict[str, Tensor]) -> Tensor:
        """Return dynamically weighted sum of ``group_losses``."""
        total: Optional[Tensor] = None
        for name, loss in group_losses.items():
            w = self.multipliers.get(name, 1.0)
            term = float(w) * loss
            total = term if total is None else (total + term)
        assert total is not None
        return total


class PatchGANDiscriminator(nn.Module):
    """Lightweight 3-layer spectral-normalized PatchGAN discriminator for Option 2 sharpness.

    Prevents L1/VGG blur when fine-tuning ``SmirkGenerator`` (31.38M) or ``ClayAdapter``
    without requiring heavy StyleGAN/Perceptual discriminator memory.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(base_channels * 4, 1, kernel_size=4, stride=1, padding=1)),
        )

    def forward(self, image: Tensor) -> Tensor:
        """Return spatial realism logits for ``(B, 3, H, W)`` images in ``[0, 1]``."""
        return self.net(image * 2.0 - 1.0)


def patchgan_discriminator_loss(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    """Hinge discriminator loss: ``0.5 * (E[ReLU(1 - D(x))] + E[ReLU(1 + D(G(z)))])``."""
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def patchgan_generator_loss(fake_logits: Tensor) -> Tensor:
    """Hinge generator loss: ``-E[D(G(z))]``."""
    return -fake_logits.mean()


def generator_weight_anchor_loss(
    module: nn.Module,
    anchor_params: Dict[str, Tensor],
) -> Tensor:
    """Mean squared L2 weight drift from pretrained ``SmirkGenerator`` initialization."""
    total: Optional[Tensor] = None
    count = 0
    for name, param in module.named_parameters():
        if not param.requires_grad or name not in anchor_params:
            continue
        diff_sq = (param - anchor_params[name]).square().mean()
        total = diff_sq if total is None else (total + diff_sq)
        count += 1
    if total is None or count == 0:
        ref = next(module.parameters())
        return ref.new_zeros(())
    return total / float(count)


def freeze_norm_layers(module: nn.Module) -> int:
    """Set all BatchNorm/InstanceNorm layers inside ``module`` to eval mode.

    Preserves pretrained in-the-wild running statistics when fine-tuning
    ``SmirkGenerator`` on smaller or studio-heavy datasets (e.g., FEED).
    """
    norm_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    frozen = 0
    for submodule in module.modules():
        if isinstance(submodule, norm_types):
            submodule.eval()
            frozen += 1
    return frozen


def _load_sapiens2_backbone(
    arch: str,
    checkpoint_path: Union[str, Path],
    code_path: Optional[Union[str, Path]] = None,
    img_size: int = 224,
    patch_size: int = 16,
) -> nn.Module:
    """Load Meta's standalone Sapiens2 ViT backbone from ``sapiens2.py`` and weights."""
    ckpt = Path(checkpoint_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f'Sapiens2 checkpoint not found: {ckpt}')

    sapiens_cls = None
    candidate_code = Path(code_path).resolve() if code_path is not None else (ckpt.parent / 'sapiens2.py')
    if candidate_code.is_file():
        spec = importlib.util.spec_from_file_location('sapiens2_standalone', str(candidate_code))
        if spec is None or spec.loader is None:
            raise RuntimeError(f'Unable to load Sapiens2 standalone module from {candidate_code}')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sapiens_cls = getattr(mod, 'Sapiens2', None)
    else:
        try:
            from sapiens2 import Sapiens2 as imported_cls  # type: ignore[import-not-found]

            sapiens_cls = imported_cls
        except ImportError as exc:
            raise FileNotFoundError(
                f'Standalone sapiens2.py not found at {candidate_code} and sapiens2 is not installed. '
                'Download https://raw.githubusercontent.com/facebookresearch/sapiens2/main/sapiens/backbones/standalone/sapiens2.py '
                'and pass --sapiens2-code-path (or place it next to the checkpoint).'
            ) from exc

    if sapiens_cls is None:
        raise AttributeError(f'Sapiens2 class not found in {candidate_code}')

    model = sapiens_cls(arch=arch, img_size=(img_size, img_size), patch_size=patch_size).eval()
    if ckpt.suffix == '.safetensors':
        from safetensors.torch import load_file

        state = load_file(str(ckpt))
    else:
        raw = torch.load(str(ckpt), map_location='cpu')
        state = raw.get('state_dict', raw.get('model', raw)) if isinstance(raw, dict) else raw

    cleaned: Dict[str, Tensor] = {}
    for key, val in state.items():
        new_key = key[len('backbone.'):] if key.startswith('backbone.') else key
        cleaned[new_key] = val
    model.load_state_dict(cleaned, strict=False)
    return model


class Sapiens2FeatureLoss(nn.Module):
    """Frozen human-centric Meta Sapiens2 (ICLR 2026) feature cosine loss.

    Replaces SMIRK's non-commercial AffectNet EmotionNet with a human-centric ViT
    foundation model pretrained on 1B human images (MAE + contrastive). Combines
    global pooled cosine distance with spatial patch-token cosine distance so fine
    facial micro-expressions (brow tension, nose scrunch, lip creases) receive
    direct spatial supervision.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        arch: str = 'sapiens2_0.1b',
        code_path: Optional[Union[str, Path]] = None,
        img_size: int = 224,
        patch_size: int = 16,
        backbone: Optional[nn.Module] = None,
        mask_weighted_tokens: bool = False,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f'img_size ({img_size}) must be divisible by patch_size ({patch_size})')
        if backbone is not None:
            self.backbone = backbone.eval()
        else:
            if checkpoint_path is None:
                raise ValueError('checkpoint_path is required when backbone is not injected')
            self.backbone = _load_sapiens2_backbone(
                arch=arch,
                checkpoint_path=checkpoint_path,
                code_path=code_path,
                img_size=img_size,
                patch_size=patch_size,
            )
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.img_size = int(img_size)
        self.mask_weighted_tokens = bool(mask_weighted_tokens)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def _extract_feature_tensor(raw_out: object) -> Tensor:
        if isinstance(raw_out, (tuple, list)):
            feat = raw_out[-1]
        elif isinstance(raw_out, dict):
            feat = next(iter(raw_out.values()))
        else:
            feat = raw_out
        assert isinstance(feat, Tensor)
        return feat

    @staticmethod
    def _cosine_feature_distance(
        feat_pred: Tensor,
        feat_target: Tensor,
        token_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if feat_pred.ndim == 4:
            # (B, C, H, W): combine spatial patch cosine distance with global-pooled cosine distance.
            cos_map = 1.0 - F.cosine_similarity(feat_pred, feat_target, dim=1)  # (B, H, W)
            if token_mask is not None:
                w = F.interpolate(token_mask.float(), size=feat_pred.shape[-2:], mode='area').clamp_min(0.0)  # (B, 1, H, W)
                w_sum = w.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
                spatial = ((cos_map * w.squeeze(1)).sum(dim=(1, 2)) / w_sum.squeeze(-1).squeeze(-1).squeeze(1)).mean()
                pooled_p = (feat_pred * w).sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)
                pooled_t = (feat_target * w).sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)
            else:
                spatial = cos_map.mean()
                pooled_p = feat_pred.mean(dim=(2, 3))
                pooled_t = feat_target.mean(dim=(2, 3))
            global_d = (1.0 - F.cosine_similarity(pooled_p, pooled_t, dim=-1)).mean()
            return 0.5 * (spatial + global_d)
        if feat_pred.ndim == 3:
            # (B, N, D): combine per-token cosine distance with mean-pooled cosine distance.
            cos_tok = 1.0 - F.cosine_similarity(feat_pred, feat_target, dim=-1)  # (B, N)
            if token_mask is not None:
                n_tok = int(feat_pred.shape[1])
                side = int(round(n_tok ** 0.5))
                if side * side == n_tok:
                    w = F.interpolate(token_mask.float(), size=(side, side), mode='area').flatten(1).clamp_min(0.0)  # (B, N)
                    w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    token_d = ((cos_tok * w).sum(dim=1) / w_sum.squeeze(1)).mean()
                    pooled_p = (feat_pred * w.unsqueeze(-1)).sum(dim=1) / w_sum
                    pooled_t = (feat_target * w.unsqueeze(-1)).sum(dim=1) / w_sum
                    global_d = (1.0 - F.cosine_similarity(pooled_p, pooled_t, dim=-1)).mean()
                    return 0.5 * (token_d + global_d)
            token_d = cos_tok.mean()
            global_d = (1.0 - F.cosine_similarity(feat_pred.mean(dim=1), feat_target.mean(dim=1), dim=-1)).mean()
            return 0.5 * (token_d + global_d)
        return (1.0 - F.cosine_similarity(feat_pred, feat_target, dim=-1)).mean()

    def forward(self, pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute Sapiens2 cosine feature distance on ``(B, 3, H, W)`` images in ``[0, 1]``."""
        orig_device = pred.device
        loss_device = self.mean.device
        if pred.device != loss_device:
            pred = pred.to(loss_device)
            target = target.to(loss_device)
            if mask is not None:
                mask = mask.to(loss_device)
        if mask is not None:
            pred = pred * mask + target * (1.0 - mask)
        if pred.shape[-2:] != (self.img_size, self.img_size):
            pred = F.interpolate(pred, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
            target = F.interpolate(target, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        x_pred = (pred - self.mean) / self.std
        x_target = (target - self.mean) / self.std
        token_mask = mask if (self.mask_weighted_tokens and mask is not None) else None

        if pred.is_cuda:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.amp.autocast('cuda', dtype=amp_dtype):
                feat_pred = self._extract_feature_tensor(self.backbone(x_pred))
                with torch.no_grad():
                    feat_target = self._extract_feature_tensor(self.backbone(x_target))
            dist = self._cosine_feature_distance(feat_pred.float(), feat_target.float(), token_mask=token_mask)
        else:
            feat_pred = self._extract_feature_tensor(self.backbone(x_pred))
            with torch.no_grad():
                feat_target = self._extract_feature_tensor(self.backbone(x_target))
            dist = self._cosine_feature_distance(feat_pred, feat_target, token_mask=token_mask)
        return dist.to(orig_device) if dist.device != orig_device else dist
