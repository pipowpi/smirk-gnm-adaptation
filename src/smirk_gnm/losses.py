"""Differentiable loss functions for two-stage GNMEncoder training."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from smirk_gnm.constants import SMIRK_IMAGE_SIZE

EYE_LIP_UPPER_IDS = [37, 38, 43, 44, 61, 62, 63]
EYE_LIP_LOWER_IDS = [41, 40, 47, 46, 67, 66, 65]
OUTER_LIP_IDS = list(range(48, 60))
OUTER_LIP_NEXT_IDS = OUTER_LIP_IDS[1:] + OUTER_LIP_IDS[:1]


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
    return (sq_err * weights).mean()


def lip_and_eye_detail_loss(pred_ndc: Tensor, target_ndc: Tensor) -> Tensor:
    """Supervise inner-lip/eye vertical openings and outer-lip edge curvature in NDC space.

    Captures frown/smile lip curvature and mouth opening directly rather than relying
    solely on independent per-point landmark MSE.
    """
    pred_gaps = pred_ndc[:, EYE_LIP_UPPER_IDS] - pred_ndc[:, EYE_LIP_LOWER_IDS]
    target_gaps = target_ndc[:, EYE_LIP_UPPER_IDS] - target_ndc[:, EYE_LIP_LOWER_IDS]
    gap_loss = (pred_gaps - target_gaps).square().sum(dim=-1).mean()

    pred_edges = pred_ndc[:, OUTER_LIP_NEXT_IDS] - pred_ndc[:, OUTER_LIP_IDS]
    target_edges = target_ndc[:, OUTER_LIP_NEXT_IDS] - target_ndc[:, OUTER_LIP_IDS]
    edge_loss = (pred_edges - target_edges).square().sum(dim=-1).mean()
    return gap_loss + edge_loss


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


def gnm_parameter_prior(
    identity: Tensor,
    expression: Tensor,
    rotations: Tensor,
    head_joint: int,
    identity_weight: float = 3e-5,
    expression_weight: float = 3e-5,
    rotation_weight: float = 1e-3,
) -> Tensor:
    """L2 regularization keeping predicted GNM coefficients and head pose well-conditioned."""
    head_rot = rotations[:, head_joint]
    return (
        identity_weight * identity.square().mean()
        + expression_weight * expression.square().mean()
        + rotation_weight * head_rot.square().mean()
    )
