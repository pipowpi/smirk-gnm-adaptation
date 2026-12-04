"""Differentiable loss functions for two-stage GNMEncoder training."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def masked_l1_loss(pred: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Compute mean L1 error over ``(B, C, H, W)`` tensors, optionally restricted to ``mask``."""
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


def default_landmark_weights(num_landmarks: int, device: torch.device) -> Tensor:
    """Upweight eyes and mouth landmarks while downweighting jaw contour in 68-point topology."""
    weights = torch.ones(num_landmarks, device=device)
    if num_landmarks == 68:
        weights[:17] = 0.25
        weights[36:48] = 1.5
        weights[48:68] = 2.0
    return weights


def gnm_parameter_prior(
    identity: Tensor,
    expression: Tensor,
    rotations: Tensor,
    head_joint: int,
    identity_weight: float = 1e-4,
    expression_weight: float = 1e-4,
    rotation_weight: float = 1e-3,
) -> Tensor:
    """L2 regularization keeping predicted GNM coefficients and head pose well-conditioned."""
    head_rot = rotations[:, head_joint]
    return (
        identity_weight * identity.square().mean()
        + expression_weight * expression.square().mean()
        + rotation_weight * head_rot.square().mean()
    )
