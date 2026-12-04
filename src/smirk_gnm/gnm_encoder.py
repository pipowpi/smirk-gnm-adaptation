"""GNM parameter encoder built on SMIRK-compatible MobileNetV3 image backbones."""
from __future__ import annotations

from typing import Dict

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SHAPE_BACKBONE = 'tf_mobilenetv3_large_minimal_100'
EXPRESSION_BACKBONE = 'tf_mobilenetv3_large_minimal_100'
POSE_BACKBONE = 'tf_mobilenetv3_small_minimal_100'
POSE_OUTPUT_DIM = 6
HEAD_INIT_STD = 1e-4
LOG_SCALE_BOUND = 2.0
SMIRK_BRANCH_NAMES = ('pose_encoder', 'shape_encoder', 'expression_encoder')


class EncoderBranch(nn.Module):
    """Single MobileNetV3 feature extractor followed by global average pooling and a linear head."""

    def __init__(self, backbone_name: str, output_dim: int) -> None:
        """Build a MobileNetV3 feature extractor with a near-zero linear projection head."""
        super().__init__()
        self.encoder = timm.create_model(backbone_name, pretrained=False, features_only=True)
        in_channels = self.encoder.feature_info[-1]['num_chs']
        self.head = nn.Linear(in_channels, output_dim)
        # Near-zero head init keeps initial predictions close to the neutral template.
        nn.init.normal_(self.head.weight, std=HEAD_INIT_STD)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: Tensor) -> Tensor:
        """Map ``(B, 3, 224, 224)`` RGB crops in ``[0, 1]`` to ``(B, output_dim)``."""
        features = self.encoder(image)[-1]
        pooled = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return self.head(pooled)


class GNMEncoder(nn.Module):
    """Predicts GNM identity, expression, head-joint rotation, and orthographic camera.

    Uses the exact three MobileNetV3 backbones from SMIRK so pretrained weights
    can be loaded directly via :meth:`load_smirk_backbones`.
    """

    def __init__(self, model: object, initial_camera: Tensor) -> None:
        """Initialize branches sized to ``model`` and anchor camera around ``initial_camera``.

        Args:
            model: Loaded PyTorch GNM instance exposing ``identity_dim``,
                ``expression_dim``, ``num_joints``, and ``joint_names``.
            initial_camera: Orthographic camera ``[scale, tx, ty]`` of shape
                ``(3,)`` or ``(1, 3)`` framing the neutral GNM face.
        """
        super().__init__()
        self.identity_dim: int = model.identity_dim
        self.expression_dim: int = model.expression_dim
        self.num_joints: int = model.num_joints
        self.head_joint: int = list(model.joint_names).index('head')

        self.shape_encoder = EncoderBranch(SHAPE_BACKBONE, self.identity_dim)
        self.expression_encoder = EncoderBranch(EXPRESSION_BACKBONE, self.expression_dim)
        self.pose_encoder = EncoderBranch(POSE_BACKBONE, POSE_OUTPUT_DIM)
        self.register_buffer('initial_camera', initial_camera.detach().reshape(1, 3))

    def load_smirk_backbones(self, checkpoint: Dict[str, Tensor]) -> Dict[str, int]:
        """Load pretrained SMIRK MobileNetV3 weights into all three branches strictly.

        Args:
            checkpoint: State dict loaded from ``SMIRK_em1.pt``.

        Returns:
            Mapping from branch name to number of loaded parameter tensors.
        """
        loaded_counts: Dict[str, int] = {}
        for branch_name in SMIRK_BRANCH_NAMES:
            prefix = f'smirk_encoder.{branch_name}.encoder.'
            weights = {
                key[len(prefix):]: value
                for key, value in checkpoint.items()
                if key.startswith(prefix)
            }
            if not weights:
                raise ValueError(f'Missing checkpoint backbone weights for prefix: {prefix}')
            getattr(self, branch_name).encoder.load_state_dict(weights, strict=True)
            loaded_counts[branch_name] = len(weights)
        return loaded_counts

    def forward(self, image: Tensor) -> Dict[str, Tensor]:
        """Predict GNM parameters and camera from ``(B, 3, 224, 224)`` RGB images.

        Only the ``head`` joint rotation is predicted. Neck and eye joints plus
        root translation remain zero to avoid conflating pose with camera.

        Returns:
            Dict with keys:
            - ``identity``: ``(B, identity_dim)``
            - ``expression``: ``(B, expression_dim)``
            - ``rotations``: ``(B, num_joints, 3)``
            - ``translation``: ``(B, 3)`` (zeros)
            - ``camera``: ``(B, 3)`` ``[scale, tx, ty]`` with strictly positive scale.
        """
        batch_size = image.shape[0]
        pose = self.pose_encoder(image)

        rotations = pose.new_zeros(batch_size, self.num_joints, 3)
        rotations[:, self.head_joint] = pose[:, :3]

        # Bounded log-scale residual guarantees positive, numerically stable orthographic scale.
        log_scale = LOG_SCALE_BOUND * torch.tanh(pose[:, 3:4] / LOG_SCALE_BOUND)
        scale = self.initial_camera[:, :1] * torch.exp(log_scale)
        camera = torch.cat([scale, self.initial_camera[:, 1:] + pose[:, 4:6]], dim=1)

        return {
            'identity': self.shape_encoder(image),
            'expression': self.expression_encoder(image),
            'rotations': rotations,
            'translation': pose.new_zeros(batch_size, 3),
            'camera': camera,
        }
