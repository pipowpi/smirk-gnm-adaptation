"""Experimental GNM heads on SMIRK-compatible image backbones."""
import torch
from torch import nn
import torch.nn.functional as F
import timm


class Branch(nn.Module):
    def __init__(self, backbone, outputs):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=False, features_only=True)
        self.head = nn.Linear(self.encoder.feature_info[-1]['num_chs'], outputs)
        nn.init.normal_(self.head.weight, std=1e-4)
        nn.init.zeros_(self.head.bias)

    def forward(self, image):
        return self.head(F.adaptive_avg_pool2d(self.encoder(image)[-1], 1).flatten(1))


class GNMEncoder(nn.Module):
    def __init__(self, model, initial_camera):
        super().__init__()
        self.identity_dim = model.identity_dim
        self.expression_dim = model.expression_dim
        self.num_joints = model.num_joints
        self.head_joint = list(model.joint_names).index('head')
        self.shape_encoder = Branch('tf_mobilenetv3_large_minimal_100', self.identity_dim)
        self.expression_encoder = Branch('tf_mobilenetv3_large_minimal_100', self.expression_dim)
        self.pose_encoder = Branch('tf_mobilenetv3_small_minimal_100', 6)
        self.register_buffer('initial_camera', initial_camera.detach().reshape(1, 3))

    def load_smirk_backbones(self, checkpoint):
        report = {}
        for name in ('pose_encoder', 'shape_encoder', 'expression_encoder'):
            prefix = 'smirk_encoder.' + name + '.encoder.'
            weights = {k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)}
            if not weights:
                raise ValueError('Missing checkpoint backbone: ' + name)
            getattr(self, name).encoder.load_state_dict(weights, strict=True)
            report[name] = len(weights)
        return report

    def forward(self, image):
        pose = self.pose_encoder(image)
        # Only head articulation initially: neck and eye joints are fixed.
        # Do not silently reinterpret FLAME jaw/eyelid outputs as GNM joints.
        rotations = pose.new_zeros(image.shape[0], self.num_joints, 3)
        rotations[:, self.head_joint] = pose[:, :3]
        # Positive camera scale; bounded log residual for numerical stability.
        scale = self.initial_camera[:, :1] * torch.exp(2 * torch.tanh(pose[:, 3:4] / 2))
        camera = torch.cat([scale, self.initial_camera[:, 1:] + pose[:, 4:6]], dim=1)
        return {'identity': self.shape_encoder(image),
                'expression': self.expression_encoder(image),
                'rotations': rotations,
                'translation': pose.new_zeros(image.shape[0], 3), 'camera': camera}
