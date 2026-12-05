"""CUDA-only optimizer wiring test using synthetic GNM landmark targets.

This deliberately fits one artificial pair. It is not real-image training or
evidence of generalization. No FLAME parameters or fitting are used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch

SYNTHETIC_IDENTITY_STD = 0.03
SYNTHETIC_HEAD_YAW = 0.05
REGULARIZATION_WEIGHT = 1e-4


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the CUDA synthetic landmark optimizer smoke test."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('gnm-repo', 'smirk-repo', 'model', 'checkpoint', 'output'):
        parser.add_argument(f'--{option}', required=True)
    parser.add_argument('--steps', type=int, default=30)
    return parser.parse_args()


def make_synthetic_target(
    model: object,
    renderer: torch.nn.Module,
    camera: torch.Tensor,
    head_joint: int,
    device: torch.device,
    landmark_type: object,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize one rendered GNM image and its projected 2D landmarks as a smoke-test target."""
    target_params: Dict[str, torch.Tensor] = {
        'identity': torch.randn(1, model.identity_dim, device=device) * SYNTHETIC_IDENTITY_STD,
        'expression': torch.zeros(1, model.expression_dim, device=device),
        'rotations': torch.zeros(1, model.num_joints, 3, device=device),
        'translation': torch.zeros(1, 3, device=device),
    }
    target_params['rotations'][:, head_joint, 1] = SYNTHETIC_HEAD_YAW
    with torch.no_grad():
        vertices, landmarks = model.vertices_and_landmarks(landmark_type, **target_params)
        rendered = renderer(vertices, camera, landmarks=landmarks)
    return rendered['rendered_img'].detach(), rendered['landmarks'].detach()


def main() -> None:
    """Verify that Adam steps on GNMEncoder heads reduce synthetic landmark MSE on GPU."""
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required, no CPU fallback')
    if args.steps <= 0:
        raise ValueError(f'--steps must be positive, got {args.steps}')

    sys.path[:0] = [
        args.gnm_repo,
        args.smirk_repo,
        str(Path(__file__).resolve().parents[1] / 'src'),
    ]
    from gnm.shape import gnm_pytorch
    from src.renderer.util import batch_orth_proj
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera
    from smirk_gnm.runtime import preload_gnm_landmarks_on_device

    torch.manual_seed(123)
    device = torch.device('cuda')
    model = gnm_pytorch.GNM.from_custom_file(args.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)
    camera = compute_neutral_camera(model, renderer.vertex_ids)[None]

    encoder = GNMEncoder(model, camera).to(device).eval()
    try:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
    encoder.load_smirk_backbones(checkpoint)

    # Freeze feature extractors for the small optimizer test, including BN stats.
    for branch in (encoder.shape_encoder, encoder.expression_encoder, encoder.pose_encoder):
        branch.encoder.requires_grad_(False)

    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(model, landmark_type, device)
    image, target_landmarks = make_synthetic_target(
        model, renderer, camera, encoder.head_joint, device, landmark_type
    )
    ndc_xy_flip = image.new_tensor([1.0, -1.0])
    trainable_params = [param for param in encoder.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=1e-4)

    def compute_loss() -> Tuple[torch.Tensor, torch.Tensor]:
        params = encoder(image)
        gnm_inputs = {key: value for key, value in params.items() if key != 'camera'}
        _, predicted = model.vertices_and_landmarks(landmark_type, **gnm_inputs)
        projected = batch_orth_proj(predicted, params['camera'])[..., :2] * ndc_xy_flip
        landmark_mse = (projected - target_landmarks).square().mean()
        reg_loss = REGULARIZATION_WEIGHT * (
            params['identity'].square().mean() + params['expression'].square().mean()
        )
        return landmark_mse, reg_loss

    history = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        landmark_mse, reg_loss = compute_loss()
        loss = landmark_mse + reg_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite loss at step {step}')
        loss.backward()
        grads = [param.grad for param in trainable_params if param.grad is not None]
        if not grads or not all(torch.isfinite(grad).all() for grad in grads):
            raise RuntimeError(f'Missing or nonfinite gradient at step {step}')
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        history.append({
            'step': step,
            'landmark_mse': landmark_mse.item(),
            'total_loss': loss.item(),
        })

    with torch.no_grad():
        final_mse, _ = compute_loss()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'gpu': torch.cuda.get_device_name(0),
        'steps': args.steps,
        'initial_landmark_mse': history[0]['landmark_mse'],
        'final_landmark_mse': final_mse.item(),
        'decreased': final_mse.item() < history[0]['landmark_mse'],
        'history': history,
        'scope': 'Synthetic one-pair optimizer smoke test only, NOT trained on human photographs.',
    }
    (output_dir / 'synthetic_smoke.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'history'}, indent=2))
    if not report['decreased']:
        raise RuntimeError('Optimizer test did not reduce landmark error, inspect report')


if __name__ == '__main__':
    main()
