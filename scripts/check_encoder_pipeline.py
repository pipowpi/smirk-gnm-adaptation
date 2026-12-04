"""Check pretrained backbones -> new GNM heads -> GNM -> SMIRK renderer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch
from PIL import Image

IMAGE_SIZE = 224


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the end-to-end GNMEncoder gradient connectivity check."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('gnm-repo', 'smirk-repo', 'model', 'checkpoint', 'image', 'output'):
        parser.add_argument(f'--{option}', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    return parser.parse_args()


def load_resized_rgb_tensor(image_path: str, device: torch.device) -> torch.Tensor:
    """Load an RGB image resized to 224x224 in [0, 1] as a ``(1, 3, 224, 224)`` tensor."""
    # Diagnostic resize only, not the production landmark-centered crop.
    pixels = np.array(Image.open(image_path).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))).copy()
    return (torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255.0).to(device)


def collect_branch_gradients(
    encoder: torch.nn.Module,
    branch_names: Iterable[str],
) -> Dict[str, Dict[str, float]]:
    """Verify finite non-zero gradients on both head and backbone weights for each encoder branch."""
    gradients: Dict[str, Dict[str, float]] = {}
    for branch_name in branch_names:
        branch = getattr(encoder, branch_name)
        backbone_grads = [param.grad for param in branch.encoder.parameters() if param.grad is not None]
        if not backbone_grads or not all(torch.isfinite(grad).all() for grad in backbone_grads):
            raise RuntimeError(f'Missing or nonfinite backbone gradients in {branch_name}')
        head_grad = branch.head.weight.grad
        if head_grad is None or not torch.isfinite(head_grad).all():
            raise RuntimeError(f'Missing or nonfinite head gradient in {branch_name}')

        head_norm = head_grad.norm().item()
        backbone_norm = sum(grad.square().sum().item() for grad in backbone_grads) ** 0.5
        if head_norm <= 0.0 or backbone_norm <= 0.0:
            raise RuntimeError(f'Zero gradient norm in {branch_name}')
        gradients[branch_name] = {'head_norm': head_norm, 'backbone_norm': backbone_norm}
    return gradients


def main() -> None:
    """Run a forward and backward pass through GNMEncoder, GNM, and GNMRenderer."""
    args = parse_args()
    sys.path[:0] = [
        args.gnm_repo,
        args.smirk_repo,
        str(Path(__file__).resolve().parents[1] / 'src'),
    ]
    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    torch.set_num_threads(4)
    torch.manual_seed(123)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable, refusing CPU fallback')

    model = gnm_pytorch.GNM.from_custom_file(args.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)
    camera = compute_neutral_camera(model, renderer.vertex_ids)

    encoder = GNMEncoder(model, camera).to(device).eval()
    try:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
    loaded = encoder.load_smirk_backbones(checkpoint)

    image = load_resized_rgb_tensor(args.image, device)
    params = encoder(image)
    gnm_inputs = {key: value for key, value in params.items() if key != 'camera'}
    vertices = model(**gnm_inputs)
    rendered = renderer(vertices, params['camera'])['rendered_img']
    if not torch.isfinite(rendered).all() or not (rendered != 0).any():
        raise RuntimeError('Rendered output is empty or nonfinite')

    ramp = torch.linspace(0.5, 1.5, IMAGE_SIZE, device=device)[None, None, None, :]
    (rendered * ramp).mean().backward()
    gradients = collect_branch_gradients(encoder, loaded)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_u8 = (rendered[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    Image.fromarray(image_u8).save(output_dir / 'untrained_gnm.png')

    report = {
        'device': str(device),
        'loaded_backbone_tensors': loaded,
        'output_shapes': {key: list(value.shape) for key, value in params.items()},
        'gradient_norms': gradients,
        'scope': (
            'CPU connectivity test with new untrained heads, not image reconstruction accuracy. '
            'Head joint only, with neck, eye rotations, and root translation fixed. '
            'Full identity/expression spaces provisional.'
        ),
    }
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
