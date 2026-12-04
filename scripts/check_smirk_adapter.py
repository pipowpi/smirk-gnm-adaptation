"""Verify GNM -> SMIRK-style image gradients without FLAME fitting or training."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch
from PIL import Image

IMAGE_SIZE = 224


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the GNM-to-SMIRK renderer adapter check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gnm-repo', required=True)
    parser.add_argument('--smirk-repo', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    return parser.parse_args()


def collect_gradient_norms(named_tensors: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Validate finite non-zero gradients across GNM and camera tensors and return L2 norms."""
    norms: Dict[str, float] = {}
    for name, tensor in named_tensors.items():
        if tensor.grad is None or not torch.isfinite(tensor.grad).all():
            raise RuntimeError(f'Missing or nonfinite gradient for {name}')
        norm = tensor.grad.norm().item()
        if norm <= 0.0:
            raise RuntimeError(f'Zero gradient norm for {name}')
        norms[name] = norm
    return norms


def main() -> None:
    """Verify GNMRenderer produces valid SMIRK-format renders and gradients without mutating vertices."""
    args = parse_args()
    sys.path[:0] = [
        args.gnm_repo,
        args.smirk_repo,
        str(Path(__file__).resolve().parents[1] / 'src'),
    ]
    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = gnm_pytorch.GNM.from_custom_file(args.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)

    params = {
        'identity': torch.zeros(1, model.identity_dim, device=device, requires_grad=True),
        'expression': torch.zeros(1, model.expression_dim, device=device, requires_grad=True),
        'rotations': torch.zeros(1, model.num_joints, 3, device=device, requires_grad=True),
        'translation': torch.zeros(1, 3, device=device, requires_grad=True),
    }
    camera = compute_neutral_camera(model, renderer.vertex_ids)[None].detach().requires_grad_()

    vertices = model(**params)
    original_vertices = vertices.detach().clone()
    rendered_rgb = renderer(vertices, camera)['rendered_img']

    if not torch.equal(vertices.detach(), original_vertices):
        raise RuntimeError('Renderer mutated input geometry tensor')
    if rendered_rgb.shape != (1, 3, IMAGE_SIZE, IMAGE_SIZE) or not torch.isfinite(rendered_rgb).all():
        raise RuntimeError(f'Invalid rendered image shape or values: {tuple(rendered_rgb.shape)}')

    visible = rendered_rgb.abs().sum(dim=1) > 0
    if not visible.any():
        raise RuntimeError('Rendered GNM image has no visible foreground pixels')

    ramp = torch.linspace(0.5, 1.5, IMAGE_SIZE, device=device)[None, None, None, :]
    (rendered_rgb * ramp).mean().backward()
    grad_norms = collect_gradient_norms({**params, 'camera': camera})

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_u8 = (rendered_rgb[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')
    Image.fromarray(image_u8).save(output_dir / 'gnm_smirk_render.png')

    report = {
        'device': args.device,
        'region': 'hockey_mask (provisional)',
        'vertices': len(renderer.vertex_ids),
        'triangles': renderer.faces.shape[1],
        'camera': camera.detach().cpu().tolist(),
        'visible_pixels': int(visible.sum()),
        'gradient_norms': grad_norms,
        'scope': (
            'Same SMIRK projection, directional lighting, color, rasterization. '
            'GNM region and neutral framing are not calibrated to FLAME or a real input image.'
        ),
    }
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
