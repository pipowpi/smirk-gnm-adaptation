"""Verify GNM -> SMIRK-style image gradients without FLAME fitting or training."""
import argparse
import json
from pathlib import Path
import sys
import torch
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gnm-repo', required=True)
    p.add_argument('--smirk-repo', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    sys.path[:0] = [a.gnm_repo, a.smirk_repo, str(Path(__file__).resolve().parents[1] / 'src')]
    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_renderer import GNMRenderer
    torch.set_num_threads(4)
    device = torch.device(a.device)
    model = gnm_pytorch.GNM.from_custom_file(a.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)
    params = { 'identity': torch.zeros(1, model.identity_dim, device=device, requires_grad=True),
        'expression': torch.zeros(1, model.expression_dim, device=device, requires_grad=True),
        'rotations': torch.zeros(1, model.num_joints, 3, device=device, requires_grad=True),
        'translation': torch.zeros(1, 3, device=device, requires_grad=True)}
    # Fixed neutral-region framing, not FLAME fitting or per-output normalization.
    neutral = model.template_vertex_positions[renderer.vertex_ids].detach()
    center = (neutral.amin(0) + neutral.amax(0)) / 2
    scale = 1.6 / (neutral.amax(0) - neutral.amin(0))[:2].max()
    camera = torch.stack([scale, -center[0], -center[1]])[None].detach().requires_grad_()
    vertices = model(**params)
    original = vertices.detach().clone()
    result = renderer(vertices, camera)
    rgb = result['rendered_img']
    assert torch.equal(vertices.detach(), original), 'Renderer mutated geometry'
    assert rgb.shape == (1, 3, 224, 224) and torch.isfinite(rgb).all()
    visible = rgb.abs().sum(dim=1) > 0
    assert visible.any()
    ramp = torch.linspace(.5, 1.5, 224, device=device)[None, None, None, :]
    (rgb * ramp).mean().backward()
    grads = {}
    for name, tensor in dict(params, camera=camera).items():
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), name
        norm = tensor.grad.norm().item()
        assert norm > 0, name
        grads[name] = norm
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()*255).astype('uint8')).save(out/'gnm_smirk_render.png')
    report = {'device': a.device, 'region': 'hockey_mask (provisional)',
        'vertices': len(renderer.vertex_ids), 'triangles': renderer.faces.shape[1],
        'camera': camera.detach().cpu().tolist(), 'visible_pixels': int(visible.sum()),
        'gradient_norms': grads,
        'scope': 'Same SMIRK projection, directional lighting, color, rasterization. GNM region and neutral framing are not calibrated to FLAME or a real input image.'}
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
