"""Check pretrained backbones -> new GNM heads -> GNM -> SMIRK renderer."""
import argparse
import json
from pathlib import Path
import sys
import torch
from PIL import Image
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['gnm-repo', 'smirk-repo', 'model', 'checkpoint', 'image', 'output']:
        p.add_argument('--' + name, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = p.parse_args()
    sys.path[:0] = [a.gnm_repo, a.smirk_repo, str(Path(__file__).resolve().parents[1] / 'src')]
    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_renderer import GNMRenderer
    from smirk_gnm.gnm_encoder import GNMEncoder
    torch.set_num_threads(4)
    torch.manual_seed(123)
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable, refusing CPU fallback')
    model = gnm_pytorch.GNM.from_custom_file(a.model).to(device).eval()
    renderer = GNMRenderer(model).to(device)
    neutral = model.template_vertex_positions[renderer.vertex_ids].detach()
    center = (neutral.amin(0) + neutral.amax(0)) / 2
    scale = 1.6 / (neutral.amax(0) - neutral.amin(0))[:2].max()
    camera = torch.stack([scale, -center[0], -center[1]])
    encoder = GNMEncoder(model, camera).to(device).eval()
    loaded = encoder.load_smirk_backbones(torch.load(a.checkpoint, map_location='cpu', weights_only=True))
    # Input is a diagnostic resize, not the production landmark crop.
    image = np.array(Image.open(a.image).convert('RGB').resize((224, 224))).copy()
    image = (torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255).to(device)
    params = encoder(image)
    vertices = model(**{k: v for k, v in params.items() if k != 'camera'})
    rendered = renderer(vertices, params['camera'])['rendered_img']
    assert torch.isfinite(rendered).all() and (rendered != 0).any()
    ramp = torch.linspace(.5, 1.5, 224, device=device)[None, None, None, :]
    (rendered * ramp).mean().backward()
    gradients = {}
    for name in loaded:
        branch = getattr(encoder, name)
        gs = [p.grad for p in branch.encoder.parameters() if p.grad is not None]
        assert gs and all(torch.isfinite(g).all() for g in gs)
        head_grad = branch.head.weight.grad
        assert head_grad is not None and torch.isfinite(head_grad).all()
        head_norm = head_grad.norm().item()
        backbone_norm = sum(g.square().sum().item() for g in gs) ** .5
        assert head_norm > 0 and backbone_norm > 0, name
        gradients[name] = {'head_norm': head_norm, 'backbone_norm': backbone_norm}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rendered[0].detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype('uint8')).save(out/'untrained_gnm.png')
    report = {'device': str(device), 'loaded_backbone_tensors': loaded,
        'output_shapes': {k: list(v.shape) for k, v in params.items()}, 'gradient_norms': gradients,
        'scope': 'CPU connectivity test with new untrained heads, not image reconstruction accuracy. Head joint only, with neck, eye rotations, and root translation fixed. Full identity/expression spaces provisional.'}
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
