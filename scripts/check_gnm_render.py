"""GNM-only rendering and gradient smoke test. No FLAME fitting or learned encoder."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from PIL import Image
from pytorch3d.renderer import (
    FoVOrthographicCameras,
    MeshRasterizer,
    MeshRenderer,
    PointLights,
    RasterizationSettings,
    SoftPhongShader,
    TexturesVertex,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes

IMAGE_SIZE = 224
DIAGNOSTIC_ALBEDO = 0.65
DIAGNOSTIC_EXTENT = 1.6


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the standalone GNM render smoke check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gnm-repo', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    return parser.parse_args()


def build_diagnostic_renderer(device: torch.device) -> MeshRenderer:
    """Create a fixed orthographic SoftPhong PyTorch3D renderer for gradient checks."""
    rotation, offset = look_at_view_transform(dist=3, elev=0, azim=0, device=device)
    cameras = FoVOrthographicCameras(device=device, R=rotation, T=offset)
    raster_settings = RasterizationSettings(
        image_size=IMAGE_SIZE,
        blur_radius=0,
        faces_per_pixel=1,
        bin_size=0,
    )
    return MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftPhongShader(
            device=device,
            cameras=cameras,
            lights=PointLights(device=device, location=[[1.0, 1.0, 3.0]]),
        ),
    )


def verify_parameter_gradients(named_params: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Confirm every GNM parameter group received finite, non-zero image gradients."""
    gradients: Dict[str, Dict[str, float]] = {}
    for name, tensor in named_params.items():
        grad = tensor.grad
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f'Missing or nonfinite gradient for {name}')
        norm = grad.norm().item()
        if norm <= 0.0:
            raise RuntimeError(f'{name} has no image gradient')
        gradients[name] = {'norm': norm, 'nonzero_entries': int((grad != 0).sum())}
    return gradients


def main() -> None:
    """Render the neutral GNM head and verify backward gradient flow to all parameters."""
    args = parse_args()
    sys.path.insert(0, str(Path(args.gnm_repo).resolve()))
    from gnm.shape import gnm_pytorch

    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = gnm_pytorch.GNM.from_custom_file(args.model).to(device).eval()

    params = {
        'identity': torch.zeros(1, model.identity_dim, device=device, requires_grad=True),
        'expression': torch.zeros(1, model.expression_dim, device=device, requires_grad=True),
        'rotations': torch.zeros(1, model.num_joints, 3, device=device, requires_grad=True),
        'translation': torch.zeros(1, 3, device=device, requires_grad=True),
    }
    vertices = model(**params)
    if vertices.ndim != 3 or vertices.shape[0] != 1:
        raise RuntimeError(f'Unexpected GNM vertex tensor shape: {tuple(vertices.shape)}')

    # Fixed diagnostic framing from the neutral template, never from predicted vertices.
    template = model.template_vertex_positions.detach()
    low, high = template.amin(dim=0), template.amax(dim=0)
    center = 0.5 * (low + high)
    scale = DIAGNOSTIC_EXTENT / (high - low).max()
    normalized_vertices = (vertices - center) * scale

    faces = torch.as_tensor(model.triangles, device=device, dtype=torch.long)
    textures = TexturesVertex(verts_features=torch.full_like(normalized_vertices, DIAGNOSTIC_ALBEDO))
    mesh = Meshes(verts=normalized_vertices, faces=faces[None], textures=textures)

    rgba = build_diagnostic_renderer(device)(mesh)
    rgb = rgba[..., :3]
    foreground = rgba[..., 3] > 0.5
    if not foreground.any():
        raise RuntimeError('No visible mesh pixels in diagnostic render')

    # Spatially weighted objective checks image -> geometry -> parameter gradient flow.
    ramp = torch.linspace(0.5, 1.5, IMAGE_SIZE, device=device)[None, None, :, None]
    (rgb * ramp * foreground[..., None]).mean().backward()
    gradients = verify_parameter_gradients(params)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_u8 = (rgb[0].detach().cpu().clamp(0, 1).numpy() * 255).astype('uint8')
    Image.fromarray(image_u8).save(output_dir / 'neutral_gnm.png')
    np.savez_compressed(
        output_dir / 'neutral_mesh.npz',
        vertices=vertices.detach().cpu().numpy(),
        faces=faces.cpu().numpy(),
        center=center.cpu().numpy(),
        scale=scale.cpu().numpy(),
    )

    report = {
        'device': str(device),
        'torch': torch.__version__,
        'vertices': int(vertices.shape[1]),
        'faces': int(faces.shape[0]),
        'identity_parameters': model.identity_dim,
        'expression_parameters': model.expression_dim,
        'joints': model.num_joints,
        'visible_pixels': int(foreground.sum()),
        'gradients': gradients,
        'scope': (
            'Full GNM head, diagnostic camera and Phong shader. '
            'No FLAME fit, SMIRK translator, encoder prediction or training.'
        ),
    }
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
