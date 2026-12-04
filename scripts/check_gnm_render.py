"""GNM-only rendering/gradient smoke test. No FLAME fitting or learned encoder."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVOrthographicCameras, MeshRasterizer, MeshRenderer, RasterizationSettings,
    SoftPhongShader, TexturesVertex, PointLights, look_at_view_transform,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gnm-repo', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.gnm_repo).resolve()))
    from gnm.shape import gnm_pytorch
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = gnm_pytorch.GNM.from_custom_file(args.model).to(device).eval()
    identity = torch.zeros(1, model.identity_dim, device=device, requires_grad=True)
    expression = torch.zeros(1, model.expression_dim, device=device, requires_grad=True)
    rotations = torch.zeros(1, model.num_joints, 3, device=device, requires_grad=True)
    translation = torch.zeros(1, 3, device=device, requires_grad=True)
    vertices = model(identity, expression, rotations, translation)
    assert vertices.ndim == 3 and vertices.shape[0] == 1
    # Fixed diagnostic framing derived from the neutral template, never from
    # the predicted mesh. This is NOT yet SMIRK camera calibration.
    template = model.template_vertex_positions.detach()
    lo, hi = template.amin(0), template.amax(0)
    center = (lo + hi) / 2
    scale = 1.6 / (hi - lo).max()
    verts = (vertices - center) * scale
    faces = torch.as_tensor(model.triangles, device=device, dtype=torch.long)
    mesh = Meshes(verts=verts, faces=faces[None],
                  textures=TexturesVertex(verts_features=torch.full_like(verts, .65)))
    rotation, offset = look_at_view_transform(dist=3, elev=0, azim=0, device=device)
    cameras = FoVOrthographicCameras(device=device, R=rotation, T=offset)
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=RasterizationSettings(
            image_size=224, blur_radius=0, faces_per_pixel=1, bin_size=0)),
        shader=SoftPhongShader(device=device, cameras=cameras,
            lights=PointLights(device=device, location=[[1.0, 1.0, 3.0]])))
    rgba = renderer(mesh)
    rgb = rgba[..., :3]
    foreground = rgba[..., 3] > .5
    assert foreground.any(), 'No visible mesh'
    # A spatially weighted image objective tests image -> geometry -> parameters.
    # This is not a training loss or a claim of finite-difference correctness.
    ramp = torch.linspace(.5, 1.5, 224, device=device)[None, None, :, None]
    loss = (rgb * ramp * foreground[..., None]).mean()
    loss.backward()
    gradients = {}
    for name, tensor in [('identity', identity), ('expression', expression),
                         ('rotations', rotations), ('translation', translation)]:
        grad = tensor.grad
        assert grad is not None and torch.isfinite(grad).all(), name
        norm = grad.norm().item()
        assert norm > 0, name + ' has no image gradient'
        gradients[name] = {'norm': norm, 'nonzero_entries': int((grad != 0).sum())}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb[0].detach().cpu().clamp(0, 1).numpy() * 255).astype('uint8')).save(out / 'neutral_gnm.png')
    np.savez_compressed(out / 'neutral_mesh.npz', vertices=vertices.detach().cpu().numpy(),
                        faces=faces.cpu().numpy(), center=center.cpu().numpy(), scale=scale.cpu().numpy())
    report = {'device': str(device), 'torch': torch.__version__,
              'vertices': int(vertices.shape[1]), 'faces': int(faces.shape[0]),
              'identity_parameters': model.identity_dim, 'expression_parameters': model.expression_dim,
              'joints': model.num_joints, 'visible_pixels': int(foreground.sum()),
              'gradients': gradients,
              'scope': 'Full GNM head, diagnostic camera and Phong shader. No FLAME fit, SMIRK translator, encoder prediction or training.'}
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
