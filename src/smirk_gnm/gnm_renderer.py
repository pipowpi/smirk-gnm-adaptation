"""GNM face adapter to SMIRK's existing differentiable renderer.

Add the SMIRK repository to sys.path before importing this module.
The hockey_mask is a provisional GNM region, not a FLAME correspondence.
"""
import torch
from src.renderer.renderer import Renderer
from src.renderer.util import face_vertices, batch_orth_proj


class GNMRenderer(Renderer):
    def __init__(self, model):
        torch.nn.Module.__init__(self)
        self.image_size = 224
        keep = torch.as_tensor(model.vertex_group('hockey_mask')) > .5
        ids = torch.nonzero(keep, as_tuple=False).flatten()
        faces = torch.as_tensor(model.triangles, dtype=torch.long, device=ids.device)
        faces = faces[keep[faces].all(dim=1)]
        mapping = torch.full((keep.numel(),), -1, dtype=torch.long, device=ids.device)
        mapping[ids] = torch.arange(len(ids), device=ids.device)
        faces = mapping[faces][None]
        assert faces.numel() and faces.min() >= 0
        self.register_buffer('vertex_ids', ids)
        self.register_buffer('faces', faces)
        colors = torch.full((1, len(ids), 3), 180 / 255, device=ids.device)
        self.register_buffer('face_colors', face_vertices(colors, faces))
        # Already restricted to GNM faces. Prevent superclass FLAME masking.
        self.render_full_head = True

    def forward(self, vertices, cam_params, **landmarks):
        projected = batch_orth_proj(vertices, cam_params)
        signs = vertices.new_tensor([1., -1., -1.])
        projected = projected * signs
        rendered = self.render(vertices[:, self.vertex_ids],
                               projected[:, self.vertex_ids].clone())
        outputs = {'rendered_img': rendered, 'transformed_vertices': projected}
        for name, points in landmarks.items():
            outputs[name] = (batch_orth_proj(points, cam_params) * signs)[..., :2]
        return outputs
