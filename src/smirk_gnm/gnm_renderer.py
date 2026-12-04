"""Standalone GNM front-face adapter for SMIRK's differentiable PyTorch3D renderer.

Note:
    The upstream SMIRK repository must be on ``sys.path`` before importing this
    module so ``src.renderer.renderer.Renderer`` can be resolved.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

from src.renderer.renderer import Renderer
from src.renderer.util import batch_orth_proj, face_vertices


class GNMRenderer(Renderer):
    """Renders GNM's native ``hockey_mask`` front-face region in SMIRK's format.

    Subclasses SMIRK's :class:`Renderer` to reuse its exact directional lighting,
    orthographic projection, and PyTorch3D rasterizer while substituting GNM's
    re-indexed ``hockey_mask`` triangles (zero FLAME mask dependency).
    """

    def __init__(self, model: object) -> None:
        """Build the truncated ``hockey_mask`` face mesh buffers from a loaded GNM model."""
        torch.nn.Module.__init__(self)
        self.image_size = 224

        keep = torch.as_tensor(model.vertex_group('hockey_mask')) > 0.5
        vertex_ids = torch.nonzero(keep, as_tuple=False).flatten()
        all_faces = torch.as_tensor(model.triangles, dtype=torch.long, device=vertex_ids.device)
        face_mask = keep[all_faces].all(dim=1)

        # Re-index retained triangles into the compact [0, len(vertex_ids)) vertex space.
        remap = torch.full((keep.numel(),), -1, dtype=torch.long, device=vertex_ids.device)
        remap[vertex_ids] = torch.arange(len(vertex_ids), device=vertex_ids.device)
        compact_faces = remap[all_faces[face_mask]][None]
        assert compact_faces.numel() and compact_faces.min() >= 0

        self.register_buffer('vertex_ids', vertex_ids)
        self.register_buffer('faces', compact_faces)

        # Match SMIRK's neutral gray (180/255) vertex albedo for frozen translator compatibility.
        albedo = torch.full((1, len(vertex_ids), 3), 180.0 / 255.0, device=vertex_ids.device)
        self.register_buffer('face_colors', face_vertices(albedo, compact_faces))

        # Mesh is already truncated to GNM's hockey_mask, so disable superclass FLAME masking.
        self.render_full_head = True

    def forward(
        self,
        vertices: Tensor,
        cam_params: Tensor,
        **landmarks: Tensor,
    ) -> Dict[str, Tensor]:
        """Project and shade GNM vertices into a ``(B, 3, 224, 224)`` SMIRK-compatible render.

        Args:
            vertices: Full GNM mesh vertices of shape ``(B, 17821, 3)``.
            cam_params: Orthographic camera ``[scale, tx, ty]`` of shape ``(B, 3)``.
            **landmarks: Optional 3D landmark tensors ``(B, K, 3)`` to project into NDC ``(B, K, 2)``.

        Returns:
            Dict containing ``rendered_img`` ``(B, 3, 224, 224)``,
            ``transformed_vertices`` ``(B, 17821, 3)``, and any projected landmark keys.
        """
        # Flip Y and Z to match SMIRK's PyTorch3D NDC camera convention.
        ndc_signs = vertices.new_tensor([1.0, -1.0, -1.0])
        projected = batch_orth_proj(vertices, cam_params) * ndc_signs

        rendered = self.render(
            vertices[:, self.vertex_ids],
            projected[:, self.vertex_ids].clone(),
        )
        outputs: Dict[str, Tensor] = {
            'rendered_img': rendered,
            'transformed_vertices': projected,
        }
        for name, points in landmarks.items():
            outputs[name] = (batch_orth_proj(points, cam_params) * ndc_signs)[..., :2]
        return outputs
