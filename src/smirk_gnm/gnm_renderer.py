"""Standalone GNM front-face adapter for SMIRK's differentiable PyTorch3D renderer.

Note:
    The upstream SMIRK repository must be on ``sys.path`` before importing this
    module so ``src.renderer.renderer.Renderer`` can be resolved.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor

from src.renderer.renderer import Renderer
from src.renderer.util import batch_orth_proj, face_vertices

SMIRK_IMAGE_SIZE = 224
SMIRK_ALBEDO_GRAY = 180.0 / 255.0
NDC_SIGNS = (1.0, -1.0, -1.0)
DEFAULT_CAMERA_EXTENT = 1.6
INTERNAL_MOUTH_GROUPS = ('mouth_sock', 'tongue', 'gums', 'teeth')


def get_vertex_group_tensor(model: object, name: str) -> Tensor:
    """Read a GNM vertex group safely whether ``model`` is on CPU or CUDA.

    Upstream ``model.vertex_group(name)`` calls ``np.array(...)`` on the stored
    tensor, which fails once ``model`` has been moved to CUDA.
    """
    if hasattr(model, 'vertex_groups') and hasattr(model, '_vertex_group_names_lookup'):
        group_idx = model._vertex_group_names_lookup[name]
        return torch.as_tensor(model.vertex_groups[group_idx]).detach()
    return torch.as_tensor(model.vertex_group(name)).detach()


def build_skin_exterior_mask(
    model: object,
    exclude_eyes: bool = True,
    exclude_ears: bool = True,
) -> np.ndarray:
    """Return a boolean mask over GNM vertices for exterior facial skin.

    Excludes internal oral cavity groups (mouth sock, tongue, gums, teeth)
    and optionally eyes and ears.
    """
    def _group_cpu(name: str) -> np.ndarray:
        return get_vertex_group_tensor(model, name).cpu().numpy()

    mask = _group_cpu('skin_exterior') > 0.5
    excluded = list(INTERNAL_MOUTH_GROUPS)
    if exclude_eyes:
        excluded.append('eyes')
    if exclude_ears:
        excluded.append('ears')
    for group_name in excluded:
        mask &= _group_cpu(group_name) < 0.5
    return mask


def compute_neutral_camera(
    model: object,
    vertex_ids: Optional[Tensor] = None,
    extent: float = DEFAULT_CAMERA_EXTENT,
) -> Tensor:
    """Compute a fixed orthographic camera ``[scale, tx, ty]`` framing neutral GNM vertices.

    Derived solely from the neutral template so framing never depends on
    predicted pose or expression.
    """
    neutral = model.template_vertex_positions.detach()
    if vertex_ids is not None:
        neutral = neutral[vertex_ids]
    low = neutral.amin(dim=0)
    high = neutral.amax(dim=0)
    center = 0.5 * (low + high)
    span_xy = (high - low)[:2].max()
    if float(span_xy) <= 0.0:
        raise ValueError('Neutral GNM vertex region has degenerate XY span')
    scale = extent / span_xy
    return torch.stack([scale, -center[0], -center[1]])


class GNMRenderer(Renderer):
    """Renders GNM's native ``hockey_mask`` front-face region in SMIRK's format.

    Subclasses SMIRK's :class:`Renderer` to reuse its exact directional lighting,
    orthographic projection, and PyTorch3D rasterizer while substituting GNM's
    re-indexed ``hockey_mask`` triangles (zero FLAME mask dependency).
    """

    def __init__(self, model: object) -> None:
        """Build the truncated ``hockey_mask`` face mesh buffers from a loaded GNM model."""
        torch.nn.Module.__init__(self)
        self.image_size = SMIRK_IMAGE_SIZE

        keep = get_vertex_group_tensor(model, 'hockey_mask') > 0.5
        vertex_ids = torch.nonzero(keep, as_tuple=False).flatten()
        all_faces = torch.as_tensor(model.triangles, dtype=torch.long, device=vertex_ids.device)
        face_mask = keep[all_faces].all(dim=1)

        # Re-index retained triangles into the compact [0, len(vertex_ids)) vertex space.
        remap = torch.full((keep.numel(),), -1, dtype=torch.long, device=vertex_ids.device)
        remap[vertex_ids] = torch.arange(len(vertex_ids), device=vertex_ids.device)
        compact_faces = remap[all_faces[face_mask]][None]
        if compact_faces.numel() == 0 or int(compact_faces.min()) < 0:
            raise ValueError('GNM hockey_mask produced an empty or invalid triangle buffer')

        self.register_buffer('vertex_ids', vertex_ids)
        self.register_buffer('faces', compact_faces)

        # Match SMIRK's neutral gray (180/255) vertex albedo for frozen translator compatibility.
        albedo = torch.full((1, len(vertex_ids), 3), SMIRK_ALBEDO_GRAY, device=vertex_ids.device)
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
        ndc_signs = vertices.new_tensor(NDC_SIGNS)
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
