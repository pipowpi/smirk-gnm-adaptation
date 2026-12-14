"""Build a native Apache-2.0 barycentric MediaPipe-to-GNM 3D landmark regressor.

Renders the neutral GNM ``hockey_mask`` mesh at 512x512 with PyTorch3D, runs
MediaPipe FaceMesh on the neutral render, and extracts the exact triangle vertex
indices and barycentric weights for all 68 ``MEDIAPIPE_TO_68`` landmarks directly
from the rasterizer fragments (zero FLAME dependency).

Saves:
1. A portable ``.npz`` regressor loaded by :class:`BarycentricLandmarkRegressor`.
2. A 512x512 verification PNG overlaying the regressed 3D landmarks on neutral GNM
   so alignment on brows, eyes, nose, and lip corners can be visually audited.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import NDC_SIGNS
from smirk_gnm.dataset import MEDIAPIPE_TO_68, mediapipe_to_68
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.geometry import get_vertex_group_tensor
from smirk_gnm.mediapipe_regressor import BarycentricLandmarkRegressor
from smirk_gnm.runtime import bootstrap_external_repos, preload_gnm_landmarks_on_device


def parse_args() -> argparse.Namespace:
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-npz', type=Path, required=True, help='Output .npz path for GNM MediaPipe regressor')
    parser.add_argument('--verify-png', type=Path, default=None, help='Optional verification PNG path')
    parser.add_argument('--render-size', type=int, default=512, help='Rasterization resolution (default 512)')
    parser.add_argument('--snap-radius-px', type=int, default=12, help='Max rim snap radius in px for eye/lip holes')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    return parser.parse_args()


def _nearest_valid_pixel(
    pix_to_face: np.ndarray,
    x: float,
    y: float,
    max_radius: int,
) -> Tuple[int, int, float]:
    """Find the closest foreground pixel ``(ix, iy)`` with ``pix_to_face[iy, ix] >= 0``."""
    h, w = pix_to_face.shape
    cx = int(np.clip(round(x), 0, w - 1))
    cy = int(np.clip(round(y), 0, h - 1))
    if pix_to_face[cy, cx] >= 0:
        return cx, cy, 0.0

    y0 = max(0, cy - max_radius)
    y1 = min(h, cy + max_radius + 1)
    x0 = max(0, cx - max_radius)
    x1 = min(w, cx + max_radius + 1)
    patch = pix_to_face[y0:y1, x0:x1]
    ys, xs = np.nonzero(patch >= 0)
    if len(ys) == 0:
        # Global fallback so vertex_indices always stays valid (marked invalid in valid_mask).
        gy, gx = np.nonzero(pix_to_face >= 0)
        d2 = (gx - x) ** 2 + (gy - y) ** 2
        best = int(np.argmin(d2))
        return int(gx[best]), int(gy[best]), float(np.sqrt(d2[best]))

    gx = xs + x0
    gy = ys + y0
    d2 = (gx - x) ** 2 + (gy - y) ** 2
    best = int(np.argmin(d2))
    return int(gx[best]), int(gy[best]), float(np.sqrt(d2[best]))


def _rasterize_neutral_gnm(
    gnm: object,
    gnm_renderer: torch.nn.Module,
    camera: torch.Tensor,
    render_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """Rasterize neutral GNM hockey_mask at ``render_size`` and return clay RGB + fragments."""
    from pytorch3d.renderer import MeshRasterizer, RasterizationSettings
    from pytorch3d.structures import Meshes
    from src.renderer.util import batch_orth_proj, face_vertices, vertex_normals

    neutral_full = gnm.template_vertex_positions.detach().to(device).unsqueeze(0)  # (1, V, 3)
    hm_ids = gnm_renderer.vertex_ids
    faces = gnm_renderer.faces  # (1, F, 3)
    ndc_signs = neutral_full.new_tensor(NDC_SIGNS)
    projected_full = batch_orth_proj(neutral_full, camera.unsqueeze(0)) * ndc_signs
    verts_hm = neutral_full[:, hm_ids]
    proj_hm = projected_full[:, hm_ids]

    # Match SMIRK Renderer's exact PyTorch3D NDC convention (flip X/Y sign for Meshes).
    mesh_verts = proj_hm.clone()
    mesh_verts[..., :2] = -mesh_verts[..., :2]
    mesh_verts[..., 2] = mesh_verts[..., 2] + 10.0

    raster_settings = RasterizationSettings(
        image_size=render_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        cull_backfaces=False,
    )
    rasterizer = MeshRasterizer(raster_settings=raster_settings)
    fragments = rasterizer(Meshes(verts=mesh_verts, faces=faces))
    pix_to_face = fragments.pix_to_face[0, :, :, 0].detach().cpu().numpy()  # (H, W)
    bary = fragments.bary_coords[0, :, :, 0, :].detach().cpu().numpy()  # (H, W, 3)

    # Render clean shaded clay + a warm contrast-tinted variant for reliable MediaPipe detection.
    normals = vertex_normals(verts_hm, faces)
    face_norm = face_vertices(normals, faces)[0]  # (F, 3, 3)
    light_dir = torch.tensor([0.0, 0.15, 1.0], device=device, dtype=torch.float32)
    light_dir = light_dir / light_dir.norm()
    shade_v = (face_norm @ light_dir).clamp(0.15, 1.0).detach().cpu().numpy()  # (F, 3)

    fg = pix_to_face >= 0
    f_safe = np.clip(pix_to_face, 0, faces.shape[1] - 1)
    pixel_shade = (shade_v[f_safe] * bary).sum(axis=-1)
    gray = np.where(fg, np.clip(pixel_shade * 220.0, 0, 255), 25.0).astype(np.uint8)
    clay_rgb = np.stack([gray, gray, gray], axis=-1)

    # Subtle skin + lip tint fallback (only used if MediaPipe misses plain gray clay).
    upper_lip = (get_vertex_group_tensor(gnm, 'upper_lip_region').to(device) > 0.5)[hm_ids]
    lower_lip = (get_vertex_group_tensor(gnm, 'lower_lip_region').to(device) > 0.5)[hm_ids]
    lip_v = (upper_lip | lower_lip).float()
    lip_face = lip_v[faces[0]].detach().cpu().numpy()  # (F, 3)
    lip_px = (lip_face[f_safe] * bary).sum(axis=-1)
    skin_r = np.where(fg, np.clip(pixel_shade * (225.0 - 30.0 * lip_px), 0, 255), 20.0)
    skin_g = np.where(fg, np.clip(pixel_shade * (185.0 - 70.0 * lip_px), 0, 255), 20.0)
    skin_b = np.where(fg, np.clip(pixel_shade * (160.0 - 65.0 * lip_px), 0, 255), 20.0)
    tinted_rgb = np.stack([skin_r, skin_g, skin_b], axis=-1).astype(np.uint8)
    return clay_rgb, tinted_rgb, pix_to_face, bary, neutral_full


def _save_verification_png(
    clay_rgb: np.ndarray,
    mp68_px: np.ndarray,
    proj68_px: np.ndarray,
    valid_mask: np.ndarray,
    out_path: Path,
) -> None:
    """Overlay detected MediaPipe 68 (white rings) vs regressed GNM 3D landmarks (colored dots)."""
    img = Image.fromarray(clay_rgb.copy())
    draw = ImageDraw.Draw(img)
    for k in range(68):
        if k < 17:
            color = (140, 140, 140)
        elif k < 27:
            color = (0, 212, 255)    # Brows: cyan
        elif k < 36:
            color = (80, 230, 120)   # Nose: green
        elif k < 48:
            color = (255, 220, 40)   # Eyes: yellow
        elif k < 60:
            color = (255, 122, 0)    # Outer lips: orange
        else:
            color = (255, 70, 200)   # Inner lips: magenta

        mx, my = float(mp68_px[k, 0]), float(mp68_px[k, 1])
        px, py = float(proj68_px[k, 0]), float(proj68_px[k, 1])
        if valid_mask[k]:
            draw.ellipse((mx - 3, my - 3, mx + 3, my + 3), outline=(255, 255, 255), width=1)
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
        else:
            draw.ellipse((mx - 2, my - 2, mx + 2, my + 2), outline=(220, 60, 60), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if (args.device == 'cpu' or torch.cuda.is_available()) else 'cpu')
    bootstrap_external_repos(args.smirk_repo.resolve(), args.gnm_repo.resolve(), chdir_smirk=True)

    import cv2
    from gnm.shape import gnm_pytorch
    from src.renderer.util import batch_orth_proj
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    preload_gnm_landmarks_on_device(gnm, gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids).to(device)

    clay_rgb, tinted_rgb, pix_to_face, bary, neutral_full = _rasterize_neutral_gnm(
        gnm, gnm_renderer, camera, args.render_size, device
    )

    kpt = run_mediapipe(cv2.cvtColor(clay_rgb, cv2.COLOR_RGB2BGR))
    source_used = 'neutral_gray_clay'
    if kpt is None:
        kpt = run_mediapipe(cv2.cvtColor(tinted_rgb, cv2.COLOR_RGB2BGR))
        source_used = 'neutral_tinted_clay'
    if kpt is None:
        raise RuntimeError('MediaPipe failed to detect neutral GNM face on both gray and tinted renders.')

    mp68_px = mediapipe_to_68(kpt[:, :2])
    hm_ids = gnm_renderer.vertex_ids.detach().cpu().numpy()
    compact_faces = gnm_renderer.faces[0].detach().cpu().numpy()

    vertex_indices = np.zeros((68, 3), dtype=np.int64)
    bary_coords = np.zeros((68, 3), dtype=np.float32)
    valid_mask = np.zeros((68,), dtype=bool)
    snap_dists = np.zeros((68,), dtype=np.float32)

    for k in range(68):
        x, y = float(mp68_px[k, 0]), float(mp68_px[k, 1])
        ix, iy, dist = _nearest_valid_pixel(pix_to_face, x, y, max_radius=args.snap_radius_px)
        f_idx = int(pix_to_face[iy, ix])
        tri_full = hm_ids[compact_faces[f_idx]]
        w = np.clip(bary[iy, ix], 0.0, 1.0).astype(np.float32)
        w_sum = float(w.sum())
        w = (w / w_sum) if w_sum > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

        vertex_indices[k] = tri_full
        bary_coords[k] = w
        snap_dists[k] = dist
        valid_mask[k] = bool(dist <= args.snap_radius_px)

    regressor = BarycentricLandmarkRegressor(
        vertex_indices=torch.from_numpy(vertex_indices),
        bary_coords=torch.from_numpy(bary_coords),
        valid_mask=torch.from_numpy(valid_mask),
    ).to(device)
    regressor.save_npz(args.out_npz)

    # Re-project regressed 3D landmarks back to 512x512 pixels to verify exact alignment.
    with torch.no_grad():
        lm3d = regressor(neutral_full)  # (1, 68, 3)
        ndc = (batch_orth_proj(lm3d, camera.unsqueeze(0)) * neutral_full.new_tensor(NDC_SIGNS))[0, :, :2]
        proj68_px = ((ndc.cpu().numpy() + 1.0) * (args.render_size / 2.0)).astype(np.float32)

    inner = np.arange(17, 68)
    inner_valid = int(valid_mask[inner].sum())
    inner_err = float(np.linalg.norm(proj68_px[inner] - mp68_px[inner], axis=-1).mean())
    print(
        f'Built GNM MediaPipe-68 barycentric regressor ({source_used}) -> {args.out_npz}\n'
        f'  Inner-face (17..67) valid: {inner_valid}/51 | mean reproj error @ {args.render_size}px: {inner_err:.2f} px\n'
        f'  Max snap dist (17..67): {float(snap_dists[inner].max()):.2f} px | Total valid: {int(valid_mask.sum())}/68',
        flush=True,
    )
    if args.verify_png is not None:
        _save_verification_png(clay_rgb, mp68_px, proj68_px, valid_mask, args.verify_png)
        print(f'Saved visual verification overlay to {args.verify_png}', flush=True)


if __name__ == '__main__':
    main()
