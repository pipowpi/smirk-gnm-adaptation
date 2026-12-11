"""Dataset loader, MediaPipe-to-68 mapping, augmentation, and standalone GNM masking."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from smirk_gnm.constants import SMIRK_IMAGE_SIZE

# Canonical MediaPipe FaceMesh (468/478-point) indices matching the iBUG 68-landmark layout:
# 0..16 jaw contour, 17..26 eyebrows, 27..35 nose, 36..47 eyes, 48..59 outer lips, 60..67 inner lips.
MEDIAPIPE_TO_68: Tuple[int, ...] = (
    # Jaw contour (0..16)
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
    # Eyebrows (17..26)
    71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
    # Nose bridge & base (27..35)
    168, 197, 5, 4, 75, 97, 2, 326, 305,
    # Left & right eyes (36..47)
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # Outer lips (48..59)
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    # Inner lips (60..67)
    78, 82, 13, 312, 308, 317, 14, 87,
)

# Exact left/right mirror permutation for standard 68-point iBUG/FAN landmarks under horizontal flip.
IBUG68_FLIP_PERMUTATION: Tuple[int, ...] = (
    # Jaw contour (0..16)
    16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    # Eyebrows (17..26)
    26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
    # Nose bridge (27..30) and nose base (31..35)
    27, 28, 29, 30, 35, 34, 33, 32, 31,
    # Eyes (36..47)
    45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40,
    # Outer lips (48..59)
    54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55,
    # Inner lips (60..67)
    64, 63, 62, 61, 60, 67, 66, 65,
)


def mediapipe_to_68(landmarks_px: np.ndarray) -> np.ndarray:
    """Extract standard 68-point facial landmarks from MediaPipe 468/478-point coordinates."""
    pts = np.asarray(landmarks_px, dtype=np.float32)
    if pts.shape[0] == 68:
        return pts[:, :2].copy()
    if pts.shape[0] < 468:
        raise ValueError(f'Expected 68 or >=468 landmarks, got shape {pts.shape}')
    return pts[list(MEDIAPIPE_TO_68), :2].copy()


def flip_landmarks_68_horizontal(
    landmarks_68_px: np.ndarray,
    image_size: int = SMIRK_IMAGE_SIZE,
) -> np.ndarray:
    """Mirror 68-point pixel coordinates horizontally and swap left/right anatomical indices."""
    flipped = np.asarray(landmarks_68_px, dtype=np.float32).copy()
    flipped[:, 0] = (image_size - 1.0) - flipped[:, 0]
    return flipped[list(IBUG68_FLIP_PERMUTATION)]


def apply_affine_to_sample(
    pixels: np.ndarray,
    landmarks_px: np.ndarray,
    landmarks_68_px: np.ndarray,
    angle_deg: float,
    scale: float,
    tx: float,
    ty: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp an RGB float image and transform both landmark sets with the exact 2x3 affine matrix."""
    import cv2

    height, width = pixels.shape[:2]
    center = ((width - 1.0) * 0.5, (height - 1.0) * 0.5)
    mat = cv2.getRotationMatrix2D(center, float(angle_deg), float(scale))
    mat[0, 2] += float(tx)
    mat[1, 2] += float(ty)

    warped = cv2.warpAffine(
        pixels, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    ).astype(np.float32)

    def _transform_pts(pts: np.ndarray) -> np.ndarray:
        out = np.asarray(pts, dtype=np.float32).copy()
        xy = out[:, :2]
        ones = np.ones((xy.shape[0], 1), dtype=np.float32)
        out[:, :2] = (np.concatenate([xy, ones], axis=1) @ mat.T).astype(np.float32)
        return out

    return warped, _transform_pts(landmarks_px), _transform_pts(landmarks_68_px)


def apply_input_occlusion_and_blur(pixels: np.ndarray) -> np.ndarray:
    """Apply encoder-input-only forehead/patch occlusion, gamma jitter, and mild blur.

    Simulates headbands/bandanas/bangs (like test_image1) and compressed in-the-wild
    screenshots while supervision targets stay unoccluded.
    """
    import cv2

    out = pixels.copy()
    height, width = out.shape[:2]

    # 35% chance of forehead strip occlusion (bandana/hat/hair) or small random patch cutout.
    if float(torch.rand(())) < 0.35:
        fill_color = np.array(
            [float(torch.rand(())), float(torch.rand(())), float(torch.rand(()))], dtype=np.float32
        )
        if float(torch.rand(())) < 0.65:
            # Top forehead strip covering 14%..28% of crop height.
            strip_h = int(height * (0.14 + 0.14 * float(torch.rand(()))))
            out[:strip_h, :, :] = fill_color
        else:
            patch_h = int(height * (0.12 + 0.12 * float(torch.rand(()))))
            patch_w = int(width * (0.12 + 0.14 * float(torch.rand(()))))
            y0 = int(float(torch.rand(())) * max(1, height - patch_h))
            x0 = int(float(torch.rand(())) * max(1, width - patch_w))
            out[y0:y0 + patch_h, x0:x0 + patch_w, :] = fill_color

    # 30% chance of mild gamma jitter and 25% chance of mild Gaussian blur.
    if float(torch.rand(())) < 0.30:
        gamma = 0.85 + 0.30 * float(torch.rand(()))
        out = np.power(np.clip(out, 1e-6, 1.0), gamma).astype(np.float32)
    if float(torch.rand(())) < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.6 + 0.6 * float(torch.rand(()))).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


class FaceCropDataset(Dataset):
    """Loads preprocessed 224x224 face crops and 2D MediaPipe landmarks from a manifest."""

    def __init__(
        self,
        data_dir: Path,
        split: str = 'train',
        augment: bool = False,
        robust_augment: bool = False,
        hflip_prob: float = 0.5,
        color_jitter: float = 0.08,
    ) -> None:
        """Initialize dataset from ``<data_dir>/manifest.json`` for ``train`` or ``val`` split."""
        self.data_dir = Path(data_dir)
        self.augment = augment or robust_augment
        self.robust_augment = robust_augment
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter
        manifest_path = self.data_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f'Missing {manifest_path}. Run scripts/prepare_dataset.py first.'
            )
        manifest = json.loads(manifest_path.read_text())
        records = [item for item in manifest['samples'] if item.get('split', 'train') == split]
        if not records:
            raise ValueError(f'No samples found for split={split!r} in {manifest_path}')
        self.records: List[Dict[str, str]] = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return ``image`` ``(3, 224, 224)`` in ``[0, 1]``, ``landmarks_px``, and ``landmarks_68_px``."""
        record = self.records[index]
        img_path = self.data_dir / record['crop']
        lm_path = self.data_dir / record['landmarks']

        pixels = np.array(Image.open(img_path).convert('RGB'), dtype=np.float32) / 255.0
        landmarks_px = np.load(lm_path).astype(np.float32)
        landmarks_68_px = mediapipe_to_68(landmarks_px)

        if self.augment:
            if self.hflip_prob > 0.0 and float(torch.rand(())) < self.hflip_prob:
                pixels = np.ascontiguousarray(pixels[:, ::-1, :])
                landmarks_px = landmarks_px.copy()
                landmarks_px[:, 0] = (SMIRK_IMAGE_SIZE - 1.0) - landmarks_px[:, 0]
                landmarks_68_px = flip_landmarks_68_horizontal(landmarks_68_px, SMIRK_IMAGE_SIZE)

            if self.robust_augment and float(torch.rand(())) < 0.7:
                angle = (float(torch.rand(())) * 2.0 - 1.0) * 12.0
                scale = 1.0 + (float(torch.rand(())) * 2.0 - 1.0) * 0.08
                tx = (float(torch.rand(())) * 2.0 - 1.0) * 0.05 * SMIRK_IMAGE_SIZE
                ty = (float(torch.rand(())) * 2.0 - 1.0) * 0.05 * SMIRK_IMAGE_SIZE
                pixels, landmarks_px, landmarks_68_px = apply_affine_to_sample(
                    pixels, landmarks_px, landmarks_68_px, angle_deg=angle, scale=scale, tx=tx, ty=ty
                )

            if self.color_jitter > 0.0:
                brightness = 1.0 + (float(torch.rand(())) * 2.0 - 1.0) * self.color_jitter
                contrast = 1.0 + (float(torch.rand(())) * 2.0 - 1.0) * self.color_jitter
                mean_rgb = pixels.mean(axis=(0, 1), keepdims=True)
                pixels = np.clip((pixels - mean_rgb) * contrast + mean_rgb * brightness, 0.0, 1.0)

        encoder_pixels = pixels
        if self.robust_augment:
            encoder_pixels = apply_input_occlusion_and_blur(pixels)

        image = torch.from_numpy(pixels).permute(2, 0, 1)
        encoder_image = torch.from_numpy(encoder_pixels).permute(2, 0, 1)
        return {
            'image': image,
            'encoder_image': encoder_image,
            'landmarks_px': torch.from_numpy(landmarks_px),
            'landmarks_68_px': torch.from_numpy(landmarks_68_px),
            'name': record['name'],
        }


def pixels_to_ndc(landmarks_px: Tensor, image_size: int = SMIRK_IMAGE_SIZE) -> Tensor:
    """Convert pixel coordinates in ``[0, image_size]`` to SMIRK NDC coordinates in ``[-1, 1]``."""
    return (landmarks_px / (image_size / 2.0)) - 1.0


def build_gnm_masked_input(
    images: Tensor,
    landmarks_px: Tensor,
    rendered_gnm: Tensor,
    create_mask_fn: Any,
    masking_module: Any,
    sparse_point_ratio: float = 0.01,
    deterministic_seed: Optional[int] = None,
    exclude_hint_mask: Optional[Tensor] = None,
) -> Tensor:
    """Build SMIRK translator's masked-photo input using only GNM's render and 2D landmarks.

    Zero FLAME dependency: samples sparse appearance hint pixels uniformly inside
    GNM's rendered face silhouette instead of FLAME triangle probabilities.
    Pass ``deterministic_seed`` during validation/evaluation so metrics are noise-free.
    When ``exclude_hint_mask`` ``(B, 1, H, W)`` is provided during training, sparse RGB
    hints are suppressed inside the masked region (e.g., mouth+nose ROI) so the frozen
    translator cannot cheat from RGB hints and the 3D mesh must carry the expression.
    """
    batch_size, _, height, width = images.shape
    device = images.device

    hulls = []
    for idx in range(batch_size):
        lm_np = landmarks_px[idx].detach().cpu().numpy()
        hulls.append(torch.from_numpy(create_mask_fn(lm_np, (height, width))).float())
    hull_mask = torch.stack(hulls, dim=0).unsqueeze(1).to(device)

    render_mask = (rendered_gnm.detach().abs().sum(dim=1, keepdim=True) > 0).float()

    # Sample sparse RGB hint pixels strictly inside GNM's rendered face region.
    if deterministic_seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(deterministic_seed))
        rand_vals = torch.rand((batch_size, 1, height, width), device=device, generator=generator)
    else:
        rand_vals = torch.rand((batch_size, 1, height, width), device=device)
    point_mask = (rand_vals < sparse_point_ratio).float() * render_mask
    if exclude_hint_mask is not None:
        point_mask = point_mask * (1.0 - exclude_hint_mask.clamp(0.0, 1.0))

    return masking_module.masking(images, hull_mask, images * point_mask, 10, rendered_mask=render_mask)


def transfer_sparse_face_pixels(
    images: Tensor,
    src_verts_ndc: Tensor,
    dst_verts_ndc: Tensor,
    target_render_mask: Tensor,
    num_points: int = 250,
    deterministic_seed: Optional[int] = None,
) -> Tensor:
    """Warp sparse RGB appearance hints from source GNM vertices to deformed target vertices.

    Implements SMIRK-style vertex pixel transfer directly on GNM's ``hockey_mask``
    vertices (zero FLAME dependency) so expression-swapped cycle passes move skin,
    lip, and brow hint pixels with the deformed geometry instead of leaving stale
    pixels inside a newly opened mouth or furrowed brow.
    """
    batch_size, channels, height, width = images.shape
    num_verts = src_verts_ndc.shape[1]
    sample_count = min(max(1, int(num_points)), num_verts)
    device = images.device

    if deterministic_seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(deterministic_seed))
        vert_idx = torch.randint(0, num_verts, (batch_size, sample_count), device=device, generator=gen)
    else:
        vert_idx = torch.randint(0, num_verts, (batch_size, sample_count), device=device)

    gather_idx = vert_idx.unsqueeze(-1).expand(-1, -1, 2)
    src_xy = torch.gather(src_verts_ndc[..., :2], 1, gather_idx)
    dst_xy = torch.gather(dst_verts_ndc[..., :2], 1, gather_idx)

    # Reject vertices projected outside the [-1, 1] image frame in either pose/expression.
    valid = (
        (src_xy[..., 0] >= -1.0) & (src_xy[..., 0] <= 1.0)
        & (src_xy[..., 1] >= -1.0) & (src_xy[..., 1] <= 1.0)
        & (dst_xy[..., 0] >= -1.0) & (dst_xy[..., 0] <= 1.0)
        & (dst_xy[..., 1] >= -1.0) & (dst_xy[..., 1] <= 1.0)
    )

    # Sample source RGB at src_xy via bilinear grid_sample: (B, C, M, 1) -> (B, C, M).
    sampled_rgb = F.grid_sample(
        images,
        src_xy.unsqueeze(2),
        mode='bilinear',
        padding_mode='border',
        align_corners=False,
    ).squeeze(-1)
    sampled_rgb = sampled_rgb * valid.unsqueeze(1).to(sampled_rgb.dtype)

    dst_x = ((dst_xy[..., 0] + 1.0) * 0.5 * width).floor().long().clamp(0, width - 1)
    dst_y = ((dst_xy[..., 1] + 1.0) * 0.5 * height).floor().long().clamp(0, height - 1)
    flat_dst = dst_y * width + dst_x

    canvas = images.new_zeros((batch_size, channels, height * width))
    canvas.scatter_(2, flat_dst.unsqueeze(1).expand(-1, channels, -1), sampled_rgb)
    return canvas.view(batch_size, channels, height, width) * target_render_mask


def build_gnm_transferred_masked_input(
    images: Tensor,
    landmarks_px: Tensor,
    rendered_target: Tensor,
    src_verts_ndc: Tensor,
    dst_verts_ndc: Tensor,
    create_mask_fn: Any,
    masking_module: Any,
    num_points: int = 250,
    deterministic_seed: Optional[int] = None,
) -> Tensor:
    """Build SMIRK translator's masked input for an expression-swapped cycle pass using pixel transfer."""
    batch_size, _, height, width = images.shape
    device = images.device

    hulls = []
    for idx in range(batch_size):
        lm_np = landmarks_px[idx].detach().cpu().numpy()
        hulls.append(torch.from_numpy(create_mask_fn(lm_np, (height, width))).float())
    hull_mask = torch.stack(hulls, dim=0).unsqueeze(1).to(device)

    target_render_mask = (rendered_target.detach().abs().sum(dim=1, keepdim=True) > 0).float()
    transferred_points = transfer_sparse_face_pixels(
        images,
        src_verts_ndc,
        dst_verts_ndc,
        target_render_mask,
        num_points=num_points,
        deterministic_seed=deterministic_seed,
    )
    return masking_module.masking(
        images, hull_mask, transferred_points, 10, rendered_mask=target_render_mask
    )
