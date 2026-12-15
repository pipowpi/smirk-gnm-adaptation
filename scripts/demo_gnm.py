"""SMIRK-compatible GNM demo entrypoint mirroring upstream SMIRK's demo.py CLI.

Supports single images or image directories with ``--crop``, ``--use_smirk_generator``,
and ``--render_orig`` while running standalone GNM (zero FLAME dependency). Works in
both the baseline SMIRK env (Python 3.9 / PyTorch 2.0.1) and the newer GNM env
(Python 3.12 / PyTorch 2.7.1).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from skimage.transform import estimate_transform, warp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.clay_adapter import ClayAdapter
from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import build_gnm_masked_input
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
)

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def parse_args() -> argparse.Namespace:
    """Parse SMIRK demo.py-compatible CLI arguments for standalone GNM inference."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_path', type=Path, required=True, help='Path to an input image or directory of images')
    parser.add_argument('--encoder_checkpoint', type=Path, required=True, help='Trained GNMEncoder checkpoint (best.pt)')
    parser.add_argument('--checkpoint', type=Path, default=defaults['smirk_checkpoint'], help='SMIRK checkpoint for frozen SmirkGenerator')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--crop', action='store_true', help='Crop faces using MediaPipe landmarks (matches SMIRK demo.py)')
    parser.add_argument('--out_path', type=Path, default=Path('output'), help='Directory to save output comparison grids')
    parser.add_argument('--use_smirk_generator', action='store_true', help='Reconstruct appearance with frozen SmirkGenerator')
    parser.add_argument('--render_orig', action='store_true', help='Warp rendered mesh and reconstruction back into original frame')
    parser.add_argument('--smirk_repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm_repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm_model', type=Path, default=defaults['gnm_model'])
    return parser.parse_args()


# Checkpoint loading and frozen SmirkGenerator setup live in smirk_gnm.runtime.


def discover_inputs(input_path: Path) -> List[Path]:
    """Resolve a single image path or a directory of images into a sorted list."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    raise FileNotFoundError(f'Input path not found: {input_path}')


def crop_face(
    frame_bgr: np.ndarray,
    landmarks: np.ndarray,
    scale: float = 1.4,
    image_size: int = SMIRK_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Compute SMIRK's similarity crop and return ``(cropped_bgr, cropped_lm, transform)``."""
    landmarks_2d = landmarks[:, :2]
    left, top = landmarks_2d.min(axis=0)
    right, bottom = landmarks_2d.max(axis=0)
    size = int(((right - left + bottom - top) / 2.0) * scale)
    center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0

    src_pts = np.array([
        [center_x - size / 2.0, center_y - size / 2.0],
        [center_x - size / 2.0, center_y + size / 2.0],
        [center_x + size / 2.0, center_y - size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, image_size - 1], [image_size - 1, 0]])
    tform = estimate_transform('similarity', src_pts, dst_pts)

    cropped_bgr = warp(
        frame_bgr, tform.inverse, output_shape=(image_size, image_size), preserve_range=True
    ).astype(np.uint8)
    cropped_lm = (tform.params @ np.column_stack([landmarks_2d, np.ones(len(landmarks_2d))]).T).T[:, :2]
    return cropped_bgr, cropped_lm.astype(np.float32), tform


def tensor_to_bgr(tensor: torch.Tensor) -> np.ndarray:
    """Convert a ``(1, 3, H, W)`` RGB float tensor in ``[0, 1]`` to an HWC uint8 BGR image."""
    rgb = (tensor[0].detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def unwarp_to_original(
    cropped_bgr: np.ndarray,
    original_bgr: np.ndarray,
    tform: Any,
    mask_nonzero: bool = False,
) -> np.ndarray:
    """Warp a 224x224 crop back into the original image frame using ``tform``."""
    height, width = original_bgr.shape[:2]
    warped = warp(cropped_bgr, tform, output_shape=(height, width), preserve_range=True).astype(np.uint8)
    if mask_nonzero:
        fg = warped.sum(axis=-1, keepdims=True) > 0
        return np.where(fg, warped, original_bgr)
    valid = warp(
        np.ones((SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), dtype=np.float32),
        tform,
        output_shape=(height, width),
    )[..., None] > 0.5
    return np.where(valid, warped, original_bgr)


@torch.no_grad()
def main() -> None:
    """Run SMIRK-style GNM demo inference and save side-by-side grids to ``--out_path``."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    out_path = args.out_path.resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    input_files = discover_inputs(args.input_path.resolve())
    if not input_files:
        raise SystemExit(f'No supported images found at {args.input_path}')

    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    create_mask = create_face_hull_mask

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    gnm_renderer = GNMRenderer(gnm).to(device).eval()

    enc_ckpt = load_torch_checkpoint(args.encoder_checkpoint.resolve())
    initial_camera = enc_ckpt.get('initial_camera', compute_neutral_camera(gnm, gnm_renderer.vertex_ids))
    restrict_dims = bool(enc_ckpt.get('restrict_facial_dims', True))
    encoder = GNMEncoder(gnm, initial_camera, restrict_facial_dims=restrict_dims).to(device).eval()
    encoder.load_state_dict(enc_ckpt.get('encoder_state_dict', enc_ckpt), strict=True)

    clay_adapter: Optional[ClayAdapter] = None
    if 'clay_adapter_state_dict' in enc_ckpt:
        ch = int(enc_ckpt.get('clay_adapter_channels', 32))
        clay_adapter = ClayAdapter(hidden_channels=ch).to(device).eval()
        clay_adapter.load_state_dict(enc_ckpt['clay_adapter_state_dict'], strict=True)

    generator: Optional[torch.nn.Module] = None
    if args.use_smirk_generator:
        smirk_ckpt = load_torch_checkpoint(args.checkpoint.resolve())
        generator = load_frozen_smirk_generator(smirk_ckpt, device)
        if 'generator_state_dict' in enc_ckpt:
            generator.load_state_dict(enc_ckpt['generator_state_dict'], strict=True)

    for image_path in input_files:
        orig_bgr = cv2.imread(str(image_path))
        if orig_bgr is None:
            print(f'Skipping unreadable image: {image_path}', flush=True)
            continue

        landmarks = run_mediapipe(orig_bgr)
        if landmarks is None:
            print(f'No face detected in {image_path}, skipping', flush=True)
            continue

        tform = None
        if args.crop:
            crop_bgr, crop_lm, tform = crop_face(orig_bgr, landmarks)
        else:
            crop_bgr = cv2.resize(orig_bgr, (SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE))
            scale_x = SMIRK_IMAGE_SIZE / float(orig_bgr.shape[1])
            scale_y = SMIRK_IMAGE_SIZE / float(orig_bgr.shape[0])
            crop_lm = (landmarks[:, :2] * np.array([scale_x, scale_y])).astype(np.float32)

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device)
        lm_tensor = torch.from_numpy(crop_lm)[None].to(device)

        params = encoder(image_tensor)
        gnm_inputs = {key: val for key, val in params.items() if key != 'camera'}
        vertices = gnm(**gnm_inputs)
        rendered = gnm_renderer(vertices, params['camera'])['rendered_img']

        render_bgr = tensor_to_bgr(rendered)
        panels = [orig_bgr if (args.render_orig and tform is not None) else crop_bgr]
        panels.append(
            unwarp_to_original(render_bgr, orig_bgr, tform, mask_nonzero=True)
            if (args.render_orig and tform is not None)
            else render_bgr
        )

        if generator is not None:
            masked_input = build_gnm_masked_input(
                image_tensor, lm_tensor, rendered, create_mask, masking_module,
                deterministic_seed=42,
            )
            gen_clay = clay_adapter(rendered) if clay_adapter is not None else rendered
            reconstructed = generator(torch.cat([gen_clay, masked_input], dim=1))
            recon_bgr = tensor_to_bgr(reconstructed)
            panels.append(
                unwarp_to_original(recon_bgr, orig_bgr, tform, mask_nonzero=False)
                if (args.render_orig and tform is not None)
                else recon_bgr
            )

        grid = np.concatenate(panels, axis=1)
        out_file = out_path / image_path.name
        cv2.imwrite(str(out_file), grid)
        print(f'Saved: {out_file}', flush=True)


if __name__ == '__main__':
    main()
