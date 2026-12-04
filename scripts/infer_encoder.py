"""Standalone GNM-SMIRK inference script with zero FLAME dependency.

Runs ``Input Image -> GNMEncoder -> GNM -> GNMRenderer (hockey_mask) -> Frozen SmirkGenerator``
and saves per-image outputs plus a side-by-side comparison grid.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.transform import estimate_transform, warp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import build_gnm_masked_input
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.gnm_renderer import SMIRK_IMAGE_SIZE


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone GNMEncoder inference."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder-checkpoint', type=Path, required=True, help='Trained GNMEncoder checkpoint (best.pt)')
    parser.add_argument('--images', nargs='+', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def load_torch_checkpoint(path: Path) -> Dict[str, Any]:
    """Load a PyTorch checkpoint safely across PyTorch 1.x and 2.x versions."""
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def crop_input_image(path: Path, run_mediapipe: Any) -> Tuple[torch.Tensor, np.ndarray]:
    """Detect MediaPipe landmarks and return a 224x224 RGB tensor in [0, 1] plus landmarks."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f'Cannot read image: {path}')
    landmarks = run_mediapipe(bgr)
    if landmarks is None:
        raise ValueError(f'No face detected in {path}')
    landmarks_2d = landmarks[:, :2]
    left, top = landmarks_2d.min(axis=0)
    right, bottom = landmarks_2d.max(axis=0)
    crop_size = int(((right - left + bottom - top) / 2.0) * 1.4)
    center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
    src_pts = np.array([
        [center_x - crop_size / 2.0, center_y - crop_size / 2.0],
        [center_x - crop_size / 2.0, center_y + crop_size / 2.0],
        [center_x + crop_size / 2.0, center_y - crop_size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    transform = estimate_transform('similarity', src_pts, dst_pts)
    warped = warp(bgr, transform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), preserve_range=True).astype(np.uint8)
    warped_lm = (transform.params @ np.column_stack([landmarks_2d, np.ones(len(landmarks_2d))]).T).T[:, :2]
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)[None], warped_lm.astype(np.float32)


def tensor_to_u8(tensor: torch.Tensor) -> np.ndarray:
    """Convert a ``(1, 3, H, W)`` float tensor in ``[0, 1]`` to an HWC uint8 array."""
    return (tensor[0].detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)


def main() -> None:
    """Run standalone GNM inference and write ``inference_grid.png``."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = [path.resolve() for path in args.images]

    sys.path[:0] = [str(gnm_repo), str(smirk_repo), str(REPO_ROOT / 'src')]
    os.chdir(smirk_repo)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from src.smirk_generator import SmirkGenerator
    try:
        from datasets.base_dataset import create_mask
    except ImportError:
        from utils.image_utils import create_mask
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    gnm_renderer = GNMRenderer(gnm).to(device).eval()

    enc_ckpt = load_torch_checkpoint(args.encoder_checkpoint.resolve())
    initial_camera = enc_ckpt.get('initial_camera', compute_neutral_camera(gnm, gnm_renderer.vertex_ids))
    restrict_dims = bool(enc_ckpt.get('restrict_facial_dims', True))
    encoder = GNMEncoder(gnm, initial_camera, restrict_facial_dims=restrict_dims).to(device).eval()
    encoder.load_state_dict(enc_ckpt.get('encoder_state_dict', enc_ckpt), strict=True)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5).to(device).eval()
    gen_weights = {
        key[len('smirk_generator.'):]: val
        for key, val in smirk_ckpt.items()
        if key.startswith('smirk_generator.')
    }
    generator.load_state_dict(gen_weights, strict=True)

    rows: List[np.ndarray] = []
    with torch.no_grad():
        for path in image_paths:
            image, lm_px = crop_input_image(path, run_mediapipe)
            image_dev = image.to(device)
            lm_dev = torch.from_numpy(lm_px)[None].to(device)

            params = encoder(image_dev)
            gnm_inputs = {key: val for key, val in params.items() if key != 'camera'}
            vertices = gnm(**gnm_inputs)
            rendered = gnm_renderer(vertices, params['camera'])['rendered_img']
            masked_input = build_gnm_masked_input(image_dev, lm_dev, rendered, create_mask, masking_module)
            reconstructed = generator(torch.cat([rendered, masked_input], dim=1))

            strip = np.concatenate(
                [tensor_to_u8(image_dev), tensor_to_u8(rendered), tensor_to_u8(reconstructed)],
                axis=1,
            )
            Image.fromarray(strip).save(output_dir / f'{path.stem}_gnm_smirk.png')
            rows.append(strip)

    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(output_dir / 'inference_grid.png')
    print(f'Saved {len(rows)} standalone GNM-SMIRK reconstructions to {output_dir}', flush=True)


if __name__ == '__main__':
    main()
