"""Generate an N x M Identity x Expression 3DMM disentanglement transfer grid.

Encodes ``N`` identity source faces (rows) and ``M`` extreme expression donor faces
(columns) using a trained ``GNMEncoder`` checkpoint, then swaps expression vectors
``(identity_i, expression_j, pose_i, camera_i)`` to verify clean identity/expression
disentanglement in GNM's 170-dim identity + 350-dim expression subspace.

Outputs a labeled ``(N+1) x (M+1)`` 3D clay transfer grid PNG, and optionally a
matching photorealistic neural-rendered transfer grid PNG using ``SmirkGenerator``
with barycentric pixel transfer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import (
    FaceCropDataset,
    build_gnm_transferred_masked_input,
    mediapipe_to_68,
)
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for N x M expression transfer grid generation."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trained GNMEncoder checkpoint (e.g. best.pt)')
    parser.add_argument(
        '--identity-images',
        type=Path,
        nargs='*',
        default=None,
        help='Optional raw identity source photos (cropped via MediaPipe); remaining rows filled from CelebA+FFHQ val',
    )
    parser.add_argument('--num-identities', type=int, default=4, help='Total identity rows in the transfer grid')
    parser.add_argument('--num-expressions', type=int, default=4, help='Total expression donor columns from FEED val')
    parser.add_argument('--feed-dir', type=Path, default=defaults['data_root'] / 'processed/feed_v1')
    parser.add_argument('--celeba-dir', type=Path, default=defaults['data_root'] / 'processed/celeba_ffhq_20k_v1')
    parser.add_argument('--out-clay-path', type=Path, required=True, help='Output PNG path for 4x4 clay transfer grid')
    parser.add_argument(
        '--out-recon-path',
        type=Path,
        default=None,
        help='Optional output PNG path for 4x4 photorealistic SmirkGenerator transfer grid',
    )
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def select_evenly_spaced_indices(total: int, count: int) -> List[int]:
    """Select ``count`` deterministic evenly spaced indices across ``[0, total - 1]``."""
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    return [int(round(val)) for val in np.linspace(0, total - 1, count)]


def select_diverse_extreme_indices(norms: Sequence[float], count: int) -> List[int]:
    """Split ``norms`` into ``count`` equal contiguous segments and pick the peak norm in each.

    Guarantees diverse subjects/expression blocks while picking strong, expressive frames.
    """
    total = len(norms)
    if count <= 0 or total == 0:
        return []
    if count >= total:
        return list(range(total))
    arr = np.asarray(norms, dtype=np.float64)
    edges = np.linspace(0, total, count + 1, dtype=int)
    chosen: List[int] = []
    for seg_idx in range(count):
        lo, hi = int(edges[seg_idx]), max(int(edges[seg_idx]) + 1, int(edges[seg_idx + 1]))
        local_best = int(np.argmax(arr[lo:hi]))
        chosen.append(lo + local_best)
    return chosen


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to ``(H, W, 3)`` uint8 RGB array."""
    return (img.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)


def load_cropped_raw_image(image_path: Path, badge: str) -> Dict[str, Any]:
    """Crop a raw image to 224x224 using MediaPipe landmarks."""
    import cv2
    from skimage.transform import estimate_transform, warp
    from utils.mediapipe_utils import run_mediapipe

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    kpt = run_mediapipe(bgr)
    if kpt is None:
        raise RuntimeError(f'MediaPipe failed on {image_path}')
    kpt_xy = kpt[:, :2]
    left, right = float(kpt_xy[:, 0].min()), float(kpt_xy[:, 0].max())
    top, bottom = float(kpt_xy[:, 1].min()), float(kpt_xy[:, 1].max())
    old_size = (right - left + bottom - top) / 2.0
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old_size * 1.4)
    src_pts = np.array([
        [center[0] - size / 2.0, center[1] - size / 2.0],
        [center[0] - size / 2.0, center[1] + size / 2.0],
        [center[0] + size / 2.0, center[1] - size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    tform = estimate_transform('similarity', src_pts, dst_pts)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cropped = warp(rgb, tform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE)).astype(np.float32)
    cropped_bgr = cv2.cvtColor((np.clip(cropped, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cropped_kpt = run_mediapipe(cropped_bgr)
    if cropped_kpt is None:
        raise RuntimeError(f'MediaPipe failed on cropped {image_path}')
    cropped_xy = cropped_kpt[:, :2].astype(np.float32)
    return {
        'image': torch.from_numpy(cropped).permute(2, 0, 1),
        'landmarks_px': torch.from_numpy(cropped_xy),
        'landmarks_68_px': torch.from_numpy(mediapipe_to_68(cropped_xy).astype(np.float32)),
        'badge': badge,
    }


def stamp_badge(tile: np.ndarray, badge: str) -> np.ndarray:
    """Stamp a compact dark badge onto the top-left corner of a tile."""
    img = Image.fromarray(tile.copy())
    draw = ImageDraw.Draw(img)
    pad_w = max(44, len(badge) * 7 + 10)
    draw.rectangle((4, 4, 4 + pad_w, 20), fill=(18, 18, 22))
    draw.text((8, 6), badge, fill=(245, 245, 250))
    return np.asarray(img)


def compose_transfer_matrix(
    id_tiles: Sequence[np.ndarray],
    expr_tiles: Sequence[np.ndarray],
    matrix_tiles: Sequence[Sequence[np.ndarray]],
    corner_title: str = 'ID (rows) x Expr (cols)',
) -> Image.Image:
    """Stitch an ``(N+1) x (M+1)`` identity-by-expression transfer grid."""
    tile_h, tile_w = id_tiles[0].shape[:2]
    n_rows = len(id_tiles)
    n_cols = len(expr_tiles)
    canvas = Image.new('RGB', ((n_cols + 1) * tile_w, (n_rows + 1) * tile_h), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    # Top-left legend cell
    draw.rectangle((6, 6, tile_w - 6, tile_h - 6), outline=(70, 75, 90), width=1)
    draw.text((16, tile_h // 2 - 24), corner_title, fill=(240, 240, 248))
    draw.text((16, tile_h // 2 - 2), 'Row = Identity (beta)', fill=(160, 210, 255))
    draw.text((16, tile_h // 2 + 16), 'Col = Expression (psi)', fill=(255, 190, 130))

    # Top row: expression donors
    for col_idx, expr_tile in enumerate(expr_tiles):
        canvas.paste(Image.fromarray(expr_tile), ((col_idx + 1) * tile_w, 0))

    # Remaining rows: identity source + transferred renders
    for row_idx, id_tile in enumerate(id_tiles):
        y0 = (row_idx + 1) * tile_h
        canvas.paste(Image.fromarray(id_tile), (0, y0))
        for col_idx, cell_tile in enumerate(matrix_tiles[row_idx]):
            canvas.paste(Image.fromarray(cell_tile), ((col_idx + 1) * tile_w, y0))

    return canvas


def main() -> None:
    """Render 4x4 Identity x Expression transfer grids (clay + optional neural recon)."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    ckpt_resolved = args.checkpoint.resolve()
    ckpt = load_torch_checkpoint(ckpt_resolved)
    restrict = bool(ckpt.get('restrict_facial_dims', True))
    init_cam = ckpt.get('initial_camera', default_camera).to(device)
    encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict).to(device).eval()
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

    generator = None
    if args.out_recon_path is not None:
        smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
        generator = load_frozen_smirk_generator(smirk_ckpt, device)
        if 'generator_state_dict' in ckpt:
            generator.load_state_dict(ckpt['generator_state_dict'], strict=True)
            print(f'Loaded fine-tuned SmirkGenerator weights from {ckpt_resolved}', flush=True)

    # Collect N identity source faces
    id_samples: List[Dict[str, Any]] = []
    if args.identity_images:
        for idx, img_path in enumerate(args.identity_images[:args.num_identities], start=1):
            id_samples.append(load_cropped_raw_image(img_path.resolve(), badge=f'ID-{idx}'))
    remaining_ids = args.num_identities - len(id_samples)
    if remaining_ids > 0:
        celeba_ds = FaceCropDataset(args.celeba_dir.resolve(), split='val', augment=False)
        for k, idx in enumerate(select_evenly_spaced_indices(len(celeba_ds), remaining_ids), start=len(id_samples) + 1):
            sample = dict(celeba_ds[idx])
            sample['badge'] = f'ID-{k}'
            id_samples.append(sample)

    # Scan a deterministic slice of unseen FEED val to pick M diverse, high-expression donors
    feed_ds = FaceCropDataset(args.feed_dir.resolve(), split='val', augment=False)
    scan_indices = select_evenly_spaced_indices(len(feed_ds), min(len(feed_ds), 120))
    expr_norms: List[float] = []
    with torch.no_grad():
        for idx in scan_indices:
            img = feed_ds[idx]['image'].unsqueeze(0).to(device)
            expr = encoder(img)['expression']
            expr_norms.append(float(expr.norm(dim=-1).item()))
    chosen_local = select_diverse_extreme_indices(expr_norms, args.num_expressions)
    expr_samples: List[Dict[str, Any]] = []
    for k, local_pos in enumerate(chosen_local, start=1):
        sample = dict(feed_ds[scan_indices[local_pos]])
        sample['badge'] = f'Expr-{k}'
        expr_samples.append(sample)

    # Encode identity sources and expression donors
    id_params_list: List[Dict[str, torch.Tensor]] = []
    id_src_verts_list: List[torch.Tensor] = []
    expr_params_list: List[Dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for sample in id_samples:
            img = sample['image'].unsqueeze(0).to(device)
            params = encoder(img)
            gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
            verts, _ = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
            out = gnm_renderer(verts, params['camera'])
            id_params_list.append(params)
            id_src_verts_list.append(out['transformed_vertices'][:, gnm_renderer.vertex_ids])
        for sample in expr_samples:
            img = sample['image'].unsqueeze(0).to(device)
            expr_params_list.append(encoder(img))

    # Render N x M cross-transfer matrix
    clay_matrix: List[List[np.ndarray]] = []
    recon_matrix: List[List[np.ndarray]] = []
    with torch.no_grad():
        for row_idx, (id_sample, id_params, src_verts) in enumerate(
            zip(id_samples, id_params_list, id_src_verts_list)
        ):
            clay_row: List[np.ndarray] = []
            recon_row: List[np.ndarray] = []
            id_img = id_sample['image'].unsqueeze(0).to(device)
            id_lm_px = id_sample['landmarks_px'].unsqueeze(0).to(device)
            for col_idx, expr_params in enumerate(expr_params_list):
                swapped_inputs = {
                    'identity': id_params['identity'],
                    'expression': expr_params['expression'],
                    'rotations': id_params['rotations'],
                    'translation': id_params['translation'],
                }
                verts, _ = gnm.vertices_and_landmarks(landmark_type, **swapped_inputs)
                out = gnm_renderer(verts, id_params['camera'])
                clay_render = out['rendered_img']
                clay_row.append(tensor_to_uint8(clay_render[0]))

                if generator is not None:
                    dst_verts = out['transformed_vertices'][:, gnm_renderer.vertex_ids]
                    masked = build_gnm_transferred_masked_input(
                        id_img,
                        id_lm_px,
                        clay_render,
                        src_verts,
                        dst_verts,
                        create_face_hull_mask,
                        masking_module,
                        deterministic_seed=args.seed * 1000 + row_idx * 31 + col_idx,
                    )
                    recon = generator(torch.cat([clay_render, masked], dim=1))
                    recon_row.append(tensor_to_uint8(recon[0]))
            clay_matrix.append(clay_row)
            if generator is not None:
                recon_matrix.append(recon_row)

    id_tiles = [stamp_badge(tensor_to_uint8(s['image']), s['badge']) for s in id_samples]
    expr_tiles = [stamp_badge(tensor_to_uint8(s['image']), s['badge']) for s in expr_samples]

    args.out_clay_path.parent.mkdir(parents=True, exist_ok=True)
    clay_grid = compose_transfer_matrix(id_tiles, expr_tiles, clay_matrix, corner_title='GNM Clay Transfer')
    clay_grid.save(args.out_clay_path)
    print(f'Saved {len(id_samples)}x{len(expr_samples)} clay transfer grid to {args.out_clay_path}', flush=True)

    if args.out_recon_path is not None and generator is not None:
        args.out_recon_path.parent.mkdir(parents=True, exist_ok=True)
        recon_grid = compose_transfer_matrix(id_tiles, expr_tiles, recon_matrix, corner_title='GNM Neural Transfer')
        recon_grid.save(args.out_recon_path)
        print(f'Saved {len(id_samples)}x{len(expr_samples)} neural transfer grid to {args.out_recon_path}', flush=True)


if __name__ == '__main__':
    main()
