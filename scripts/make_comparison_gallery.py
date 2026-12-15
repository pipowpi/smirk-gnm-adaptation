"""Generate a report-ready side-by-side visual comparison gallery across diverse unseen faces.

Compares baseline SMIRK-FLAME against one or more trained ``GNMEncoder`` checkpoints
on a diverse mix of:
- OOD sample photos (e.g. SMIRK ``test_image1.png``, ``test_image2.png``, or custom photos)
- Unseen FEED ``val`` expressive faces (evenly sampled across expressions/subjects)
- Held-out CelebA+FFHQ ``val`` in-the-wild faces

Supports both full ``Clay + Recon`` panels and ``--clay-only`` ablation progression
figures with optional anatomical ``--callout-boxes`` (brows + mouth/lips) driven by
each face's exact 68-point MediaPipe landmarks.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.clay_adapter import ClayAdapter
from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, mediapipe_to_68
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)

BROW_BOX_COLOR = (0, 212, 255)    # Cyan: upper-face / brow expression region
MOUTH_BOX_COLOR = (255, 122, 0)   # Orange: lower-face / lip & scowl region


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for side-by-side comparison gallery generation."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoint paths (e.g. Stage 1 and Stage 2 best.pt)',
    )
    parser.add_argument(
        '--labels',
        type=str,
        nargs='*',
        default=None,
        help='Optional short display labels matching --checkpoints (defaults to parent folder names)',
    )
    parser.add_argument(
        '--extra-images',
        type=Path,
        nargs='*',
        default=None,
        help='Optional raw image paths (e.g. test_image1.png test_image2.png) to crop and include first',
    )
    parser.add_argument('--feed-dir', type=Path, default=defaults['data_root'] / 'processed/feed_v1')
    parser.add_argument('--num-feed', type=int, default=3, help='Number of unseen FEED val faces to include')
    parser.add_argument('--celeba-dir', type=Path, default=defaults['data_root'] / 'processed/celeba_ffhq_20k_v1')
    parser.add_argument('--num-celeba', type=int, default=3, help='Number of held-out CelebA+FFHQ val faces to include')
    parser.add_argument(
        '--clay-only',
        action='store_true',
        help='Render only Input + 3D Clay columns (ideal for compact multi-checkpoint ablation progressions)',
    )
    parser.add_argument(
        '--callout-boxes',
        action='store_true',
        help='Draw landmark-aligned brow (cyan) and mouth/lip (orange) callout boxes on clay tiles',
    )
    parser.add_argument('--out-path', type=Path, required=True, help='Output PNG path for the comparison gallery')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def select_evenly_spaced_indices(total: int, count: int) -> List[int]:
    """Select ``count`` deterministic evenly spaced indices across ``[0, total - 1]``."""
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    return [int(round(val)) for val in np.linspace(0, total - 1, count)]


def load_extra_cropped_sample(image_path: Path, smirk_repo: Path, badge: str) -> Dict[str, Any]:
    """Crop an arbitrary raw photo to 224x224 using MediaPipe landmarks (matching demo_gnm.py)."""
    import cv2
    from skimage.transform import estimate_transform, warp
    from utils.mediapipe_utils import run_mediapipe

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    kpt = run_mediapipe(bgr)
    if kpt is None:
        raise RuntimeError(f'MediaPipe failed to detect a face in {image_path}')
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
        'name': image_path.stem,
        'badge': badge,
    }


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to ``(H, W, 3)`` uint8 array."""
    return (img.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)


def landmark_region_bbox(
    lm68_px: np.ndarray,
    indices: slice,
    pad_x: int,
    pad_y: int,
    img_size: int = SMIRK_IMAGE_SIZE,
) -> Tuple[int, int, int, int]:
    """Compute a clamped ``(x0, y0, x1, y1)`` bounding box around a subset of 68-point landmarks."""
    pts = lm68_px[indices]
    x0 = max(1, int(np.floor(pts[:, 0].min())) - pad_x)
    y0 = max(1, int(np.floor(pts[:, 1].min())) - pad_y)
    x1 = min(img_size - 2, int(np.ceil(pts[:, 0].max())) + pad_x)
    y1 = min(img_size - 2, int(np.ceil(pts[:, 1].max())) + pad_y)
    return (x0, y0, x1, y1)


def annotate_clay_callout_boxes(tile: np.ndarray, lm68_px: np.ndarray) -> np.ndarray:
    """Draw brow (cyan) and mouth/lip (orange) callout boxes on a ``(H, W, 3)`` clay tile."""
    img = Image.fromarray(tile.copy())
    draw = ImageDraw.Draw(img)
    brow_box = landmark_region_bbox(lm68_px, slice(17, 27), pad_x=8, pad_y=8, img_size=tile.shape[0])
    mouth_box = landmark_region_bbox(lm68_px, slice(48, 68), pad_x=10, pad_y=8, img_size=tile.shape[0])
    draw.rectangle(brow_box, outline=BROW_BOX_COLOR, width=2)
    draw.rectangle(mouth_box, outline=MOUTH_BOX_COLOR, width=2)
    return np.asarray(img)


def annotate_row_badge(tile: np.ndarray, badge: str) -> np.ndarray:
    """Stamp a compact dark dataset badge (e.g. ``OOD-1``, ``FEED-1``) on the top-left of an input tile."""
    img = Image.fromarray(tile.copy())
    draw = ImageDraw.Draw(img)
    pad_w = max(44, len(badge) * 7 + 10)
    draw.rectangle((4, 4, 4 + pad_w, 20), fill=(18, 18, 22))
    draw.text((8, 6), badge, fill=(245, 245, 250))
    return np.asarray(img)


def compose_labeled_gallery(
    rows: Sequence[Sequence[np.ndarray]],
    headers: Sequence[str],
    header_height: int = 30,
    footer_text: Optional[str] = None,
) -> Image.Image:
    """Stitch row tiles into a single PIL image with a dark top header bar and optional legend footer."""
    tile_h, tile_w = rows[0][0].shape[:2]
    num_cols = len(headers)
    footer_height = 28 if footer_text else 0
    total_w = num_cols * tile_w
    total_h = header_height + len(rows) * tile_h + footer_height

    canvas = Image.new('RGB', (total_w, total_h), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for col_idx, title in enumerate(headers):
        x0 = col_idx * tile_w + 8
        draw.text((x0, 8), title, fill=(240, 240, 245))

    for row_idx, tiles in enumerate(rows):
        y0 = header_height + row_idx * tile_h
        for col_idx, tile in enumerate(tiles):
            canvas.paste(Image.fromarray(tile), (col_idx * tile_w, y0))

    if footer_text:
        y_foot = header_height + len(rows) * tile_h + 7
        draw.rectangle((10, y_foot + 1, 22, y_foot + 13), outline=BROW_BOX_COLOR, width=2)
        draw.text((28, y_foot), 'Cyan box: Brow / Upper-Face Expression', fill=(230, 230, 238))
        draw.rectangle((290, y_foot + 1, 302, y_foot + 13), outline=MOUTH_BOX_COLOR, width=2)
        draw.text((308, y_foot), 'Orange box: Lip / Lower-Face Expression', fill=(230, 230, 238))
    return canvas


def main() -> None:
    """Render side-by-side SMIRK-FLAME vs GNMEncoder gallery across diverse unseen faces."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)
    ensure_numpy2_flame_compat()

    import timm
    from gnm.shape import gnm_pytorch
    import src.smirk_encoder as smirk_enc
    import src.utils.masking as masking_module
    from src.FLAME.FLAME import FLAME
    from src.renderer.renderer import Renderer
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        model = timm.create_model(name, pretrained=False, features_only=True)
        return model, model.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone

    samples: List[Dict[str, Any]] = []
    if args.extra_images:
        for idx, img_path in enumerate(args.extra_images, start=1):
            samples.append(load_extra_cropped_sample(img_path.resolve(), smirk_repo, badge=f'OOD-{idx}'))
    if args.num_feed > 0 and args.feed_dir.is_dir():
        feed_ds = FaceCropDataset(args.feed_dir.resolve(), split='val', augment=False)
        for k, idx in enumerate(select_evenly_spaced_indices(len(feed_ds), args.num_feed), start=1):
            sample = dict(feed_ds[idx])
            sample['badge'] = f'FEED-{k}'
            samples.append(sample)
    if args.num_celeba > 0 and args.celeba_dir.is_dir():
        celeba_ds = FaceCropDataset(args.celeba_dir.resolve(), split='val', augment=False)
        for k, idx in enumerate(select_evenly_spaced_indices(len(celeba_ds), args.num_celeba), start=1):
            sample = dict(celeba_ds[idx])
            sample['badge'] = f'Wild-{k}'
            samples.append(sample)
    if not samples:
        raise RuntimeError('No samples collected for comparison gallery.')

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = None if args.clay_only else load_frozen_smirk_generator(smirk_ckpt, device)

    teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
    enc_weights = {
        key[len('smirk_encoder.'):]: val
        for key, val in smirk_ckpt.items()
        if key.startswith('smirk_encoder.')
    }
    teacher_encoder.load_state_dict(enc_weights, strict=True)
    flame = FLAME(flame_model_path=str(resolve_flame_model_path(smirk_repo, args.flame_model))).to(device).eval()
    flame_renderer = Renderer().to(device).eval()

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    labels: List[str] = []
    candidates: List[Dict[str, Any]] = []
    for idx, ckpt_path in enumerate(args.checkpoints):
        resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(resolved)
        restrict = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        enc = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict).to(device).eval()
        enc.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

        cand_gen = generator
        if generator is not None and 'generator_state_dict' in ckpt:
            cand_gen = copy.deepcopy(generator).to(device).eval()
            cand_gen.load_state_dict(ckpt['generator_state_dict'], strict=True)
            print(f'Loaded fine-tuned SmirkGenerator weights from {resolved}', flush=True)

        cand_adapter: Optional[ClayAdapter] = None
        if generator is not None and 'clay_adapter_state_dict' in ckpt:
            ch = int(ckpt.get('clay_adapter_channels', 32))
            cand_adapter = ClayAdapter(hidden_channels=ch).to(device).eval()
            cand_adapter.load_state_dict(ckpt['clay_adapter_state_dict'], strict=True)
            print(f'Loaded ClayAdapter (ch={ch}) from {resolved}', flush=True)

        candidates.append({'encoder': enc, 'generator': cand_gen, 'clay_adapter': cand_adapter})
        if args.labels and idx < len(args.labels):
            labels.append(args.labels[idx])
        else:
            labels.append(resolved.parent.name if resolved.name in {'best.pt', 'latest.pt'} else resolved.stem)

    if args.clay_only:
        headers = ['Input', 'SMIRK-FLAME (ref)'] + labels
    else:
        headers = ['Input', 'SMIRK-FLAME Clay', 'SMIRK-FLAME Recon']
        for label in labels:
            headers.extend([f'{label} Clay', f'{label} Recon'])

    gallery_rows: List[List[np.ndarray]] = []
    with torch.no_grad():
        for row_idx, sample in enumerate(samples):
            img = sample['image'].unsqueeze(0).to(device)
            lm_px = sample['landmarks_px'].unsqueeze(0).to(device)
            lm68_np = sample['landmarks_68_px'].numpy()
            seed = args.seed * 1000 + row_idx

            flame_params = teacher_encoder(img)
            flame_out = flame(flame_params)
            flame_render = flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']

            input_tile = annotate_row_badge(tensor_to_uint8(img[0]), sample['badge'])
            flame_clay_tile = tensor_to_uint8(flame_render[0])
            if args.callout_boxes:
                flame_clay_tile = annotate_clay_callout_boxes(flame_clay_tile, lm68_np)

            row_tiles = [input_tile, flame_clay_tile]
            if generator is not None:
                flame_masked = build_gnm_masked_input(
                    img, lm_px, flame_render, create_face_hull_mask, masking_module, deterministic_seed=seed
                )
                flame_recon = generator(torch.cat([flame_render, flame_masked], dim=1))
                row_tiles.append(tensor_to_uint8(flame_recon[0]))

            for cand in candidates:
                params = cand['encoder'](img)
                gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
                verts, _ = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
                gnm_render = gnm_renderer(verts, params['camera'])['rendered_img']
                gnm_clay_tile = tensor_to_uint8(gnm_render[0])
                if args.callout_boxes:
                    gnm_clay_tile = annotate_clay_callout_boxes(gnm_clay_tile, lm68_np)
                row_tiles.append(gnm_clay_tile)
                if cand['generator'] is not None:
                    gnm_masked = build_gnm_masked_input(
                        img, lm_px, gnm_render, create_face_hull_mask, masking_module, deterministic_seed=seed
                    )
                    gen_clay = cand['clay_adapter'](gnm_render) if cand['clay_adapter'] is not None else gnm_render
                    gnm_recon = cand['generator'](torch.cat([gen_clay, gnm_masked], dim=1))
                    row_tiles.append(tensor_to_uint8(gnm_recon[0]))
            gallery_rows.append(row_tiles)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    footer = 'legend' if args.callout_boxes else None
    gallery = compose_labeled_gallery(gallery_rows, headers, footer_text=footer)
    gallery.save(args.out_path)
    print(f'Saved {len(samples)}-face comparison gallery to {args.out_path}', flush=True)


if __name__ == '__main__':
    main()
