"""Zero-FLAME Synthetic 'Wild Extreme Expression' Flywheel Dataset Generator.

Bridges the core SMIRK-GNM data gap — studio extreme expressions (FEED, 12 subjects)
vs. in-the-wild identities/lighting with mostly mild expressions (CelebA+FFHQ) — using
our own trained GNM encoder and frozen SmirkGenerator with barycentric vertex pixel
transfer (zero FLAME, zero validation leakage).

For each synthetic training sample:
  1. Draws an in-the-wild identity/lighting/pose crop strictly from ``celeba_dir``
     (``split='train'``) and a high-norm extreme expression donor strictly from
     ``feed_dir`` (``split='train'``).
  2. Swaps the expression vector in GNM's disentangled 3D subspace, renders the
     deformed ``hockey_mask`` clay mesh, and projects exact 3D-consistent 68-point
     GNM landmarks (avoiding MediaPipe's extreme-expression flattening bias).
  3. Warps sparse appearance hints from the wild source photo onto the deformed
     vertices via ``build_gnm_transferred_masked_input`` and synthesizes a
     photorealistic wild-lighting extreme-expression face via ``SmirkGenerator``.
  4. Saves the filtered synthetic crops + 68-point landmarks as a standard
     ``FaceCropDataset`` directory, and optionally emits a zero-copy merged manifest
     combining ``feed_dir`` train + synthetic flywheel train while keeping ``feed_dir``'s
     exact unseen ``val`` split completely untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import FaceCropDataset, MEDIAPIPE_TO_68, build_gnm_transferred_masked_input
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)


def parse_args() -> argparse.Namespace:
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trained GNMEncoder checkpoint (e.g. Hero best.pt)')
    parser.add_argument('--feed-dir', type=Path, required=True, help='FEED dataset dir (train split provides extreme expressions)')
    parser.add_argument('--celeba-dir', type=Path, required=True, help='CelebA+FFHQ dataset dir (train split provides wild identities)')
    parser.add_argument('--output-dir', type=Path, required=True, help='Output dir for synthetic crops, landmarks, and manifest.json')
    parser.add_argument(
        '--merged-out-dir',
        type=Path,
        default=None,
        help='Optional output dir for a zero-copy merged manifest (FEED train + Flywheel train, untouched FEED val)',
    )
    parser.add_argument('--num-samples', type=int, default=4000, help='Number of synthetic wild-extreme samples to generate')
    parser.add_argument('--top-expr-quantile', type=float, default=0.60, help='Keep FEED train expressions above this L2-norm quantile')
    parser.add_argument('--max-expr-scan', type=int, default=5000, help='Max FEED train frames to scan for expression donor pool')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--min-face-frac', type=float, default=0.08, help='Reject synthetic renders with face mask area below this fraction')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    return parser.parse_args()


def _ndc_to_px_np(ndc: np.ndarray, image_size: int = SMIRK_IMAGE_SIZE) -> np.ndarray:
    return (np.asarray(ndc, dtype=np.float32) + 1.0) * (image_size / 2.0)


def _tensor_to_u8(img: torch.Tensor) -> np.ndarray:
    return (img.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)


def _save_preview_grid(tiles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> None:
    """Save a compact grid of (wild source, swapped clay, synthesized wild extreme) triplets."""
    if not tiles:
        return
    n = min(8, len(tiles))
    sz = SMIRK_IMAGE_SIZE
    header = 22
    canvas = Image.new('RGB', (sz * 3, (sz + header) * n), color=(20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    titles = ['Wild Identity Source', 'Swapped GNM Clay', 'Synthetic Wild Extreme']
    for r in range(n):
        y0 = r * (sz + header)
        for c, arr in enumerate(tiles[r]):
            draw.text((c * sz + 6, y0 + 4), titles[c] if r == 0 else f'Sample {r + 1}', fill=(235, 235, 240))
            canvas.paste(Image.fromarray(arr), (c * sz, y0 + header))
    canvas.save(out_path)


def write_zero_copy_merged_manifest(
    feed_dir: Path,
    flywheel_dir: Path,
    merged_out_dir: Path,
) -> Dict[str, int]:
    """Create a zero-copy merged manifest: FEED train + Flywheel train, untouched FEED val."""
    feed_manifest = json.loads((feed_dir / 'manifest.json').read_text())
    fly_manifest = json.loads((flywheel_dir / 'manifest.json').read_text())

    merged_samples: List[Dict[str, Any]] = []
    counts = {'feed_train': 0, 'flywheel_train': 0, 'feed_val': 0}

    for rec in feed_manifest['samples']:
        row = dict(rec)
        crop_p = Path(row['crop'])
        lm_p = Path(row['landmarks'])
        row['crop'] = str(crop_p if crop_p.is_absolute() else (feed_dir / crop_p).resolve())
        row['landmarks'] = str(lm_p if lm_p.is_absolute() else (feed_dir / lm_p).resolve())
        merged_samples.append(row)
        if row.get('split') == 'val':
            counts['feed_val'] += 1
        else:
            counts['feed_train'] += 1

    for rec in fly_manifest['samples']:
        if rec.get('split', 'train') != 'train':
            continue
        row = dict(rec)
        crop_p = Path(row['crop'])
        lm_p = Path(row['landmarks'])
        row['crop'] = str(crop_p if crop_p.is_absolute() else (flywheel_dir / crop_p).resolve())
        row['landmarks'] = str(lm_p if lm_p.is_absolute() else (flywheel_dir / lm_p).resolve())
        merged_samples.append(row)
        counts['flywheel_train'] += 1

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = {
        'dataset': 'feed_plus_wild_expr_flywheel',
        'sources': {
            'feed_dir': str(feed_dir.resolve()),
            'flywheel_dir': str(flywheel_dir.resolve()),
        },
        'counts': counts,
        'samples': merged_samples,
    }
    (merged_out_dir / 'manifest.json').write_text(json.dumps(out_manifest, indent=2) + '\n')
    return counts


def main() -> None:
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    out_dir = args.output_dir.resolve()
    crops_dir = out_dir / 'crops'
    lm_dir = out_dir / 'landmarks'
    crops_dir.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_external_repos(args.smirk_repo.resolve(), args.gnm_repo.resolve(), chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    lm_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, lm_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    ckpt = load_torch_checkpoint(args.checkpoint.resolve())
    restrict = bool(ckpt.get('restrict_facial_dims', True))
    init_cam = ckpt.get('initial_camera', default_camera).to(device)
    encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict).to(device).eval()
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)
    if 'generator_state_dict' in ckpt:
        generator.load_state_dict(ckpt['generator_state_dict'], strict=True)

    # 1. Harvest extreme expression donors strictly from FEED TRAIN split (zero val leakage).
    t0 = time.perf_counter()
    feed_train = FaceCropDataset(args.feed_dir.resolve(), split='train', augment=False)
    scan_n = min(len(feed_train), args.max_expr_scan) if args.max_expr_scan > 0 else len(feed_train)
    scan_idx = np.linspace(0, len(feed_train) - 1, scan_n, dtype=int).tolist()
    feed_loader = DataLoader(
        Subset(feed_train, scan_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    all_exprs: List[torch.Tensor] = []
    all_norms: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in feed_loader:
            imgs = batch['image'].to(device)
            expr = encoder(imgs)['expression']
            norms = expr[:, encoder.expression_indices].norm(dim=-1)
            all_exprs.append(expr.cpu())
            all_norms.append(norms.cpu())

    expr_pool = torch.cat(all_exprs, dim=0)
    norm_pool = torch.cat(all_norms, dim=0)
    lo_thresh = float(torch.quantile(norm_pool, args.top_expr_quantile).item())
    hi_thresh = float(torch.quantile(norm_pool, 0.99).item())
    keep_mask = (norm_pool >= lo_thresh) & (norm_pool <= hi_thresh)
    if int(keep_mask.sum().item()) < 64:
        keep_mask = norm_pool >= lo_thresh
    donor_exprs = expr_pool[keep_mask]
    print(
        f'Harvested {len(donor_exprs)} extreme FEED-train expression donors '
        f'(L2 norm in [{lo_thresh:.2f}, {hi_thresh:.2f}]) in {time.perf_counter() - t0:.1f}s',
        flush=True,
    )

    # 2. Sample wild identities strictly from CelebA+FFHQ TRAIN split (zero val leakage).
    celeba_train = FaceCropDataset(args.celeba_dir.resolve(), split='train', augment=False)
    # Oversample slightly to account for quality filtering.
    request_n = min(len(celeba_train), int(args.num_samples * 1.15) + 64)
    chosen_wild = rng.choice(len(celeba_train), size=request_n, replace=(request_n > len(celeba_train))).tolist()
    wild_loader = DataLoader(
        Subset(celeba_train, chosen_wild),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    samples_meta: List[Dict[str, Any]] = []
    preview_tiles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rejected = 0
    saved = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(wild_loader):
            if saved >= args.num_samples:
                break
            images = batch['image'].to(device)
            landmarks_px = batch['landmarks_px'].to(device)
            bsz = images.shape[0]

            id_params = encoder(images)
            src_inputs = {k: v for k, v in id_params.items() if k != 'camera'}
            src_verts, _ = gnm.vertices_and_landmarks(lm_type, **src_inputs)
            src_out = gnm_renderer(src_verts, id_params['camera'])
            src_hm_verts = src_out['transformed_vertices'][:, gnm_renderer.vertex_ids]

            # Draw random extreme FEED-train expression for each wild identity.
            donor_ids = rng.integers(0, len(donor_exprs), size=bsz)
            swapped_expr = donor_exprs[donor_ids].to(device)
            swapped_inputs = {
                'identity': id_params['identity'],
                'expression': swapped_expr,
                'rotations': id_params['rotations'],
                'translation': id_params['translation'],
            }
            dst_verts, dst_lm3d = gnm.vertices_and_landmarks(lm_type, **swapped_inputs)
            dst_out = gnm_renderer(dst_verts, id_params['camera'], landmarks=dst_lm3d)
            clay_render = dst_out['rendered_img']
            dst_hm_verts = dst_out['transformed_vertices'][:, gnm_renderer.vertex_ids]
            dst_lm_ndc = dst_out['landmarks']

            masked = build_gnm_transferred_masked_input(
                images,
                landmarks_px,
                clay_render,
                src_hm_verts,
                dst_hm_verts,
                create_face_hull_mask,
                masking_module,
                deterministic_seed=args.seed * 10000 + batch_idx,
            )
            recon = generator(torch.cat([clay_render, masked], dim=1)).clamp(0.0, 1.0)
            face_mask = (clay_render.abs().sum(dim=1, keepdim=True) > 0).float()

            for i in range(bsz):
                if saved >= args.num_samples:
                    break
                if not torch.isfinite(recon[i]).all() or not torch.isfinite(dst_lm_ndc[i]).all():
                    rejected += 1
                    continue
                face_frac = float(face_mask[i].mean().item())
                if face_frac < args.min_face_frac:
                    rejected += 1
                    continue
                lm68_px = _ndc_to_px_np(dst_lm_ndc[i].cpu().numpy())
                if (
                    lm68_px[:, 0].min() < -12.0 or lm68_px[:, 0].max() > SMIRK_IMAGE_SIZE + 12.0
                    or lm68_px[:, 1].min() < -12.0 or lm68_px[:, 1].max() > SMIRK_IMAGE_SIZE + 12.0
                ):
                    rejected += 1
                    continue

                stem = f'flywheel_{saved:06d}'
                crop_rel = f'crops/{stem}.png'
                lm_rel = f'landmarks/{stem}.npy'
                recon_u8 = _tensor_to_u8(recon[i])
                Image.fromarray(recon_u8).save(out_dir / crop_rel)
                # Pack into (468, 2) MediaPipe layout filled with interior nose tip (idx 30) so:
                # (1) DataLoader stacks cleanly with real (468, 2) FEED/CelebA samples,
                # (2) mediapipe_to_68() recovers the exact 68 GNM landmarks, and
                # (3) cv2.convexHull() matches the exact 68-point face hull (no (0,0) corner artifacts).
                lm468 = np.repeat(lm68_px[30:31], 468, axis=0).astype(np.float32)
                lm468[list(MEDIAPIPE_TO_68)] = lm68_px.astype(np.float32)
                np.save(out_dir / lm_rel, lm468)

                samples_meta.append({
                    'name': stem,
                    'split': 'train',
                    'group': 'flywheel_synth',
                    'crop': crop_rel,
                    'landmarks': lm_rel,
                    'wild_source': str(batch['name'][i]),
                    'donor_expr_idx': int(donor_ids[i]),
                })
                if len(preview_tiles) < 8:
                    preview_tiles.append((_tensor_to_u8(images[i]), _tensor_to_u8(clay_render[i]), recon_u8))
                saved += 1

            if (batch_idx + 1) % 50 == 0:
                print(
                    f'  Flywheel progress: {saved}/{args.num_samples} saved, {rejected} rejected '
                    f'({(time.perf_counter() - t0) / 60.0:.1f} min)',
                    flush=True,
                )

    manifest = {
        'dataset': 'wild_expr_flywheel_v1',
        'generator_checkpoint': str(args.checkpoint.resolve()),
        'feed_dir': str(args.feed_dir.resolve()),
        'celeba_dir': str(args.celeba_dir.resolve()),
        'num_saved': saved,
        'num_rejected': rejected,
        'samples': samples_meta,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    _save_preview_grid(preview_tiles, out_dir / 'flywheel_samples_preview.png')
    print(
        f'Saved {saved} synthetic wild-extreme samples ({rejected} rejected) to {out_dir} '
        f'in {(time.perf_counter() - t0) / 60.0:.1f} min',
        flush=True,
    )

    if args.merged_out_dir is not None:
        counts = write_zero_copy_merged_manifest(args.feed_dir.resolve(), out_dir, args.merged_out_dir.resolve())
        print(f'Wrote zero-copy merged manifest to {args.merged_out_dir.resolve()}: {counts}', flush=True)


if __name__ == '__main__':
    main()
