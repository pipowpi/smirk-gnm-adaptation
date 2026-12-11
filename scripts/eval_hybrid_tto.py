"""Hybrid Amortized + K-Step Test-Time Optimization (TTO) Benchmark for SMIRK-GNM.

Warm-starts from a single-pass amortized ``GNMEncoder`` prediction (~31 ms), freezes
``identity``, ``rotations``, and ``translation``, and runs ``K`` (default 15) Adam steps
on the active 350-dim ``expression`` vector + 3-dim orthographic ``camera`` using our
exact zero-FLAME Stage 2 self-supervised objective:
  ``masked_l1 + vgg + contact_geometry + mesh_laplacian + expr_prior + cam_anchor``.

Benchmarks 0-step (Amortized Hero) vs. K-step (Hybrid TTO) on:
  1. Unseen 4-subject FEED ``val`` (default N=50)
  2. Held-out CelebA+FFHQ ``val`` (default N=50)
  3. Real in-the-wild OOD photos (``test_image1.png``, ``test_image2.png``)

Tests two hypotheses:
  - Does a sub-second (~0.5s) zero-FLAME TTO pass recover near-oracle geometry on
    extreme OOD photos while collapsing the 4.4x OOD expression code inflation?
  - How much headroom remains between amortized single-pass MobileNetV3 inference
    and per-image self-supervised refinement on unseen FEED & CelebA+FFHQ?
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, mediapipe_to_68, pixels_to_ndc
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.losses import (
    VGGPerceptualLoss,
    build_mouth_roi_mask_batch,
    build_uniform_laplacian_edges,
    contact_geometry_loss,
    masked_l1_loss,
    mesh_laplacian_delta_loss,
)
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
    parser.add_argument('--feed-dir', type=Path, required=True, help='FEED dataset dir (val split)')
    parser.add_argument('--celeba-dir', type=Path, required=True, help='CelebA+FFHQ dataset dir (val split)')
    parser.add_argument('--out-dir', type=Path, required=True, help='Output dir for JSON, Markdown, and OOD comparison PNG')
    parser.add_argument('--ood-images', type=Path, nargs='*', default=None, help='Optional raw OOD images (default: test_image1/2)')
    parser.add_argument('--max-feed-samples', type=int, default=50)
    parser.add_argument('--max-celeba-samples', type=int, default=50)
    parser.add_argument('--steps', type=int, default=15, help='Number of Adam TTO refinement steps')
    parser.add_argument('--lr', type=float, default=0.05, help='Adam learning rate for active expression dims')
    parser.add_argument('--cam-lr', type=float, default=0.003, help='Adam learning rate for orthographic camera')
    parser.add_argument('--rot-lr', type=float, default=0.001, help='Tiny Adam LR for head rotation so OOD pose error does not bleed into expression')
    parser.add_argument('--vgg-weight', type=float, default=0.1)
    parser.add_argument('--contact-weight', type=float, default=100.0)
    parser.add_argument('--laplacian-weight', type=float, default=150.0)
    parser.add_argument('--expr-prior-weight', type=float, default=5e-4, help='L2 prior collapsing OOD expression code inflation')
    parser.add_argument('--cam-anchor-weight', type=float, default=0.05)
    parser.add_argument('--rot-anchor-weight', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    return parser.parse_args()


def _psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred - target).square().mean().clamp_min(1e-10)
    return float((-10.0 * torch.log10(mse)).item())


def _ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, kernel_size=window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, kernel_size=window_size, stride=1, padding=pad)
    sx2 = (F.avg_pool2d(pred * pred, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_x).clamp_min(0.0)
    sy2 = (F.avg_pool2d(target * target, kernel_size=window_size, stride=1, padding=pad) - mu_y * mu_y).clamp_min(0.0)
    sxy = F.avg_pool2d(pred * target, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2))
    return float(ssim_map.mean().item())


def _tensor_to_u8(img: torch.Tensor) -> np.ndarray:
    return (img.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)


def _crop_ood_image(path: Path, run_mediapipe: Any) -> Dict[str, Any]:
    """Crop an arbitrary photo to 224x224 matching SMIRK preprocessing."""
    import cv2
    from skimage.transform import estimate_transform, warp

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    lm = run_mediapipe(bgr)
    if lm is None:
        raise RuntimeError(f'MediaPipe failed on {path}')
    lm2d = lm[:, :2]
    left, top = lm2d.min(axis=0)
    right, bottom = lm2d.max(axis=0)
    crop_size = int(((right - left + bottom - top) / 2.0) * 1.4)
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    src_pts = np.array([
        [cx - crop_size / 2.0, cy - crop_size / 2.0],
        [cx - crop_size / 2.0, cy + crop_size / 2.0],
        [cx + crop_size / 2.0, cy - crop_size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    tform = estimate_transform('similarity', src_pts, dst_pts)
    warped = warp(bgr, tform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), preserve_range=True).astype(np.uint8)
    warped_lm = (tform.params @ np.column_stack([lm2d, np.ones(len(lm2d))]).T).T[:, :2].astype(np.float32)
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    return {
        'image': torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1),
        'landmarks_px': torch.from_numpy(warped_lm),
        'landmarks_68_px': torch.from_numpy(mediapipe_to_68(warped_lm)),
        'name': path.stem,
    }


def _evaluate_state(
    image: torch.Tensor,
    landmarks_px: torch.Tensor,
    mp_ndc: torch.Tensor,
    params: Dict[str, torch.Tensor],
    gnm: Any,
    lm_type: Any,
    gnm_renderer: Any,
    generator: Any,
    masking_module: Any,
    neutral_verts: torch.Tensor,
    neutral_lm3d: torch.Tensor,
    neutral_scale: float,
    lap_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    expr_indices: torch.Tensor,
    det_seed: int,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """Compute reconstruction, 2D NME, and 3D geometry metrics for one (1, 3, H, W) state."""
    with torch.no_grad():
        gnm_in = {k: v for k, v in params.items() if k != 'camera'}
        verts, lm3d = gnm.vertices_and_landmarks(lm_type, **gnm_in)
        out = gnm_renderer(verts, params['camera'], landmarks=lm3d)
        clay = out['rendered_img']
        lm_ndc = out['landmarks']
        face_mask = (clay.abs().sum(dim=1, keepdim=True) > 0).float()
        masked = build_gnm_masked_input(
            image, landmarks_px, clay, create_face_hull_mask, masking_module, deterministic_seed=det_seed
        )
        recon = generator(torch.cat([clay, masked], dim=1)).clamp(0.0, 1.0)

        mouth_mask = build_mouth_roi_mask_batch(mp_ndc) * face_mask
        iod = (mp_ndc[:, 36] - mp_ndc[:, 45]).norm(dim=-1).clamp_min(1e-4)
        inner_nme = float((((lm_ndc - mp_ndc).norm(dim=-1)[:, 17:68].mean(dim=-1)) / iod).item())

        # Canonical zero-pose 3D geometry checks
        zero_rot = torch.zeros_like(params['rotations'])
        zero_tr = torch.zeros_like(params['translation'])
        canon_v, canon_lm = gnm.vertices_and_landmarks(
            lm_type,
            identity=params['identity'],
            expression=params['expression'],
            rotations=zero_rot,
            translation=zero_tr,
        )
        neut_v, neut_lm = gnm.vertices_and_landmarks(
            lm_type,
            identity=params['identity'],
            expression=torch.zeros_like(params['expression']),
            rotations=zero_rot,
            translation=zero_tr,
        )
        delta_hm = (canon_v - neut_v)[:, gnm_renderer.vertex_ids]
        lap_val = float(mesh_laplacian_delta_loss(delta_hm, *lap_edges, scale=neutral_scale).item()) * 1e6

        dz_lip = (canon_lm[:, [61, 62, 63], 2] - canon_lm[:, [67, 66, 65], 2]) - (
            neut_lm[:, [61, 62, 63], 2] - neut_lm[:, [67, 66, 65], 2]
        )
        lip_z_shear_e3 = float((dz_lip.abs() / neutral_scale).mean().item()) * 1e3
        expr_l2 = float(params['expression'][:, expr_indices].norm(dim=-1).item())

        metrics = {
            'psnr_db': _psnr(recon, image),
            'ssim': _ssim(recon, image),
            'face_l1': float(masked_l1_loss(recon, image, face_mask).item()),
            'mouth_l1': float(masked_l1_loss(recon, image, mouth_mask).item()),
            'inner_nme_mp': inner_nme,
            'lip_z_shear_e3': lip_z_shear_e3,
            'laplacian_e6': lap_val,
            'expr_l2_norm': expr_l2,
        }
        return metrics, clay, recon


def run_hybrid_tto_single(
    sample: Dict[str, Any],
    encoder: Any,
    gnm: Any,
    lm_type: Any,
    gnm_renderer: Any,
    generator: Any,
    vgg_loss: VGGPerceptualLoss,
    masking_module: Any,
    neutral_scale: float,
    lap_edges: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    args: argparse.Namespace,
    device: torch.device,
    det_seed: int,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 0-step amortized Hero followed by K-step zero-FLAME TTO on one sample."""
    image = sample['image'].unsqueeze(0).to(device)
    landmarks_px = sample['landmarks_px'].unsqueeze(0).to(device)
    mp_68_px = sample['landmarks_68_px'].unsqueeze(0).to(device)
    mp_ndc = pixels_to_ndc(mp_68_px)

    with torch.no_grad():
        init_params = encoder(image)
        neut_v, neut_lm = gnm.vertices_and_landmarks(
            lm_type,
            identity=init_params['identity'],
            expression=torch.zeros_like(init_params['expression']),
            rotations=torch.zeros_like(init_params['rotations']),
            translation=torch.zeros_like(init_params['translation']),
        )

    m0, clay0, recon0 = _evaluate_state(
        image, landmarks_px, mp_ndc, init_params, gnm, lm_type, gnm_renderer, generator,
        masking_module, neut_v, neut_lm, neutral_scale, lap_edges, encoder.expression_indices, det_seed,
    )

    # Set up K-step TTO on active expression dims + camera + lightly anchored head rotation (identity frozen).
    expr_idx = encoder.expression_indices
    head_joint = encoder.head_joint
    expr_active = init_params['expression'][:, expr_idx].detach().clone().requires_grad_(True)
    cam_opt = init_params['camera'].detach().clone().requires_grad_(True)
    head_rot_opt = init_params['rotations'][:, head_joint].detach().clone().requires_grad_(True)
    init_cam_detached = init_params['camera'].detach()
    init_rot_detached = init_params['rotations'][:, head_joint].detach()
    cam_scale_ref = init_cam_detached[:, :1].abs().clamp_min(1e-3)

    fixed_id = init_params['identity'].detach()
    fixed_tr = init_params['translation'].detach()
    zero_rot = torch.zeros_like(init_params['rotations'])
    zero_tr = torch.zeros_like(fixed_tr)

    optimizer = torch.optim.Adam([
        {'params': [expr_active], 'lr': args.lr},
        {'params': [cam_opt], 'lr': args.cam_lr},
        {'params': [head_rot_opt], 'lr': args.rot_lr},
    ])

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        full_expr = torch.zeros_like(init_params['expression'])
        full_expr.index_copy_(1, expr_idx, expr_active)
        full_rot = torch.zeros_like(init_params['rotations'])
        full_rot[:, head_joint] = head_rot_opt

        verts, _ = gnm.vertices_and_landmarks(
            lm_type,
            identity=fixed_id,
            expression=full_expr,
            rotations=full_rot,
            translation=fixed_tr,
        )
        out = gnm_renderer(verts, cam_opt)
        clay = out['rendered_img']
        face_mask = (clay.detach().abs().sum(dim=1, keepdim=True) > 0).float()

        with torch.no_grad():
            masked = build_gnm_masked_input(
                image, landmarks_px, clay, create_face_hull_mask, masking_module, deterministic_seed=det_seed
            )
        recon = generator(torch.cat([clay, masked], dim=1))

        # Canonical zero-pose contact + Laplacian geometry guardrails
        canon_v, canon_lm = gnm.vertices_and_landmarks(
            lm_type,
            identity=fixed_id,
            expression=full_expr,
            rotations=zero_rot,
            translation=zero_tr,
        )
        delta_hm = (canon_v - neut_v)[:, gnm_renderer.vertex_ids]

        loss_l1 = masked_l1_loss(recon, image, face_mask)
        loss_vgg = vgg_loss(recon, image, face_mask)
        loss_contact = contact_geometry_loss(canon_lm, neut_lm, scale=neutral_scale)
        loss_lap = mesh_laplacian_delta_loss(delta_hm, *lap_edges, scale=neutral_scale)
        loss_prior = expr_active.square().mean()
        loss_cam = ((cam_opt - init_cam_detached) / cam_scale_ref).square().mean()
        loss_rot = (head_rot_opt - init_rot_detached).square().mean()

        total = (
            loss_l1
            + args.vgg_weight * loss_vgg
            + args.contact_weight * loss_contact
            + args.laplacian_weight * loss_lap
            + args.expr_prior_weight * loss_prior
            + args.cam_anchor_weight * loss_cam
            + args.rot_anchor_weight * loss_rot
        )
        total.backward()
        optimizer.step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
    tto_ms = (time.perf_counter() - t0) * 1000.0

    final_expr = torch.zeros_like(init_params['expression'])
    final_expr.index_copy_(1, expr_idx, expr_active.detach())
    final_rot = torch.zeros_like(init_params['rotations'])
    final_rot[:, head_joint] = head_rot_opt.detach()
    final_params = {
        'identity': fixed_id,
        'expression': final_expr,
        'rotations': final_rot,
        'translation': fixed_tr,
        'camera': cam_opt.detach(),
    }
    m1, clay1, recon1 = _evaluate_state(
        image, landmarks_px, mp_ndc, final_params, gnm, lm_type, gnm_renderer, generator,
        masking_module, neut_v, neut_lm, neutral_scale, lap_edges, expr_idx, det_seed,
    )

    result = {
        'name': str(sample.get('name', 'sample')),
        'hero_0step': m0,
        'tto_kstep': m1,
        'delta': {k: m1[k] - m0[k] for k in m0},
        'tto_ms': round(tto_ms, 1),
    }
    return result, _tensor_to_u8(clay0[0]), _tensor_to_u8(recon0[0]), _tensor_to_u8(clay1[0]), _tensor_to_u8(recon1[0])


def _aggregate_split(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    keys = list(rows[0]['hero_0step'].keys())
    return {
        'num_samples': len(rows),
        'mean_tto_ms': round(float(np.mean([r['tto_ms'] for r in rows])), 1),
        'hero_0step': {k: round(float(np.mean([r['hero_0step'][k] for r in rows])), 5) for k in keys},
        'tto_kstep': {k: round(float(np.mean([r['tto_kstep'][k] for r in rows])), 5) for k in keys},
        'delta': {k: round(float(np.mean([r['delta'][k] for r in rows])), 5) for k in keys},
    }


def _save_compare_strip(
    visual_rows: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
    steps: int,
) -> None:
    if not visual_rows:
        return
    sz = SMIRK_IMAGE_SIZE
    header = 24
    cols = 5
    col_titles = [
        'Input',
        'Hero 0-step Clay',
        'Hero 0-step Recon',
        f'Hybrid TTO {steps}st Clay',
        f'Hybrid TTO {steps}st Recon',
    ]
    canvas = Image.new('RGB', (sz * cols, (sz + header) * len(visual_rows)), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, (label, inp, c0, r0, c1, r1) in enumerate(visual_rows):
        y0 = r * (sz + header)
        for c, tile in enumerate((inp, c0, r0, c1, r1)):
            txt = f'{label}' if c == 0 else col_titles[c]
            draw.text((c * sz + 6, y0 + 5), txt[:30], fill=(235, 235, 242))
            canvas.paste(Image.fromarray(tile), (c * sz, y0 + header))
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    smirk_repo = args.smirk_repo.resolve()
    bootstrap_external_repos(smirk_repo, args.gnm_repo.resolve(), chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    lm_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, lm_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    neutral_hm = gnm.template_vertex_positions.detach()[gnm_renderer.vertex_ids]
    neutral_scale = float((neutral_hm.amax(dim=0) - neutral_hm.amin(dim=0))[:2].max().item())
    lap_edges = build_uniform_laplacian_edges(gnm_renderer.faces, num_vertices=int(gnm_renderer.vertex_ids.numel()))

    ckpt = load_torch_checkpoint(args.checkpoint.resolve())
    restrict = bool(ckpt.get('restrict_facial_dims', True))
    init_cam = ckpt.get('initial_camera', default_camera).to(device)
    encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict).to(device).eval()
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)
    if 'generator_state_dict' in ckpt:
        generator.load_state_dict(ckpt['generator_state_dict'], strict=True)
    vgg_loss = VGGPerceptualLoss().to(device).eval()

    visual_rows: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    ood_rows: List[Dict[str, Any]] = []
    ood_paths = (
        [p.resolve() for p in args.ood_images]
        if args.ood_images
        else [smirk_repo / 'samples/test_image1.png', smirk_repo / 'samples/test_image2.png']
    )
    for idx, p in enumerate(ood_paths):
        if not p.is_file():
            continue
        sample = _crop_ood_image(p, run_mediapipe)
        res, c0, r0, c1, r1 = run_hybrid_tto_single(
            sample, encoder, gnm, lm_type, gnm_renderer, generator, vgg_loss,
            masking_module, neutral_scale, lap_edges, args, device, det_seed=args.seed * 100 + idx,
        )
        ood_rows.append(res)
        visual_rows.append((f'OOD: {p.stem}', _tensor_to_u8(sample['image']), c0, r0, c1, r1))

    # Unseen FEED val slice
    feed_ds = FaceCropDataset(args.feed_dir.resolve(), split='val', augment=False)
    feed_idx = np.linspace(0, len(feed_ds) - 1, min(args.max_feed_samples, len(feed_ds)), dtype=int).tolist()
    feed_rows: List[Dict[str, Any]] = []
    feed_vis_candidates: List[Tuple[float, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k, ds_i in enumerate(feed_idx):
        sample = feed_ds[ds_i]
        res, c0, r0, c1, r1 = run_hybrid_tto_single(
            sample, encoder, gnm, lm_type, gnm_renderer, generator, vgg_loss,
            masking_module, neutral_scale, lap_edges, args, device, det_seed=args.seed * 1000 + k,
        )
        feed_rows.append(res)
        feed_vis_candidates.append((res['delta']['psnr_db'], f'FEED: {sample["name"][:18]}', _tensor_to_u8(sample['image']), c0, r0, c1, r1))

    feed_vis_candidates.sort(key=lambda x: x[0], reverse=True)
    for _, label, inp, c0, r0, c1, r1 in feed_vis_candidates[:2]:
        visual_rows.append((label, inp, c0, r0, c1, r1))

    # Held-out CelebA+FFHQ val slice
    celeba_ds = FaceCropDataset(args.celeba_dir.resolve(), split='val', augment=False)
    celeba_idx = np.linspace(0, len(celeba_ds) - 1, min(args.max_celeba_samples, len(celeba_ds)), dtype=int).tolist()
    celeba_rows: List[Dict[str, Any]] = []
    for k, ds_i in enumerate(celeba_idx):
        sample = celeba_ds[ds_i]
        res, _, _, _, _ = run_hybrid_tto_single(
            sample, encoder, gnm, lm_type, gnm_renderer, generator, vgg_loss,
            masking_module, neutral_scale, lap_edges, args, device, det_seed=args.seed * 2000 + k,
        )
        celeba_rows.append(res)

    payload = {
        'checkpoint': str(args.checkpoint.resolve()),
        'steps': args.steps,
        'expr_prior_weight': args.expr_prior_weight,
        'splits': {
            'ood': _aggregate_split(ood_rows),
            'feed_val': _aggregate_split(feed_rows),
            'celeba_val': _aggregate_split(celeba_rows),
        },
        'ood_per_image': ood_rows,
    }
    (out_dir / 'tto_benchmark.json').write_text(json.dumps(payload, indent=2) + '\n')
    _save_compare_strip(visual_rows, out_dir / 'tto_ood_compare.png', args.steps)

    md = [
        f'# Hybrid Amortized + {args.steps}-Step Zero-FLAME TTO Benchmark',
        '',
        '| Split | N | TTO ms/img | Inner NME* (blind) 0st → Kst | PSNR 0st → Kst (Δ) | Face L1 0st → Kst | Lip |ΔZ|/s 0st → Kst | Lap 0st → Kst | Expr L2 0st → Kst |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for sname, agg in payload['splits'].items():
        if not agg:
            continue
        h, t, d = agg['hero_0step'], agg['tto_kstep'], agg['delta']
        md.append(
            f"| `{sname}` | {agg['num_samples']} | {agg['mean_tto_ms']:.1f} "
            f"| {h['inner_nme_mp']:.4f} → {t['inner_nme_mp']:.4f} "
            f"| {h['psnr_db']:.2f} → {t['psnr_db']:.2f} ({d['psnr_db']:+.2f}) "
            f"| {h['face_l1']:.5f} → {t['face_l1']:.5f} "
            f"| {h['lip_z_shear_e3']:.2f} → {t['lip_z_shear_e3']:.2f} "
            f"| {h['laplacian_e6']:.2f} → {t['laplacian_e6']:.2f} "
            f"| {h['expr_l2_norm']:.2f} → {t['expr_l2_norm']:.2f} |"
        )
    (out_dir / 'tto_benchmark.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md), flush=True)
    print(f'\nSaved TTO benchmark to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
