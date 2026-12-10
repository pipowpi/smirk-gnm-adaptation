"""Quantitative head-to-head evaluator for GNMEncoder checkpoints vs. baseline SMIRK-FLAME.

Evaluates one or more trained ``GNMEncoder`` checkpoints on a fixed held-out split
(e.g., ``val``) using deterministic sparse-pixel masking and reports:
- Silhouette IoU (GNM render mask vs. FLAME render mask)
- Render L1 (GNM vs. FLAME inside union mask)
- Inner-face 2D landmark NME + per-region NME (brows, nose, eyes, outer/inner lips) vs. MediaPipe
- Face Recon L1, Mouth-ROI Recon L1, PSNR (dB), and local 11x11 windowed SSIM
- Pure GPU model+renderer latency (ms/img) separate from CPU masking
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, pixels_to_ndc
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.losses import (
    DINOv2SemanticLoss,
    build_mouth_roi_mask_batch,
    masked_gradient_l1_loss,
    masked_l1_loss,
)
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)

LANDMARK_REGIONS: Tuple[Tuple[str, slice], ...] = (
    ('brows', slice(17, 27)),
    ('nose', slice(27, 36)),
    ('eyes', slice(36, 48)),
    ('outer_lips', slice(48, 60)),
    ('inner_lips', slice(60, 68)),
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for quantitative benchmark evaluation."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoint paths (e.g. best.pt files) to benchmark',
    )
    parser.add_argument('--data-dir', type=Path, required=True, help='Preprocessed dataset dir with manifest.json')
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--max-samples', type=int, default=300, help='Maximum samples to evaluate (0 = all)')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--out-json', type=Path, default=None, help='Optional path to write JSON benchmark summary')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--no-dinov2', action='store_true', help='Skip frozen DINOv2 semantic similarity metric')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def resolve_flame_model_path(smirk_repo: Path, explicit: Path | None) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean per-image PSNR (dB) on ``(B, 3, H, W)`` tensors in ``[0, 1]``."""
    mse = (pred - target).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    psnr = -10.0 * torch.log10(mse)
    return float(psnr.mean().item())


def compute_batch_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    """Compute local windowed SSIM over ``window_size x window_size`` spatial neighborhoods."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, kernel_size=window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, kernel_size=window_size, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = (F.avg_pool2d(pred * pred, kernel_size=window_size, stride=1, padding=pad) - mu_x2).clamp_min(0.0)
    sigma_y2 = (F.avg_pool2d(target * target, kernel_size=window_size, stride=1, padding=pad) - mu_y2).clamp_min(0.0)
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=window_size, stride=1, padding=pad) - mu_xy
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return float(ssim_map.mean().item())


def compute_region_nmes(pred_ndc: torch.Tensor, target_ndc: torch.Tensor) -> Dict[str, float]:
    """Compute inter-ocular Normalized Mean Error (NME) overall (17..67) and per facial region."""
    iod = (target_ndc[:, 36] - target_ndc[:, 45]).norm(dim=-1).clamp_min(1e-4)
    dists = (pred_ndc - target_ndc).norm(dim=-1)
    out: Dict[str, float] = {'inner': float((dists[:, 17:68].mean(dim=-1) / iod).mean().item())}
    for name, slc in LANDMARK_REGIONS:
        out[name] = float((dists[:, slc].mean(dim=-1) / iod).mean().item())
    return out


def compute_silhouette_iou(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    """Compute mean per-image binary silhouette IoU for ``(B, 1, H, W)`` masks."""
    a = mask_a > 0.5
    b = mask_b > 0.5
    inter = (a & b).flatten(1).sum(dim=1).float()
    union = (a | b).flatten(1).sum(dim=1).float().clamp_min(1.0)
    return float((inter / union).mean().item())


def format_markdown_table(rows: List[Dict[str, Any]]) -> str:
    """Render main evaluation metrics as a clean Markdown comparison table."""
    header = (
        '| Model | Sil. IoU | Render L1 | Render Grad L1 | Inner NME | '
        'Face L1 | Mouth L1 | PSNR (dB) | SSIM (11x11) | DINOv2 Sim | GPU ms/img |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        iou_str = f"{row['silhouette_iou']:.4f}" if row['silhouette_iou'] is not None else '1.0000 (ref)'
        rl1_str = f"{row['render_l1']:.5f}" if row['render_l1'] is not None else '0.00000 (ref)'
        rg1_str = f"{row['render_grad_l1']:.5f}" if row.get('render_grad_l1') is not None else '0.00000 (ref)'
        dino_str = f"{row['dinov2_sim']:.4f}" if row.get('dinov2_sim') is not None else 'n/a'
        lines.append(
            f"| {row['label']} | {iou_str} | {rl1_str} | {rg1_str} | {row['inner_nme_mp']:.4f} | "
            f"{row['recon_face_l1']:.5f} | {row['recon_mouth_l1']:.5f} | "
            f"{row['psnr_db']:.2f} | {row['ssim']:.4f} | {dino_str} | {row['gpu_latency_ms']:.2f} |"
        )
    return '\n'.join(lines)


def format_region_nme_table(rows: List[Dict[str, Any]]) -> str:
    """Render per-region MediaPipe NME breakdown to audit anatomical alignment."""
    header = '| Model | Brows (17..26) | Nose (27..35) | Eyes (36..47) | Outer Lips (48..59) | Inner Lips (60..67) |'
    sep = '| --- | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        reg = row['region_nme_mp']
        lines.append(
            f"| {row['label']} | {reg['brows']:.4f} | {reg['nose']:.4f} | "
            f"{reg['eyes']:.4f} | {reg['outer_lips']:.4f} | {reg['inner_lips']:.4f} |"
        )
    return '\n'.join(lines)


def main() -> None:
    """Run deterministic quantitative evaluation comparing GNMEncoder checkpoints to SMIRK-FLAME."""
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
    from src.renderer.util import batch_orth_proj
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        model = timm.create_model(name, pretrained=False, features_only=True)
        return model, model.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)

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
    semantic_loss_fn = None if args.no_dinov2 else DINOv2SemanticLoss().to(device).eval()

    full_dataset = FaceCropDataset(args.data_dir.resolve(), split=args.split, augment=False)
    if args.max_samples > 0 and args.max_samples < len(full_dataset):
        eval_dataset: Any = Subset(full_dataset, list(range(args.max_samples)))
    else:
        eval_dataset = full_dataset
    loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
    )
    print(f'Evaluating {len(eval_dataset)} samples from {args.data_dir} ({args.split})...', flush=True)

    # Cache FLAME reference renders, masks, and baseline metrics first.
    flame_cache: List[Dict[str, torch.Tensor]] = []
    flame_metrics = {'recon_l1': 0.0, 'mouth_l1': 0.0, 'psnr': 0.0, 'ssim': 0.0, 'dinov2_sim': 0.0}
    flame_nme_accum: Dict[str, float] = {'inner': 0.0, **{name: 0.0 for name, _ in LANDMARK_REGIONS}}
    flame_gpu_time = 0.0
    total_timed = 0

    with torch.no_grad():
        for step, batch in enumerate(loader):
            images = batch['image'].to(device)
            landmarks_px = batch['landmarks_px'].to(device)
            mp_ndc = pixels_to_ndc(batch['landmarks_68_px'].to(device))
            bsz = images.shape[0]

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            flame_params = teacher_encoder(images)
            flame_out = flame(flame_params)
            flame_render = flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']
            if device.type == 'cuda':
                torch.cuda.synchronize()
            if step > 0:
                flame_gpu_time += time.perf_counter() - t0
                total_timed += bsz

            masked_input = build_gnm_masked_input(
                images, landmarks_px, flame_render, create_face_hull_mask, masking_module,
                deterministic_seed=args.seed * 10000 + step,
            )
            flame_recon = generator(torch.cat([flame_render, masked_input], dim=1))

            ndc_xy = images.new_tensor([1.0, -1.0])
            flame_lm_ndc = batch_orth_proj(flame_out['landmarks_fan_3d'], flame_params['cam'])[..., :2] * ndc_xy
            flame_mask = (flame_render.abs().sum(dim=1, keepdim=True) > 0).float()
            mouth_mask = build_mouth_roi_mask_batch(mp_ndc) * flame_mask

            reg_nmes = compute_region_nmes(flame_lm_ndc, mp_ndc)
            for key, val in reg_nmes.items():
                flame_nme_accum[key] += val * bsz
            flame_metrics['recon_l1'] += float(masked_l1_loss(flame_recon, images, flame_mask).item()) * bsz
            flame_metrics['mouth_l1'] += float(masked_l1_loss(flame_recon, images, mouth_mask).item()) * bsz
            flame_metrics['psnr'] += compute_batch_psnr(flame_recon, images) * bsz
            flame_metrics['ssim'] += compute_batch_ssim(flame_recon, images) * bsz
            if semantic_loss_fn is not None:
                flame_metrics['dinov2_sim'] += (1.0 - float(semantic_loss_fn(flame_recon, images, flame_mask).item())) * bsz
            flame_cache.append({
                'render': flame_render.cpu(),
                'mask': flame_mask.cpu(),
            })

    n_eval = len(eval_dataset)
    results: List[Dict[str, Any]] = [{
        'label': 'SMIRK-FLAME (baseline)',
        'checkpoint': str(args.smirk_checkpoint.resolve()),
        'silhouette_iou': None,
        'render_l1': None,
        'render_grad_l1': None,
        'inner_nme_mp': flame_nme_accum['inner'] / n_eval,
        'region_nme_mp': {name: flame_nme_accum[name] / n_eval for name, _ in LANDMARK_REGIONS},
        'recon_face_l1': flame_metrics['recon_l1'] / n_eval,
        'recon_mouth_l1': flame_metrics['mouth_l1'] / n_eval,
        'psnr_db': flame_metrics['psnr'] / n_eval,
        'ssim': flame_metrics['ssim'] / n_eval,
        'dinov2_sim': (flame_metrics['dinov2_sim'] / n_eval) if semantic_loss_fn is not None else None,
        'gpu_latency_ms': (flame_gpu_time / max(1, total_timed)) * 1000.0,
    }]

    for ckpt_path in args.checkpoints:
        ckpt_resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(ckpt_resolved)
        restrict_facial_dims = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_facial_dims).to(device).eval()
        encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

        accum = {
            'iou': 0.0, 'render_l1': 0.0, 'render_grad_l1': 0.0,
            'recon_l1': 0.0, 'mouth_l1': 0.0, 'psnr': 0.0, 'ssim': 0.0, 'dinov2_sim': 0.0,
        }
        nme_accum: Dict[str, float] = {'inner': 0.0, **{name: 0.0 for name, _ in LANDMARK_REGIONS}}
        gnm_gpu_time = 0.0
        timed_imgs = 0

        with torch.no_grad():
            for step, batch in enumerate(loader):
                images = batch['image'].to(device)
                landmarks_px = batch['landmarks_px'].to(device)
                mp_ndc = pixels_to_ndc(batch['landmarks_68_px'].to(device))
                bsz = images.shape[0]

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                params = encoder(images)
                gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
                verts, lm_3d = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
                gnm_out = gnm_renderer(verts, params['camera'], landmarks=lm_3d)
                gnm_render = gnm_out['rendered_img']
                gnm_lm_ndc = gnm_out['landmarks']
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                if step > 0:
                    gnm_gpu_time += time.perf_counter() - t0
                    timed_imgs += bsz

                masked_input = build_gnm_masked_input(
                    images, landmarks_px, gnm_render, create_face_hull_mask, masking_module,
                    deterministic_seed=args.seed * 10000 + step,
                )
                gnm_recon = generator(torch.cat([gnm_render, masked_input], dim=1))

                gnm_mask = (gnm_render.abs().sum(dim=1, keepdim=True) > 0).float()
                mouth_mask = build_mouth_roi_mask_batch(mp_ndc) * gnm_mask
                ref_render = flame_cache[step]['render'].to(device)
                ref_mask = flame_cache[step]['mask'].to(device)
                union_mask = ((gnm_mask > 0) | (ref_mask > 0)).float()

                reg_nmes = compute_region_nmes(gnm_lm_ndc, mp_ndc)
                for key, val in reg_nmes.items():
                    nme_accum[key] += val * bsz
                accum['iou'] += compute_silhouette_iou(gnm_mask, ref_mask) * bsz
                accum['render_l1'] += float(masked_l1_loss(gnm_render, ref_render, union_mask).item()) * bsz
                accum['render_grad_l1'] += float(masked_gradient_l1_loss(gnm_render, ref_render, union_mask).item()) * bsz
                accum['recon_l1'] += float(masked_l1_loss(gnm_recon, images, gnm_mask).item()) * bsz
                accum['mouth_l1'] += float(masked_l1_loss(gnm_recon, images, mouth_mask).item()) * bsz
                accum['psnr'] += compute_batch_psnr(gnm_recon, images) * bsz
                accum['ssim'] += compute_batch_ssim(gnm_recon, images) * bsz
                if semantic_loss_fn is not None:
                    accum['dinov2_sim'] += (1.0 - float(semantic_loss_fn(gnm_recon, images, gnm_mask).item())) * bsz

        label = ckpt_resolved.parent.name if ckpt_resolved.name in {'best.pt', 'latest.pt'} else ckpt_resolved.stem
        results.append({
            'label': label,
            'checkpoint': str(ckpt_resolved),
            'epoch': ckpt.get('epoch'),
            'stage': ckpt.get('stage'),
            'silhouette_iou': accum['iou'] / n_eval,
            'render_l1': accum['render_l1'] / n_eval,
            'render_grad_l1': accum['render_grad_l1'] / n_eval,
            'inner_nme_mp': nme_accum['inner'] / n_eval,
            'region_nme_mp': {name: nme_accum[name] / n_eval for name, _ in LANDMARK_REGIONS},
            'recon_face_l1': accum['recon_l1'] / n_eval,
            'recon_mouth_l1': accum['mouth_l1'] / n_eval,
            'psnr_db': accum['psnr'] / n_eval,
            'ssim': accum['ssim'] / n_eval,
            'dinov2_sim': (accum['dinov2_sim'] / n_eval) if semantic_loss_fn is not None else None,
            'gpu_latency_ms': (gnm_gpu_time / max(1, timed_imgs)) * 1000.0,
        })

    print('\n' + format_markdown_table(results) + '\n', flush=True)
    print('Per-Region MediaPipe NME Breakdown:\n' + format_region_nme_table(results) + '\n', flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'git': git_metadata(REPO_ROOT),
            'data_dir': str(args.data_dir.resolve()),
            'split': args.split,
            'num_samples': n_eval,
            'results': results,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + '\n')
        print(f'Saved evaluation JSON to {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
