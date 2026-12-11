"""Exact SMIRK (CVPR 2024, Sec. 4.2 / Table 2) Fresh-UNet Reconstruction Benchmark.

Evaluates 3D facial reconstruction faithfulness across different 3DMM topologies
(FLAME vs. GNM) without generator bias:
1. Freeze each candidate 3D encoder (baseline ``SMIRK-FLAME`` and one or more
   ``GNMEncoder`` checkpoints).
2. For each model, initialize a fresh ``SmirkGenerator`` UNet from the exact same
   random seed and train ONLY the UNet for 5 epochs on the exact same training
   images and loss (``L1 + VGG16`` perceptual), using the model's rendered 3D
   geometry plus 1% sparsely sampled input pixels.
3. Evaluate each freshly trained UNet on held-out validation splits inside the
   shared face mask and report SMIRK Table 2's exact metrics (**Face L1**,
   **VGG Loss**), plus **Mouth L1**, **PSNR**, **SSIM**, strictly blind
   **AlexNet perceptual distance** (never optimized during encoder or UNet
   training), and paired ``(GNM - FLAME)`` 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, pixels_to_ndc
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.losses import VGGPerceptualLoss, build_mouth_roi_mask_batch, masked_l1_loss
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)

# Reuse exact metric helpers from eval_encoder.py for 100% numerical consistency.
sys.path.insert(0, str(REPO_ROOT / 'scripts'))
from eval_encoder import (
    AlexNetPerceptualMetric,
    compute_per_sample_masked_l1,
    compute_per_sample_psnr,
    compute_per_sample_ssim,
    resolve_flame_model_path,
    summarize_paired_deltas,
)


def compute_per_sample_vgg_loss(
    vgg_module: VGGPerceptualLoss,
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return per-image ``(B,)`` multi-scale VGG16 perceptual L1 distance (SMIRK Table 2 metric)."""
    if mask is not None:
        pred = pred * mask + target * (1.0 - mask)
    x_pred = (pred.clamp(0.0, 1.0) - vgg_module.mean) / vgg_module.std
    x_target = (target.clamp(0.0, 1.0) - vgg_module.mean) / vgg_module.std

    total = pred.new_zeros((pred.shape[0],))
    with torch.no_grad():
        for idx, layer in enumerate(vgg_module.backbone):
            x_pred = layer(x_pred)
            x_target = layer(x_target)
            if idx in vgg_module.layer_indices:
                total = total + (x_pred - x_target).abs().mean(dim=(1, 2, 3))
    return total / float(len(vgg_module.layer_indices))


def build_capped_train_dataset(
    primary_dir: Path,
    replay_dir: Optional[Path],
    max_primary: int,
    max_replay: int,
    seed: int,
) -> Tuple[Dataset, int, int]:
    """Build deterministic training dataset for the 5-epoch UNet probe."""
    primary = FaceCropDataset(primary_dir, split='train', augment=True)
    rng = np.random.default_rng(seed)
    if max_primary > 0 and max_primary < len(primary):
        idx_p = sorted(rng.choice(len(primary), size=max_primary, replace=False).tolist())
        primary_ds: Dataset = Subset(primary, idx_p)
        n_primary = len(idx_p)
    else:
        primary_ds = primary
        n_primary = len(primary)

    if replay_dir is None:
        return primary_ds, n_primary, 0

    replay = FaceCropDataset(replay_dir, split='train', augment=True)
    cap_r = max_replay if max_replay > 0 else n_primary
    if cap_r < len(replay):
        idx_r = sorted(rng.choice(len(replay), size=cap_r, replace=False).tolist())
        replay_ds: Dataset = Subset(replay, idx_r)
        n_replay = len(idx_r)
    else:
        replay_ds = replay
        n_replay = len(replay)
    return ConcatDataset([primary_ds, replay_ds]), n_primary, n_replay


def format_table2_markdown(rows: List[Dict[str, Any]]) -> str:
    """Format SMIRK Table 2 fresh-UNet results as a Markdown comparison table."""
    header = (
        '| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG Loss ↓ | Mouth L1 ↓ | '
        'AlexNet (blind) ↓ | PSNR (dB) ↑ | SSIM ↑ |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        alex = f"{row['alexnet_dist']:.4f}" if row.get('alexnet_dist') is not None else 'n/a'
        lines.append(
            f"| {row['label']} | {row['face_l1']:.5f} | {row['vgg_loss']:.4f} | "
            f"{row['mouth_l1']:.5f} | {alex} | {row['psnr_db']:.2f} | {row['ssim']:.4f} |"
        )
    return '\n'.join(lines)


def format_table2_deltas(rows: List[Dict[str, Any]]) -> str:
    """Format paired (GNM - SMIRK-FLAME) 95% confidence intervals for SMIRK Table 2 metrics."""
    header = (
        '| Model | ΔFace L1 | ΔVGG Loss | ΔMouth L1 | ΔAlexNet (blind) | ΔPSNR (dB) |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]

    def _fmt(entry: Optional[Dict[str, Any]], decimals: int) -> str:
        if entry is None:
            return 'n/a'
        tag = ' (tie)' if entry['includes_zero'] else ''
        return f"{entry['mean_diff']:+.{decimals}f} ± {entry['ci95_half']:.{decimals}f}{tag}"

    for row in rows:
        d = row.get('paired_delta_vs_flame')
        if not d:
            continue
        lines.append(
            f"| {row['label']} | {_fmt(d.get('face_l1'), 5)} | {_fmt(d.get('vgg_loss'), 4)} | "
            f"{_fmt(d.get('mouth_l1'), 5)} | {_fmt(d.get('alexnet_dist'), 4)} | {_fmt(d.get('psnr_db'), 3)} |"
        )
    return '\n'.join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the SMIRK Table 2 fresh-UNet benchmark."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoint paths (e.g. best.pt) to compare against SMIRK-FLAME',
    )
    parser.add_argument(
        '--train-data-dir',
        type=Path,
        required=True,
        help='Primary preprocessed dataset dir for training the fresh 5-epoch UNet probe',
    )
    parser.add_argument(
        '--replay-data-dir',
        type=Path,
        default=None,
        help='Optional secondary dataset dir mixed into UNet probe training (e.g. celeba_ffhq_20k_v1)',
    )
    parser.add_argument(
        '--eval-dirs',
        type=Path,
        nargs='+',
        required=True,
        help='One or more dataset dirs whose held-out val split is evaluated (e.g. feed_v1 celeba_ffhq_20k_v1)',
    )
    parser.add_argument('--max-train-samples', type=int, default=4000, help='Max primary train samples per epoch (0 = all)')
    parser.add_argument('--max-replay-samples', type=int, default=4000, help='Max replay train samples per epoch (0 = match primary)')
    parser.add_argument('--max-eval-samples', type=int, default=300, help='Max held-out val samples per eval dataset')
    parser.add_argument('--epochs', type=int, default=5, help='Fresh UNet training epochs (SMIRK Table 2 uses 5)')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial Adam learning rate for fresh UNet')
    parser.add_argument('--vgg-weight', type=float, default=0.15, help='VGG16 perceptual weight during fresh UNet training')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--out-json', type=Path, default=None, help='Optional output JSON path')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--no-alexnet', action='store_true')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def train_fresh_unet_probe(
    label: str,
    render_fn: Callable[[torch.Tensor], torch.Tensor],
    train_dataset: Dataset,
    vgg_loss_fn: VGGPerceptualLoss,
    masking_module: Any,
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    lr: float,
    vgg_weight: float,
    seed: int,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train a freshly initialized SmirkGenerator UNet for ``epochs`` with the 3D encoder frozen."""
    from src.smirk_generator import SmirkGenerator

    torch.manual_seed(seed)
    np.random.seed(seed)
    unet = SmirkGenerator(in_channels=6, out_channels=3, init_features=32, res_blocks=5).to(device)
    optimizer = torch.optim.Adam(unet.parameters(), lr=lr)
    history: List[Dict[str, float]] = []

    print(f'\n[SMIRK Table 2 Probe] Training fresh {epochs}-epoch UNet for: {label}', flush=True)
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        # Cosine LR decay from lr to 0.1*lr across epochs.
        progress = min(max((epoch - 1) / float(max(1, epochs - 1)), 0.0), 1.0)
        cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group['lr'] = cur_lr

        dl_gen = torch.Generator()
        dl_gen.manual_seed(seed * 100 + epoch)
        loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == 'cuda'),
            generator=dl_gen,
        )

        unet.train()
        sum_total = 0.0
        sum_l1 = 0.0
        sum_vgg = 0.0
        steps = 0
        for step, batch in enumerate(loader):
            images = batch['image'].to(device, non_blocking=True)
            landmarks_px = batch['landmarks_px'].to(device, non_blocking=True)

            with torch.no_grad():
                render = render_fn(images)
                render_mask = (render.abs().sum(dim=1, keepdim=True) > 0).float()
                masked_input = build_gnm_masked_input(
                    images,
                    landmarks_px,
                    render,
                    create_face_hull_mask,
                    masking_module,
                    deterministic_seed=seed * 100000 + epoch * 10000 + step,
                )

            optimizer.zero_grad(set_to_none=True)
            recon = unet(torch.cat([render, masked_input], dim=1))
            l1 = masked_l1_loss(recon, images, render_mask) + 0.25 * masked_l1_loss(recon, images)
            vgg = vgg_loss_fn(recon, images, render_mask)
            loss = l1 + vgg_weight * vgg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()

            sum_total += float(loss.item())
            sum_l1 += float(l1.item())
            sum_vgg += float(vgg.item())
            steps += 1

        rec = {
            'epoch': epoch,
            'lr': cur_lr,
            'train_total': sum_total / max(1, steps),
            'train_l1': sum_l1 / max(1, steps),
            'train_vgg': sum_vgg / max(1, steps),
            'seconds': time.perf_counter() - t0,
        }
        history.append(rec)
        print(
            f"  [{label}] Epoch {epoch}/{epochs} lr={cur_lr:.2e} "
            f"loss={rec['train_total']:.5f} l1={rec['train_l1']:.5f} "
            f"vgg={rec['train_vgg']:.4f} ({rec['seconds']:.1f}s)",
            flush=True,
        )

    unet.eval()
    return unet, history


@torch.no_grad()
def evaluate_probe_on_split(
    unet: nn.Module,
    render_fn: Callable[[torch.Tensor], torch.Tensor],
    eval_loader: DataLoader,
    shared_masks: List[torch.Tensor],
    vgg_loss_fn: VGGPerceptualLoss,
    alexnet_metric_fn: Optional[AlexNetPerceptualMetric],
    masking_module: Any,
    device: torch.device,
    seed: int,
) -> Dict[str, List[float]]:
    """Evaluate a trained fresh UNet on a held-out split inside the shared face mask."""
    per_sample: Dict[str, List[float]] = {
        'face_l1': [],
        'mouth_l1': [],
        'vgg_loss': [],
        'psnr_db': [],
        'ssim': [],
        'alexnet_dist': [],
    }
    for step, batch in enumerate(eval_loader):
        images = batch['image'].to(device, non_blocking=True)
        landmarks_px = batch['landmarks_px'].to(device, non_blocking=True)
        mp_ndc = pixels_to_ndc(batch['landmarks_68_px'].to(device, non_blocking=True))

        render = render_fn(images)
        masked_input = build_gnm_masked_input(
            images,
            landmarks_px,
            render,
            create_face_hull_mask,
            masking_module,
            deterministic_seed=seed * 10000 + step,
        )
        recon = unet(torch.cat([render, masked_input], dim=1))

        # Evaluate FLAME and GNM on identical spatial support (shared FLAME face mask).
        ref_mask = shared_masks[step].to(device, non_blocking=True)
        mouth_mask = build_mouth_roi_mask_batch(mp_ndc) * ref_mask

        per_sample['face_l1'].extend(compute_per_sample_masked_l1(recon, images, ref_mask).cpu().tolist())
        per_sample['mouth_l1'].extend(compute_per_sample_masked_l1(recon, images, mouth_mask).cpu().tolist())
        per_sample['vgg_loss'].extend(compute_per_sample_vgg_loss(vgg_loss_fn, recon, images, ref_mask).cpu().tolist())
        per_sample['psnr_db'].extend(compute_per_sample_psnr(recon, images).cpu().tolist())
        per_sample['ssim'].extend(compute_per_sample_ssim(recon, images).cpu().tolist())
        if alexnet_metric_fn is not None:
            per_sample['alexnet_dist'].extend(alexnet_metric_fn(recon, images, ref_mask).cpu().tolist())
    return per_sample


def main() -> None:
    """Run SMIRK Table 2 fresh-UNet benchmark for SMIRK-FLAME and candidate GNMEncoder checkpoints."""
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

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
    enc_weights = {
        key[len('smirk_encoder.'):]: val
        for key, val in smirk_ckpt.items()
        if key.startswith('smirk_encoder.')
    }
    teacher_encoder.load_state_dict(enc_weights, strict=True)
    for param in teacher_encoder.parameters():
        param.requires_grad_(False)

    flame = FLAME(flame_model_path=str(resolve_flame_model_path(smirk_repo, args.flame_model))).to(device).eval()
    flame_renderer = Renderer().to(device).eval()

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    vgg_loss_fn = VGGPerceptualLoss().to(device).eval()
    alexnet_metric_fn = None if args.no_alexnet else AlexNetPerceptualMetric().to(device).eval()

    train_dataset, n_primary, n_replay = build_capped_train_dataset(
        args.train_data_dir.resolve(),
        args.replay_data_dir.resolve() if args.replay_data_dir is not None else None,
        max_primary=args.max_train_samples,
        max_replay=args.max_replay_samples,
        seed=args.seed,
    )
    print(
        f'Fresh-UNet probe train set: {len(train_dataset)} images '
        f'(primary={n_primary}, replay={n_replay}), epochs={args.epochs}, lr={args.lr:g}',
        flush=True,
    )

    def flame_render_fn(images: torch.Tensor) -> torch.Tensor:
        flame_params = teacher_encoder(images)
        flame_out = flame(flame_params)
        return flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']

    # Build held-out val loaders and cache shared FLAME face masks for apples-to-apples spatial support.
    eval_specs: List[Dict[str, Any]] = []
    for eval_dir in args.eval_dirs:
        eval_resolved = eval_dir.resolve()
        full_val = FaceCropDataset(eval_resolved, split='val', augment=False)
        if args.max_eval_samples > 0 and args.max_eval_samples < len(full_val):
            val_ds: Any = Subset(full_val, list(range(args.max_eval_samples)))
        else:
            val_ds = full_val
        val_loader = DataLoader(
            val_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == 'cuda'),
        )
        shared_masks: List[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch['image'].to(device, non_blocking=True)
                f_render = flame_render_fn(imgs)
                shared_masks.append((f_render.abs().sum(dim=1, keepdim=True) > 0).float().cpu())
        eval_specs.append({
            'name': eval_resolved.name,
            'path': str(eval_resolved),
            'num_samples': len(val_ds),
            'loader': val_loader,
            'shared_masks': shared_masks,
        })

    # Step 1: Train and evaluate fresh 5-epoch UNet on baseline SMIRK-FLAME.
    flame_unet, flame_history = train_fresh_unet_probe(
        label='SMIRK-FLAME (baseline)',
        render_fn=flame_render_fn,
        train_dataset=train_dataset,
        vgg_loss_fn=vgg_loss_fn,
        masking_module=masking_module,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        vgg_weight=args.vgg_weight,
        seed=args.seed,
    )

    per_eval_rows: Dict[str, List[Dict[str, Any]]] = {}
    flame_baselines: Dict[str, Dict[str, List[float]]] = {}
    for spec in eval_specs:
        samples = evaluate_probe_on_split(
            flame_unet,
            flame_render_fn,
            spec['loader'],
            spec['shared_masks'],
            vgg_loss_fn,
            alexnet_metric_fn,
            masking_module,
            device,
            seed=args.seed,
        )
        flame_baselines[spec['name']] = samples
        n = spec['num_samples']
        per_eval_rows[spec['name']] = [{
            'label': 'SMIRK-FLAME (baseline)',
            'checkpoint': str(args.smirk_checkpoint.resolve()),
            'face_l1': sum(samples['face_l1']) / n,
            'vgg_loss': sum(samples['vgg_loss']) / n,
            'mouth_l1': sum(samples['mouth_l1']) / n,
            'alexnet_dist': (sum(samples['alexnet_dist']) / n) if alexnet_metric_fn is not None else None,
            'psnr_db': sum(samples['psnr_db']) / n,
            'ssim': sum(samples['ssim']) / n,
        }]
    del flame_unet
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    train_histories: Dict[str, List[Dict[str, float]]] = {'SMIRK-FLAME (baseline)': flame_history}

    # Step 2: Train and evaluate identical fresh 5-epoch UNet for each GNMEncoder checkpoint.
    for ckpt_path in args.checkpoints:
        ckpt_resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(ckpt_resolved)
        restrict_facial_dims = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_facial_dims).to(device).eval()
        encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)
        for param in encoder.parameters():
            param.requires_grad_(False)

        label = ckpt_resolved.parent.name if ckpt_resolved.name in {'best.pt', 'latest.pt'} else ckpt_resolved.stem

        def gnm_render_fn(images: torch.Tensor, enc: nn.Module = encoder) -> torch.Tensor:
            params = enc(images)
            gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
            verts, _ = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
            return gnm_renderer(verts, params['camera'])['rendered_img']

        cand_unet, cand_history = train_fresh_unet_probe(
            label=label,
            render_fn=gnm_render_fn,
            train_dataset=train_dataset,
            vgg_loss_fn=vgg_loss_fn,
            masking_module=masking_module,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            lr=args.lr,
            vgg_weight=args.vgg_weight,
            seed=args.seed,
        )
        train_histories[label] = cand_history

        for spec in eval_specs:
            samples = evaluate_probe_on_split(
                cand_unet,
                gnm_render_fn,
                spec['loader'],
                spec['shared_masks'],
                vgg_loss_fn,
                alexnet_metric_fn,
                masking_module,
                device,
                seed=args.seed,
            )
            base = flame_baselines[spec['name']]
            n = spec['num_samples']
            deltas: Dict[str, Any] = {
                k: summarize_paired_deltas(samples[k], base[k])
                for k in ('face_l1', 'vgg_loss', 'mouth_l1', 'psnr_db', 'ssim')
            }
            if alexnet_metric_fn is not None:
                deltas['alexnet_dist'] = summarize_paired_deltas(samples['alexnet_dist'], base['alexnet_dist'])

            per_eval_rows[spec['name']].append({
                'label': label,
                'checkpoint': str(ckpt_resolved),
                'face_l1': sum(samples['face_l1']) / n,
                'vgg_loss': sum(samples['vgg_loss']) / n,
                'mouth_l1': sum(samples['mouth_l1']) / n,
                'alexnet_dist': (sum(samples['alexnet_dist']) / n) if alexnet_metric_fn is not None else None,
                'psnr_db': sum(samples['psnr_db']) / n,
                'ssim': sum(samples['ssim']) / n,
                'paired_delta_vs_flame': deltas,
            })

        del cand_unet, encoder
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print('\n=== SMIRK (CVPR 2024, Table 2) Fresh-UNet Protocol Results ===', flush=True)
    for spec in eval_specs:
        name = spec['name']
        rows = per_eval_rows[name]
        print(f"\nDataset: {name} (val, N={spec['num_samples']})\n", flush=True)
        print(format_table2_markdown(rows) + '\n', flush=True)
        print(f"Paired Δ vs. SMIRK-FLAME (mean ± 95% CI, N={spec['num_samples']}):\n", flush=True)
        print(format_table2_deltas(rows) + '\n', flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'protocol': 'SMIRK (CVPR 2024) Sec. 4.2 / Table 2 Fresh-UNet Reconstruction Faithfulness',
            'git': git_metadata(REPO_ROOT),
            'config': {
                'train_data_dir': str(args.train_data_dir.resolve()),
                'replay_data_dir': str(args.replay_data_dir.resolve()) if args.replay_data_dir else None,
                'train_primary_samples': n_primary,
                'train_replay_samples': n_replay,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'lr': args.lr,
                'vgg_weight': args.vgg_weight,
                'seed': args.seed,
            },
            'train_histories': train_histories,
            'eval_results': {
                spec['name']: {
                    'data_dir': spec['path'],
                    'num_samples': spec['num_samples'],
                    'rows': per_eval_rows[spec['name']],
                }
                for spec in eval_specs
            },
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + '\n')
        print(f'Saved SMIRK Table 2 benchmark JSON to {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
