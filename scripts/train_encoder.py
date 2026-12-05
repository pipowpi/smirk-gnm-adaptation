"""Two-stage GPU trainer for GNMEncoder with frozen SmirkGenerator and GNMRenderer.

Stage 1 (``--stage teacher``):
    Supervises GNMEncoder against SMIRK's frozen FLAME teacher render, projected
    landmarks, and frozen SmirkGenerator reconstructions to lock GNM predictions
    onto the exact shading and camera manifold expected by SmirkGenerator.

Stage 2 (``--stage selfsup``):
    Removes FLAME completely and fine-tunes GNMEncoder purely through
    ``GNMEncoder -> GNM -> GNMRenderer -> Frozen SmirkGenerator`` using
    photometric L1, spatial gradient L1, and GNM parameter regularization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)
from smirk_gnm.losses import (
    build_mouth_roi_mask_batch,
    default_landmark_weights,
    gnm_parameter_prior,
    landmark_reprojection_mse,
    lip_and_eye_detail_loss,
    masked_gradient_l1_loss,
    masked_l1_loss,
    silhouette_overshoot_loss,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments, optionally loading defaults from a ``--config`` JSON file."""
    defaults = resolve_project_paths()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path, default=None)
    pre_args, _ = pre.parse_known_args()

    cfg: Dict[str, Any] = {}
    if pre_args.config is not None:
        cfg = json.loads(pre_args.config.read_text())

    default_data_dir = (defaults['data_root'] / cfg['dataset_rel']) if 'dataset_rel' in cfg else None
    default_out_dir = (defaults['output_root'] / cfg['run_name']) if 'run_name' in cfg else None
    default_resume = (defaults['output_root'] / cfg['resume_rel']) if 'resume_rel' in cfg else None

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument('--stage', choices=['teacher', 'selfsup'], default=cfg.get('stage'), required=('stage' not in cfg))
    parser.add_argument('--data-dir', type=Path, default=default_data_dir, required=(default_data_dir is None), help='Preprocessed dataset dir with manifest.json')
    parser.add_argument('--output-dir', type=Path, default=default_out_dir, required=(default_out_dir is None))
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--resume', type=Path, default=default_resume, help='Path to a GNMEncoder checkpoint (required for selfsup)')
    parser.add_argument('--epochs', type=int, default=cfg.get('epochs', 15))
    parser.add_argument('--batch-size', type=int, default=cfg.get('batch_size', 16))
    parser.add_argument('--num-workers', type=int, default=cfg.get('num_workers', 4))
    parser.add_argument('--head-lr', type=float, default=cfg.get('head_lr', 3e-4))
    parser.add_argument('--backbone-lr', type=float, default=cfg.get('backbone_lr', 3e-5))
    parser.add_argument('--freeze-backbone-epochs', type=int, default=cfg.get('freeze_backbone_epochs', 2))
    parser.add_argument('--full-dims', action='store_true', default=cfg.get('full_dims', False), help='Predict all 253/383 GNM dims instead of 170/350 facial subspace')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default=cfg.get('device', 'cuda'))
    parser.add_argument('--seed', type=int, default=cfg.get('seed', 42))
    return parser.parse_args()


# Checkpoint loading and frozen SmirkGenerator setup live in smirk_gnm.runtime.


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def save_validation_grid(
    output_path: Path,
    images: torch.Tensor,
    gnm_renders: torch.Tensor,
    gnm_recons: torch.Tensor,
    teacher_renders: Optional[torch.Tensor] = None,
    max_rows: int = 4,
) -> None:
    """Save a side-by-side PNG grid of validation inputs, renders, and frozen-translator outputs."""
    rows = min(max_rows, images.shape[0])
    columns = [images[:rows], gnm_renders[:rows], gnm_recons[:rows]]
    if teacher_renders is not None:
        columns.insert(1, teacher_renders[:rows])

    strips = []
    for row_idx in range(rows):
        tiles = [
            (col[row_idx].detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)
            for col in columns
        ]
        strips.append(np.concatenate(tiles, axis=1))
    grid = np.concatenate(strips, axis=0)
    Image.fromarray(grid).save(output_path)


def compute_batch_losses(
    stage: str,
    batch: Dict[str, Any],
    encoder: torch.nn.Module,
    gnm: object,
    gnm_renderer: torch.nn.Module,
    generator: torch.nn.Module,
    landmark_type: object,
    landmark_weights: torch.Tensor,
    create_mask_fn: Any,
    masking_module: Any,
    device: torch.device,
    teacher_encoder: Optional[torch.nn.Module] = None,
    flame: Optional[torch.nn.Module] = None,
    flame_renderer: Optional[torch.nn.Module] = None,
    batch_orth_proj_fn: Optional[Any] = None,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    """Run one forward pass and compute Stage 1 (teacher) or Stage 2 (selfsup) losses."""
    images = batch['image'].to(device)
    landmarks_px = batch['landmarks_px'].to(device)

    params = encoder(images)
    gnm_inputs = {key: val for key, val in params.items() if key != 'camera'}
    vertices, landmarks_3d = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
    gnm_out = gnm_renderer(vertices, params['camera'], landmarks=landmarks_3d)
    gnm_render = gnm_out['rendered_img']
    gnm_lm_ndc = gnm_out['landmarks']

    masked_input = build_gnm_masked_input(
        images, landmarks_px, gnm_render, create_mask_fn, masking_module
    )
    gnm_recon = generator(torch.cat([gnm_render, masked_input], dim=1))
    gnm_mask = (gnm_render.detach().abs().sum(dim=1, keepdim=True) > 0).float()

    prior_loss = gnm_parameter_prior(
        params['identity'], params['expression'], params['rotations'], encoder.head_joint
    )
    recon_l1 = masked_l1_loss(gnm_recon, images, gnm_mask) + 0.25 * masked_l1_loss(gnm_recon, images)
    recon_grad = masked_gradient_l1_loss(gnm_recon, images, gnm_mask)

    visuals: Dict[str, torch.Tensor] = {
        'images': images,
        'gnm_renders': gnm_render,
        'gnm_recons': gnm_recon,
    }

    if stage == 'teacher':
        assert teacher_encoder is not None and flame is not None and flame_renderer is not None and batch_orth_proj_fn is not None
        with torch.no_grad():
            flame_params = teacher_encoder(images)
            flame_out = flame(flame_params)
            teacher_render = flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']
            ndc_xy = images.new_tensor([1.0, -1.0])
            teacher_lm_ndc = batch_orth_proj_fn(flame_out['landmarks_fan_3d'], flame_params['cam'])[
                ..., :2
            ] * ndc_xy
            teacher_mask = (teacher_render.abs().sum(dim=1, keepdim=True) > 0).float()
            union_mask = ((gnm_mask > 0) | (teacher_mask > 0)).float()

        mouth_roi = build_mouth_roi_mask_batch(teacher_lm_ndc) * union_mask
        weighted_mask = union_mask * (1.0 + 2.0 * mouth_roi)
        render_l1 = masked_l1_loss(gnm_render, teacher_render, weighted_mask)
        render_grad = masked_gradient_l1_loss(gnm_render, teacher_render, weighted_mask)
        lm_mse = landmark_reprojection_mse(gnm_lm_ndc, teacher_lm_ndc, landmark_weights)
        lip_detail = lip_and_eye_detail_loss(gnm_lm_ndc, teacher_lm_ndc)
        overshoot = silhouette_overshoot_loss(gnm_render, teacher_mask)

        total = (
            1.0 * render_l1
            + 0.5 * render_grad
            + 2.0 * lm_mse
            + 4.0 * lip_detail
            + 1.5 * overshoot
            + 0.5 * recon_l1
            + 0.1 * recon_grad
            + prior_loss
        )
        metrics = {
            'total': float(total.item()),
            'render_l1': float(render_l1.item()),
            'render_grad': float(render_grad.item()),
            'lm_mse': float(lm_mse.item()),
            'lip_detail': float(lip_detail.item()),
            'overshoot': float(overshoot.item()),
            'recon_l1': float(recon_l1.item()),
            'prior': float(prior_loss.item()),
        }
        visuals['teacher_renders'] = teacher_render
        return total, metrics, visuals

    # Stage 2: pure self-supervised fine-tuning with zero FLAME teacher.
    total = 1.0 * recon_l1 + 0.5 * recon_grad + prior_loss
    metrics = {
        'total': float(total.item()),
        'recon_l1': float(recon_l1.item()),
        'recon_grad': float(recon_grad.item()),
        'prior': float(prior_loss.item()),
    }
    return total, metrics, visuals


def main() -> None:
    """Train GNMEncoder on GPU while keeping SmirkGenerator frozen."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    if args.stage == 'selfsup' and args.resume is None:
        raise ValueError('Stage 2 (--stage selfsup) requires --resume pointing to a Stage 1 checkpoint')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from src.renderer.util import batch_orth_proj
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    create_mask = create_face_hull_mask

    # GNM is a dataclass-based module whose weights are never passed to the optimizer.
    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)

    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    initial_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    encoder = GNMEncoder(
        gnm, initial_camera, restrict_facial_dims=not args.full_dims
    ).to(device)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)

    if args.resume is not None:
        resume_state = load_torch_checkpoint(args.resume.resolve())
        state_dict = resume_state.get('encoder_state_dict', resume_state)
        encoder.load_state_dict(state_dict, strict=True)
        print(f'Resumed GNMEncoder weights from {args.resume}', flush=True)
    else:
        loaded = encoder.load_smirk_backbones(smirk_ckpt)
        print(f'Initialized GNMEncoder backbones from SMIRK checkpoint: {loaded}', flush=True)

    teacher_encoder = None
    flame = None
    flame_renderer = None
    if args.stage == 'teacher':
        ensure_numpy2_flame_compat()
        import src.smirk_encoder as smirk_enc
        import timm
        from src.FLAME.FLAME import FLAME
        from src.renderer.renderer import Renderer

        def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
            model = timm.create_model(name, pretrained=False, features_only=True)
            return model, model.feature_info[-1]['num_chs']

        smirk_enc.create_backbone = offline_backbone
        teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
        enc_weights = {
            key[len('smirk_encoder.'):]: val
            for key, val in smirk_ckpt.items()
            if key.startswith('smirk_encoder.')
        }
        teacher_encoder.load_state_dict(enc_weights, strict=True)
        for param in teacher_encoder.parameters():
            param.requires_grad_(False)

        flame_path = resolve_flame_model_path(smirk_repo, args.flame_model)
        flame = FLAME(flame_model_path=str(flame_path)).to(device).eval()
        for param in flame.parameters():
            param.requires_grad_(False)
        flame_renderer = Renderer().to(device).eval()

    train_dataset = FaceCropDataset(args.data_dir.resolve(), split='train')
    val_dataset = FaceCropDataset(args.data_dir.resolve(), split='val')
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    landmark_weights = default_landmark_weights(68, device)

    manifest_bytes = (args.data_dir.resolve() / 'manifest.json').read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    config = {
        'stage': args.stage,
        'git': git_metadata(REPO_ROOT),
        'manifest_sha256': manifest_sha256,
        'restrict_facial_dims': not args.full_dims,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'head_lr': args.head_lr,
        'backbone_lr': args.backbone_lr,
        'freeze_backbone_epochs': args.freeze_backbone_epochs,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'device': str(device),
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    best_val_loss = float('inf')
    metrics_file = output_dir / 'metrics.jsonl'

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        backbones_unfrozen = epoch > args.freeze_backbone_epochs
        encoder.train()
        encoder.set_backbones_trainable(backbones_unfrozen)

        if epoch == 1 or epoch == args.freeze_backbone_epochs + 1:
            optimizer = torch.optim.Adam(encoder.parameter_groups(args.head_lr, args.backbone_lr))

        train_accum: Dict[str, float] = {}
        train_steps = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, batch_metrics, _ = compute_batch_losses(
                args.stage,
                batch,
                encoder,
                gnm,
                gnm_renderer,
                generator,
                landmark_type,
                landmark_weights,
                create_mask,
                masking_module,
                device,
                teacher_encoder=teacher_encoder,
                flame=flame,
                flame_renderer=flame_renderer,
                batch_orth_proj_fn=batch_orth_proj,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at epoch {epoch}, step {train_steps}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            optimizer.step()
            for key, val in batch_metrics.items():
                train_accum[key] = train_accum.get(key, 0.0) + val
            train_steps += 1

        train_avg = {key: val / max(1, train_steps) for key, val in train_accum.items()}

        encoder.eval()
        val_accum: Dict[str, float] = {}
        val_steps = 0
        first_visuals = None
        with torch.no_grad():
            for batch in val_loader:
                _, batch_metrics, visuals = compute_batch_losses(
                    args.stage,
                    batch,
                    encoder,
                    gnm,
                    gnm_renderer,
                    generator,
                    landmark_type,
                    landmark_weights,
                    create_mask,
                    masking_module,
                    device,
                    teacher_encoder=teacher_encoder,
                    flame=flame,
                    flame_renderer=flame_renderer,
                    batch_orth_proj_fn=batch_orth_proj,
                )
                if first_visuals is None:
                    first_visuals = visuals
                for key, val in batch_metrics.items():
                    val_accum[key] = val_accum.get(key, 0.0) + val
                val_steps += 1

        val_avg = {key: val / max(1, val_steps) for key, val in val_accum.items()}
        if first_visuals is not None:
            save_validation_grid(
                output_dir / f'val_epoch_{epoch:04d}.png',
                first_visuals['images'],
                first_visuals['gnm_renders'],
                first_visuals['gnm_recons'],
                teacher_renders=first_visuals.get('teacher_renders'),
            )

        ckpt_payload = {
            'epoch': epoch,
            'stage': args.stage,
            'manifest_sha256': manifest_sha256,
            'restrict_facial_dims': not args.full_dims,
            'initial_camera': initial_camera.detach().cpu(),
            'encoder_state_dict': encoder.state_dict(),
            'val_metrics': val_avg,
        }
        torch.save(ckpt_payload, output_dir / 'latest.pt')
        if val_avg['total'] < best_val_loss:
            best_val_loss = val_avg['total']
            torch.save(ckpt_payload, output_dir / 'best.pt')

        record = {
            'epoch': epoch,
            'backbones_unfrozen': backbones_unfrozen,
            'seconds': time.perf_counter() - epoch_start,
            'train': train_avg,
            'val': val_avg,
        }
        with metrics_file.open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        print(
            f'Epoch {epoch}/{args.epochs} (backbones={"on" if backbones_unfrozen else "frozen"}) '
            f'train_total={train_avg["total"]:.5f} val_total={val_avg["total"]:.5f} '
            f'val_recon={val_avg["recon_l1"]:.5f} ({record["seconds"]:.1f}s)',
            flush=True,
        )


if __name__ == '__main__':
    main()
