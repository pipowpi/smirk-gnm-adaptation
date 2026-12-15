"""Two-stage GPU trainer for GNMEncoder with frozen SmirkGenerator and GNMRenderer.

Stage 1 (``--stage teacher``):
    Supervises GNMEncoder against SMIRK's frozen FLAME teacher render, projected
    landmarks, and frozen SmirkGenerator reconstructions to lock GNM predictions
    onto the exact shading and camera manifold expected by SmirkGenerator.

Stage 2 (``--stage selfsup``):
    Removes FLAME completely and fine-tunes GNMEncoder through
    ``GNMEncoder -> GNM -> GNMRenderer -> Frozen SmirkGenerator`` using
    photometric L1, spatial gradient L1, frozen VGG16 perceptual loss,
    zero-FLAME MediaPipe 2D inner-face landmark & lip/eye detail supervision,
    and GNM parameter regularization (with optional Stage 1 dataset replay).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import (
    FaceCropDataset,
    build_gnm_masked_input,
    build_gnm_transferred_masked_input,
    pixels_to_ndc,
)
from smirk_gnm.clay_adapter import ClayAdapter
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.geometry import get_vertex_group_tensor
from smirk_gnm.mediapipe_regressor import BarycentricLandmarkRegressor
from smirk_gnm.losses import (
    DINOv2SemanticLoss,
    DynamicGradBalancer,
    PatchGANDiscriminator,
    Sapiens2FeatureLoss,
    VGGPerceptualLoss,
    brow_detail_loss,
    build_midface_roi_mask_batch,
    build_mouth_roi_mask_batch,
    build_uniform_laplacian_edges,
    compute_spectral_expression_weights,
    contact_geometry_loss,
    crop_and_resize_midface_roi,
    crop_and_resize_upper_face_roi,
    default_landmark_weights,
    freeze_norm_layers,
    generator_weight_anchor_loss,
    gnm_parameter_prior,
    inner_face_landmark_weights,
    landmark_reprojection_mse,
    lip_and_eye_detail_loss,
    masked_gradient_l1_loss,
    masked_l1_loss,
    mesh_laplacian_delta_loss,
    nose_mouth_scrunch_loss,
    patchgan_discriminator_loss,
    patchgan_generator_loss,
    silhouette_overshoot_loss,
)
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)
from smirk_gnm.tracking import append_experiment_run, build_run_manifest, write_run_manifest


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
    default_replay_dir = (
        (defaults['data_root'] / cfg['replay_dataset_rel']) if 'replay_dataset_rel' in cfg else None
    )
    default_out_dir = (defaults['output_root'] / cfg['run_name']) if 'run_name' in cfg else None
    default_resume = (defaults['output_root'] / cfg['resume_rel']) if 'resume_rel' in cfg else None
    default_cycle_bank = (
        (defaults['output_root'] / cfg['cycle_bank_rel']) if 'cycle_bank_rel' in cfg else None
    )
    default_stage = cfg.get('stage')
    default_perceptual = cfg.get('perceptual_weight', 0.15 if default_stage == 'selfsup' else 0.0)
    default_anchor = cfg.get('stage1_anchor_weight', 0.05 if default_stage == 'selfsup' else 0.0)

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument('--stage', choices=['teacher', 'selfsup'], default=default_stage, required=(default_stage is None))
    parser.add_argument('--data-dir', type=Path, default=default_data_dir, required=(default_data_dir is None), help='Preprocessed dataset dir with manifest.json')
    parser.add_argument('--replay-data-dir', type=Path, default=default_replay_dir, help='Optional replay dataset dir mixed into train split (e.g. celeba_ffhq_20k_v1)')
    parser.add_argument('--replay-max-samples', type=int, default=cfg.get('replay_max_samples', 0), help='Optional cap on replay train samples (0 = match primary train size)')
    parser.add_argument('--output-dir', type=Path, default=default_out_dir, required=(default_out_dir is None))
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--resume', type=Path, default=default_resume, help='Path to a GNMEncoder checkpoint (required for selfsup unless --allow-scratch-selfsup)')
    parser.add_argument('--allow-scratch-selfsup', action='store_true', default=cfg.get('allow_scratch_selfsup', False), help='Allow Stage 2 (--stage selfsup) without --resume for zero-FLAME-ever scratch ablation')
    parser.add_argument('--unfreeze-generator', action='store_true', default=cfg.get('unfreeze_generator', False), help='Jointly fine-tune SmirkGenerator alongside GNMEncoder (saves generator_state_dict in checkpoint)')
    parser.add_argument('--generator-lr', type=float, default=cfg.get('generator_lr', 1e-5), help='Learning rate for SmirkGenerator when --unfreeze-generator is enabled')
    parser.add_argument('--freeze-generator-norms', action='store_true', default=cfg.get('freeze_generator_norms', False), help='Freeze BatchNorm/InstanceNorm running stats inside SmirkGenerator when fine-tuning')
    parser.add_argument('--generator-anchor-weight', type=float, default=cfg.get('generator_anchor_weight', 0.0), help='L2 weight anchor keeping unfrozen SmirkGenerator near pretrained SMIRK weights')
    parser.add_argument('--use-clay-adapter', action='store_true', default=cfg.get('use_clay_adapter', False), help='Insert zero-init residual ClayAdapter on the 3-channel GNM clay render while keeping SmirkGenerator frozen')
    parser.add_argument('--clay-adapter-channels', type=int, default=cfg.get('clay_adapter_channels', 32), help='Hidden channels for ClayAdapter (default 32, ~11K params)')
    parser.add_argument('--clay-adapter-lr', type=float, default=cfg.get('clay_adapter_lr', 3e-4), help='Learning rate for ClayAdapter')
    parser.add_argument('--gan-weight', type=float, default=cfg.get('gan_weight', 0.0), help='Weight for spectral-norm PatchGAN hinge adversarial loss on gnm_recon')
    parser.add_argument('--gan-lr', type=float, default=cfg.get('gan_lr', 1e-4), help='Learning rate for PatchGANDiscriminator when --gan-weight > 0')
    parser.add_argument('--sapiens2-weight', type=float, default=cfg.get('sapiens2_weight', 0.0), help='Weight for frozen Meta Sapiens2 human-centric feature cosine loss on gnm_recon')
    parser.add_argument('--sapiens2-roi-weight', type=float, default=cfg.get('sapiens2_roi_weight', 0.0), help='Weight for zoomed midface ROI Meta Sapiens2 feature cosine loss (cropped directly at --sapiens2-img-size)')
    parser.add_argument('--sapiens2-upper-roi-weight', type=float, default=cfg.get('sapiens2_upper_roi_weight', 0.0), help='Weight for zoomed upper-face (brows+eyes+glabella) ROI Meta Sapiens2 feature cosine loss')
    parser.add_argument('--sapiens2-mask-weighted-tokens', action='store_true', default=cfg.get('sapiens2_mask_weighted_tokens', False), help='Weight full-frame Sapiens2 spatial/global cosine distance by the downsampled face mask to avoid background token dilution')
    parser.add_argument('--sapiens2-arch', type=str, default=cfg.get('sapiens2_arch', 'sapiens2_0.1b'), help='Sapiens2 backbone architecture name (e.g. sapiens2_0.1b, sapiens2_0.4b)')
    parser.add_argument('--sapiens2-checkpoint', type=Path, default=Path(cfg['sapiens2_checkpoint']) if cfg.get('sapiens2_checkpoint') else None, help='Path to local Sapiens2 .safetensors or .pt checkpoint')
    parser.add_argument('--sapiens2-code-path', type=Path, default=Path(cfg['sapiens2_code_path']) if cfg.get('sapiens2_code_path') else None, help='Optional path to standalone sapiens2.py (defaults to sibling of --sapiens2-checkpoint)')
    parser.add_argument('--sapiens2-img-size', type=int, default=cfg.get('sapiens2_img_size', 224), help='Input resolution for Sapiens2FeatureLoss (multiple of 16, default 224)')
    parser.add_argument('--sapiens2-device', type=str, default=cfg.get('sapiens2_device', None), help='Optional separate device for frozen Sapiens2FeatureLoss (e.g. cuda:1 with CUDA_VISIBLE_DEVICES=2,3)')
    parser.add_argument('--epochs', type=int, default=cfg.get('epochs', 15))
    parser.add_argument('--batch-size', type=int, default=cfg.get('batch_size', 16))
    parser.add_argument('--num-workers', type=int, default=cfg.get('num_workers', 4))
    parser.add_argument('--head-lr', type=float, default=cfg.get('head_lr', 3e-4))
    parser.add_argument('--backbone-lr', type=float, default=cfg.get('backbone_lr', 3e-5))
    parser.add_argument('--lr-schedule', choices=['cosine', 'constant'], default=cfg.get('lr_schedule', 'cosine'))
    parser.add_argument('--min-lr-ratio', type=float, default=cfg.get('min_lr_ratio', 0.1))
    parser.add_argument('--freeze-backbone-epochs', type=int, default=cfg.get('freeze_backbone_epochs', 2))
    parser.add_argument('--freeze-encoder', action='store_true', default=cfg.get('freeze_encoder', False), help='Freeze all GNMEncoder weights and BatchNorm stats (for decoupled generator/adapter polish with zero 3D regression)')
    parser.add_argument('--freeze-shape', action='store_true', default=cfg.get('freeze_shape', False), help='Keep shape_encoder (backbone and head) frozen to prevent identity-expression entanglement')
    parser.add_argument('--freeze-expression-backbone', action='store_true', default=cfg.get('freeze_expression_backbone', False), help='Keep pretrained SMIRK expression_encoder backbone frozen while training its linear head')
    parser.add_argument('--augment', action='store_true', default=cfg.get('augment', False), help='Enable horizontal flip and mild color jitter on train split')
    parser.add_argument('--robust-augment', action='store_true', default=cfg.get('robust_augment', False), help='Enable exact 2x3 affine jitter plus encoder-input-only forehead/patch occlusion and blur on train split')
    parser.add_argument('--perceptual-weight', type=float, default=default_perceptual, help='Weight for frozen VGG16 perceptual loss on gnm_recon (Stage 2 default 0.15)')
    parser.add_argument('--semantic-weight', type=float, default=cfg.get('semantic_weight', 0.0), help='Weight for frozen Apache-2.0 DINOv2 semantic cosine loss on gnm_recon')
    parser.add_argument('--roi-perceptual-weight', type=float, default=cfg.get('roi_perceptual_weight', 0.0), help='Weight for zoomed nose+mouth midface ROI VGG16 perceptual loss')
    parser.add_argument('--roi-semantic-weight', type=float, default=cfg.get('roi_semantic_weight', 0.0), help='Weight for zoomed nose+mouth midface ROI DINOv2 semantic loss')
    parser.add_argument('--roi-crop-size', type=int, default=cfg.get('roi_crop_size', 112), help='Upsampled size for zoomed midface ROI losses (multiple of 14 for DINOv2, default 112)')
    parser.add_argument('--zero-hint-midface', action='store_true', default=cfg.get('zero_hint_midface', False), help='Suppress sparse RGB hint pixels inside nose+mouth midface ROI during training')
    parser.add_argument('--mediapipe-regressor', type=Path, default=Path(cfg['mediapipe_regressor']) if cfg.get('mediapipe_regressor') else None, help='Optional native GNM MediaPipe-68 barycentric regressor (.npz) eliminating MediaPipe-to-iBUG68 topology mismatch')
    parser.add_argument('--mediapipe-brow-weight', type=float, default=cfg.get('mediapipe_brow_weight', 1.0), help='Landmark weight for topology-aligned brows (17..26) when --mediapipe-regressor is enabled (default 1.0)')
    parser.add_argument('--selfsup-lm-weight', type=float, default=cfg.get('selfsup_lm_weight', 2.0), help='Weight for MediaPipe inner-face 2D landmark MSE in Stage 2')
    parser.add_argument('--selfsup-lip-weight', type=float, default=cfg.get('selfsup_lip_weight', 3.0), help='Weight for MediaPipe lip/eye detail loss in Stage 2')
    parser.add_argument('--brow-detail-weight', type=float, default=cfg.get('brow_detail_weight', 0.0), help='Weight for translation-invariant brow furrow/tilt detail loss')
    parser.add_argument('--scrunch-weight', type=float, default=cfg.get('scrunch_weight', 0.0), help='Weight for translation-invariant nose-to-lip scrunch, nostril flare, and mouth-corner loss')
    parser.add_argument('--render-grad-weight', type=float, default=cfg.get('render_grad_weight', 0.5), help='Weight for Stage 1 spatial clay-render gradient L1 (shading creases)')
    parser.add_argument('--midface-roi-boost', type=float, default=cfg.get('midface_roi_boost', 0.0), help='Extra Stage 1 weighting over nose/nasolabial/mouth ROI for mid-face creases')
    parser.add_argument('--cycle-weight', type=float, default=cfg.get('cycle_weight', 0.0), help='Weight for zero-FLAME expression-cycle consistency in Stage 2')
    parser.add_argument('--cycle-bank', type=Path, default=default_cycle_bank, help='Optional fixed GNM expression template bank (.pt) from build_expression_bank.py')
    parser.add_argument('--stage1-anchor-weight', type=float, default=default_anchor, help='Weight for zero-FLAME Stage 1 identity/camera anchor MSE in Stage 2')
    parser.add_argument('--expr-prior-weight', type=float, default=cfg.get('expr_prior_weight', 3e-5), help='Gaussian L2 prior weight on GNM expression coefficients (default 3e-5; raise to ~5e-3 to regularize 350-dim Stage 2)')
    parser.add_argument('--spectral-expr-prior-power', type=float, default=cfg.get('spectral_expr_prior_power', 0.0), help='Graph-Fourier spectral weighting power for GNM expression basis prior (0.0 = flat L2; e.g. 1.5 damps high-frequency tail modes in basis space)')
    parser.add_argument('--detail-huber-beta', type=float, default=cfg.get('detail_huber_beta', 0.0), help='If > 0, use L2-calibrated Smooth-L1 (Huber) beta in NDC for Stage 2 lip/eye and scrunch detail losses (e.g. 0.02)')
    parser.add_argument('--laplacian-weight', type=float, default=cfg.get('laplacian_weight', 0.0), help='Weight for mesh-space discrete Laplacian smoothness ||L ΔV||^2 on canonical expression displacement (e.g. 500.0 or 1500.0)')
    parser.add_argument('--lip-laplacian-boost', type=float, default=cfg.get('lip_laplacian_boost', 1.0), help='Multiplier boosting canonical Laplacian smoothness selectively on GNM upper_lip_region + lower_lip_region (default 1.0 = uniform; e.g. 8.0)')
    parser.add_argument('--contact-weight', type=float, default=cfg.get('contact_weight', 0.0), help='Weight for canonical 3D cross-boundary lip/eyelid non-penetration and closed-contact Z-shear alignment (e.g. 30.0)')
    parser.add_argument('--contact-z-gate-tau', type=float, default=cfg.get('contact_z_gate_tau', 0.03), help='Z-shear close-gate decay scale tau for contact_geometry_loss (default 0.03; e.g. 0.015 for sharper open-mouth release)')
    parser.add_argument('--recon-grad-weight', type=float, default=cfg.get('recon_grad_weight', 0.5), help='Weight for Stage 2 spatial RGB gradient L1 on gnm_recon (default 0.5)')
    parser.add_argument('--dynamic-grad-balance', action='store_true', default=cfg.get('dynamic_grad_balance', False), help='Dynamically balance 3 loss groups (photo/lm/geom) by EMA gradient norm on expression_encoder')
    parser.add_argument('--grad-balance-interval', type=int, default=cfg.get('grad_balance_interval', 25), help='Steps between EMA gradient-norm updates when --dynamic-grad-balance is enabled')
    parser.add_argument('--grad-balance-targets', type=float, nargs=3, default=cfg.get('grad_balance_targets', [0.45, 0.30, 0.25]), help='Target expression gradient shares for [photo, lm, geom] groups')
    parser.add_argument('--adapt-generator-epochs', type=int, default=cfg.get('adapt_generator_epochs', 0), help='Pre-adapt SmirkGenerator on GNM clay renders with encoder frozen for N epochs, then re-freeze generator for Stage 2')
    parser.add_argument('--adapt-generator-lr', type=float, default=cfg.get('adapt_generator_lr', 5e-5), help='Learning rate for staged GNM generator adaptation (--adapt-generator-epochs)')
    parser.add_argument('--full-dims', action='store_true', default=cfg.get('full_dims', False), help='Predict all 253/383 GNM dims instead of 170/350 facial subspace')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default=cfg.get('device', 'cuda'))
    parser.add_argument('--seed', type=int, default=cfg.get('seed', 42))
    return parser.parse_args()


def cosine_lr_multiplier(epoch: int, total_epochs: int, min_lr_ratio: float = 0.1) -> float:
    """Compute smooth cosine decay multiplier in ``[min_lr_ratio, 1.0]`` for 1-indexed ``epoch``."""
    if total_epochs <= 1:
        return 1.0
    progress = min(max((epoch - 1) / float(total_epochs - 1), 0.0), 1.0)
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def apply_lr_schedule(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    total_epochs: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    """Update all optimizer parameter groups in-place using each group's ``base_lr``."""
    mult = cosine_lr_multiplier(epoch, total_epochs, min_lr_ratio) if schedule == 'cosine' else 1.0
    for group in optimizer.param_groups:
        group['lr'] = float(group['base_lr']) * mult
    return mult


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def build_train_dataset(
    primary_dir: Path,
    augment: bool,
    replay_dir: Optional[Path],
    replay_max_samples: int,
    seed: int,
    robust_augment: bool = False,
) -> Tuple[Dataset, int]:
    """Build primary train dataset, optionally concatenated with a deterministic replay slice."""
    primary = FaceCropDataset(primary_dir, split='train', augment=augment, robust_augment=robust_augment)
    if replay_dir is None:
        return primary, 0

    replay = FaceCropDataset(replay_dir, split='train', augment=augment, robust_augment=robust_augment)
    cap = replay_max_samples if replay_max_samples > 0 else len(primary)
    if cap < len(replay):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(replay), size=cap, replace=False).tolist())
        replay_subset: Dataset = Subset(replay, indices)
        replay_count = len(indices)
    else:
        replay_subset = replay
        replay_count = len(replay)
    return ConcatDataset([primary, replay_subset]), replay_count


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
    inner_lm_weights: torch.Tensor,
    create_mask_fn: Any,
    masking_module: Any,
    device: torch.device,
    perceptual_loss_fn: Optional[torch.nn.Module] = None,
    perceptual_weight: float = 0.0,
    semantic_loss_fn: Optional[torch.nn.Module] = None,
    semantic_weight: float = 0.0,
    roi_perceptual_weight: float = 0.0,
    roi_semantic_weight: float = 0.0,
    roi_crop_size: int = 112,
    zero_hint_midface: bool = False,
    selfsup_lm_weight: float = 2.0,
    selfsup_lip_weight: float = 3.0,
    brow_detail_weight: float = 0.0,
    scrunch_weight: float = 0.0,
    render_grad_weight: float = 0.5,
    midface_roi_boost: float = 0.0,
    cycle_weight: float = 0.0,
    cycle_bank: Optional[torch.Tensor] = None,
    anchor_encoder: Optional[torch.nn.Module] = None,
    stage1_anchor_weight: float = 0.0,
    expr_prior_weight: float = 3e-5,
    expr_dim_weights: Optional[torch.Tensor] = None,
    detail_huber_beta: float = 0.0,
    laplacian_weight: float = 0.0,
    laplacian_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]] = None,
    contact_weight: float = 0.0,
    contact_z_gate_tau: float = 0.03,
    recon_grad_weight: float = 0.5,
    grad_balancer: Optional[DynamicGradBalancer] = None,
    face_scale: float = 1.0,
    mask_seed: Optional[int] = None,
    clay_adapter: Optional[torch.nn.Module] = None,
    sapiens2_loss_fn: Optional[torch.nn.Module] = None,
    sapiens2_weight: float = 0.0,
    sapiens2_roi_weight: float = 0.0,
    sapiens2_upper_roi_weight: float = 0.0,
    discriminator: Optional[torch.nn.Module] = None,
    gan_weight: float = 0.0,
    generator_anchor_params: Optional[Dict[str, torch.Tensor]] = None,
    generator_anchor_weight: float = 0.0,
    freeze_encoder: bool = False,
    mp_regressor: Optional[torch.nn.Module] = None,
    teacher_encoder: Optional[torch.nn.Module] = None,
    flame: Optional[torch.nn.Module] = None,
    flame_renderer: Optional[torch.nn.Module] = None,
    batch_orth_proj_fn: Optional[Any] = None,
) -> Tuple[torch.Tensor, Dict[str, float], Dict[str, torch.Tensor]]:
    """Run one forward pass and compute Stage 1 (teacher) or Stage 2 (selfsup) losses."""
    images = batch['image'].to(device)
    encoder_images = batch.get('encoder_image', batch['image']).to(device)
    landmarks_px = batch['landmarks_px'].to(device)
    landmarks_68_px = batch['landmarks_68_px'].to(device)
    mp_lm_ndc_all = pixels_to_ndc(landmarks_68_px)

    with torch.set_grad_enabled(not freeze_encoder and torch.is_grad_enabled()):
        params = encoder(encoder_images)
        gnm_inputs = {key: val for key, val in params.items() if key != 'camera'}
        vertices, landmarks_3d = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
        render_landmarks_3d = mp_regressor(vertices) if (stage == 'selfsup' and mp_regressor is not None) else landmarks_3d
        gnm_out = gnm_renderer(vertices, params['camera'], landmarks=render_landmarks_3d)
        gnm_render = gnm_out['rendered_img']
        gnm_lm_ndc = gnm_out['landmarks']

    exclude_hint_mask = (
        build_midface_roi_mask_batch(mp_lm_ndc_all)
        if (zero_hint_midface and mask_seed is None)
        else None
    )
    masked_input = build_gnm_masked_input(
        images,
        landmarks_px,
        gnm_render,
        create_mask_fn,
        masking_module,
        deterministic_seed=mask_seed,
        exclude_hint_mask=exclude_hint_mask,
    )
    gen_clay_input = clay_adapter(gnm_render) if clay_adapter is not None else gnm_render
    gnm_recon = generator(torch.cat([gen_clay_input, masked_input], dim=1))
    gnm_mask = (gnm_render.detach().abs().sum(dim=1, keepdim=True) > 0).float()
    recon_comp = gnm_recon * gnm_mask + images * (1.0 - gnm_mask)

    prior_loss = gnm_parameter_prior(
        params['identity'],
        params['expression'],
        params['rotations'],
        encoder.head_joint,
        expression_weight=expr_prior_weight,
        expression_dim_weights=expr_dim_weights,
    )
    laplacian_loss = images.new_zeros(())
    contact_loss = images.new_zeros(())
    need_canon = (not freeze_encoder) and ((laplacian_weight > 0.0 and laplacian_buffers is not None) or contact_weight > 0.0)
    if need_canon:
        zero_rot = torch.zeros_like(params['rotations'])
        zero_trans = torch.zeros_like(params['translation'])
        id_det = params['identity'].detach()
        verts_expr_canon, lm_expr_canon = gnm.vertices_and_landmarks(
            landmark_type,
            identity=id_det,
            expression=params['expression'],
            rotations=zero_rot,
            translation=zero_trans,
        )
        with torch.no_grad():
            verts_neut_canon, lm_neut_canon = gnm.vertices_and_landmarks(
                landmark_type,
                identity=id_det,
                expression=torch.zeros_like(params['expression']),
                rotations=zero_rot,
                translation=zero_trans,
            )
        if laplacian_weight > 0.0 and laplacian_buffers is not None:
            lap_src, lap_dst, lap_inv_deg, lap_scale, lap_v_weights = laplacian_buffers
            delta_v = (verts_expr_canon - verts_neut_canon)[:, gnm_renderer.vertex_ids]
            laplacian_loss = mesh_laplacian_delta_loss(
                delta_v, lap_src, lap_dst, lap_inv_deg, scale=lap_scale, vertex_weights=lap_v_weights
            )
        if contact_weight > 0.0:
            contact_loss = contact_geometry_loss(
                lm_expr_canon, lm_neut_canon, scale=face_scale, z_gate_tau=contact_z_gate_tau
            )
    recon_l1 = masked_l1_loss(gnm_recon, images, gnm_mask) + 0.25 * masked_l1_loss(gnm_recon, images)
    recon_grad = masked_gradient_l1_loss(gnm_recon, images, gnm_mask)
    recon_perceptual = (
        perceptual_loss_fn(gnm_recon, images, gnm_mask)
        if (perceptual_loss_fn is not None and perceptual_weight > 0.0)
        else images.new_zeros(())
    )
    recon_semantic = (
        semantic_loss_fn(gnm_recon, images, gnm_mask)
        if (semantic_loss_fn is not None and semantic_weight > 0.0)
        else images.new_zeros(())
    )
    recon_sapiens2 = (
        sapiens2_loss_fn(gnm_recon, images, gnm_mask)
        if (sapiens2_loss_fn is not None and sapiens2_weight > 0.0)
        else images.new_zeros(())
    )
    roi_perceptual = images.new_zeros(())
    roi_semantic = images.new_zeros(())
    roi_sapiens2 = images.new_zeros(())
    upper_roi_sapiens2 = images.new_zeros(())
    pred_roi_cached: Optional[torch.Tensor] = None
    target_roi_cached: Optional[torch.Tensor] = None
    if (
        (roi_perceptual_weight > 0.0 and perceptual_loss_fn is not None)
        or (roi_semantic_weight > 0.0 and semantic_loss_fn is not None)
    ):
        pred_roi_cached, target_roi_cached = crop_and_resize_midface_roi(
            gnm_recon, images, mp_lm_ndc_all, out_size=roi_crop_size
        )
        if roi_perceptual_weight > 0.0 and perceptual_loss_fn is not None:
            roi_perceptual = perceptual_loss_fn(pred_roi_cached, target_roi_cached)
        if roi_semantic_weight > 0.0 and semantic_loss_fn is not None:
            roi_semantic = semantic_loss_fn(pred_roi_cached, target_roi_cached)
    if sapiens2_roi_weight > 0.0 and sapiens2_loss_fn is not None:
        sap2_size = int(getattr(sapiens2_loss_fn, 'img_size', 224))
        if pred_roi_cached is not None and target_roi_cached is not None and roi_crop_size == sap2_size:
            pred_sap2_roi, target_sap2_roi = pred_roi_cached, target_roi_cached
        else:
            pred_sap2_roi, target_sap2_roi = crop_and_resize_midface_roi(
                gnm_recon, images, mp_lm_ndc_all, out_size=sap2_size
            )
        roi_sapiens2 = sapiens2_loss_fn(pred_sap2_roi, target_sap2_roi)
    if sapiens2_upper_roi_weight > 0.0 and sapiens2_loss_fn is not None:
        sap2_size = int(getattr(sapiens2_loss_fn, 'img_size', 224))
        pred_upper_roi, target_upper_roi = crop_and_resize_upper_face_roi(
            gnm_recon, images, mp_lm_ndc_all, out_size=sap2_size
        )
        upper_roi_sapiens2 = sapiens2_loss_fn(pred_upper_roi, target_upper_roi)

    gan_g_loss = images.new_zeros(())
    if discriminator is not None and gan_weight > 0.0:
        prev_disc_grad = [p.requires_grad for p in discriminator.parameters()]
        for p in discriminator.parameters():
            p.requires_grad_(False)
        gan_g_loss = patchgan_generator_loss(discriminator(recon_comp))
        for p, flag in zip(discriminator.parameters(), prev_disc_grad):
            p.requires_grad_(flag)

    gen_anchor_loss = (
        generator_weight_anchor_loss(generator, generator_anchor_params)
        if (generator_anchor_params is not None and generator_anchor_weight > 0.0)
        else images.new_zeros(())
    )

    visuals: Dict[str, torch.Tensor] = {
        'images': images,
        'gnm_renders': gnm_render,
        'gnm_recons': gnm_recon,
        'recon_comp': recon_comp,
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
        if midface_roi_boost > 0.0:
            midface_roi = build_midface_roi_mask_batch(teacher_lm_ndc) * union_mask
            weighted_mask = weighted_mask + union_mask * (midface_roi_boost * midface_roi)
        render_l1 = masked_l1_loss(gnm_render, teacher_render, weighted_mask)
        render_grad = masked_gradient_l1_loss(gnm_render, teacher_render, weighted_mask)
        lm_mse = landmark_reprojection_mse(gnm_lm_ndc, teacher_lm_ndc, landmark_weights)
        lip_detail = lip_and_eye_detail_loss(gnm_lm_ndc, teacher_lm_ndc)
        brow_detail = brow_detail_loss(gnm_lm_ndc, teacher_lm_ndc)
        scrunch = nose_mouth_scrunch_loss(gnm_lm_ndc, teacher_lm_ndc)
        overshoot = silhouette_overshoot_loss(gnm_render, teacher_mask)

        total = (
            1.0 * render_l1
            + render_grad_weight * render_grad
            + 2.0 * lm_mse
            + 4.0 * lip_detail
            + brow_detail_weight * brow_detail
            + scrunch_weight * scrunch
            + 1.5 * overshoot
            + 0.5 * recon_l1
            + 0.1 * recon_grad
            + perceptual_weight * recon_perceptual
            + semantic_weight * recon_semantic
            + laplacian_weight * laplacian_loss
            + contact_weight * contact_loss
            + prior_loss
        )
        metrics = {
            'total': float(total.item()),
            'render_l1': float(render_l1.item()),
            'render_grad': float(render_grad.item()),
            'lm_mse': float(lm_mse.item()),
            'lip_detail': float(lip_detail.item()),
            'brow_detail': float(brow_detail.item()),
            'scrunch': float(scrunch.item()),
            'overshoot': float(overshoot.item()),
            'recon_l1': float(recon_l1.item()),
            'perceptual': float(recon_perceptual.item()),
            'semantic': float(recon_semantic.item()),
            'laplacian': float(laplacian_loss.item()),
            'contact': float(contact_loss.item()),
            'prior': float(prior_loss.item()),
        }
        visuals['teacher_renders'] = teacher_render
        return total, metrics, visuals

    # Stage 2: zero-FLAME self-supervised fine-tuning with MediaPipe geometry, cycle consistency, and Stage 1 anchor.
    mp_lm_ndc = pixels_to_ndc(landmarks_68_px)
    lm_mse = landmark_reprojection_mse(gnm_lm_ndc, mp_lm_ndc, inner_lm_weights)
    lip_detail = lip_and_eye_detail_loss(gnm_lm_ndc, mp_lm_ndc, huber_beta=detail_huber_beta)
    brow_detail = brow_detail_loss(gnm_lm_ndc, mp_lm_ndc)
    scrunch = nose_mouth_scrunch_loss(gnm_lm_ndc, mp_lm_ndc, huber_beta=detail_huber_beta)
    anchor_params = None
    anchor_loss = images.new_zeros(())
    if anchor_encoder is not None and (stage1_anchor_weight > 0.0 or (cycle_weight > 0.0 and cycle_bank is None)):
        with torch.no_grad():
            anchor_params = anchor_encoder(images)
        if stage1_anchor_weight > 0.0:
            anchor_loss = (
                (params['identity'] - anchor_params['identity']).square().mean()
                + (params['camera'] - anchor_params['camera']).square().mean()
            )

    cycle_loss = images.new_zeros(())
    if (not freeze_encoder) and cycle_weight > 0.0 and (cycle_bank is not None or images.shape[0] > 1):
        with torch.no_grad():
            if cycle_bank is not None:
                if mask_seed is not None:
                    bank_gen = torch.Generator(device=device)
                    bank_gen.manual_seed(int(mask_seed) + 17)
                    bank_idx = torch.randint(0, cycle_bank.shape[0], (images.shape[0],), device=device, generator=bank_gen)
                else:
                    bank_idx = torch.randint(0, cycle_bank.shape[0], (images.shape[0],), device=device)
                expr_target = cycle_bank[bank_idx].clone()
            elif anchor_params is not None:
                # Use frozen Stage 1 anchor expressions so the live encoder cannot shrink cycle targets.
                expr_target = torch.roll(anchor_params['expression'], shifts=1, dims=0)
            else:
                expr_target = torch.roll(params['expression'].detach(), shifts=1, dims=0)

            if mask_seed is None:
                scale_jitter = torch.empty((images.shape[0], 1), device=device).uniform_(0.85, 1.25)
                expr_target = expr_target * scale_jitter
                # 10% zero-expression templates (as in SMIRK) prevent over-biasing toward extremes.
                zero_mask = (torch.rand((images.shape[0], 1), device=device) < 0.10).float()
                expr_target = expr_target * (1.0 - zero_mask)

            cycled_inputs = {
                'identity': params['identity'].detach(),
                'expression': expr_target,
                'rotations': params['rotations'].detach(),
                'translation': params['translation'].detach(),
            }
            cycled_verts, _ = gnm.vertices_and_landmarks(landmark_type, **cycled_inputs)
            cycled_out = gnm_renderer(cycled_verts, params['camera'].detach())
            cycled_render = cycled_out['rendered_img']
            src_face_verts = gnm_out['transformed_vertices'].detach()[:, gnm_renderer.vertex_ids]
            dst_face_verts = cycled_out['transformed_vertices'][:, gnm_renderer.vertex_ids]
            cycled_masked = build_gnm_transferred_masked_input(
                images,
                landmarks_px,
                cycled_render,
                src_face_verts,
                dst_face_verts,
                create_mask_fn,
                masking_module,
                deterministic_seed=mask_seed,
            )
            cycled_clay = clay_adapter(cycled_render) if clay_adapter is not None else cycled_render
            cycled_image = generator(torch.cat([cycled_clay, cycled_masked], dim=1)).clamp(0.0, 1.0)
        cycled_params = encoder(cycled_image)
        cycle_loss = (cycled_params['expression'] - expr_target).square().mean()

    photo_group = (
        1.0 * recon_l1
        + recon_grad_weight * recon_grad
        + perceptual_weight * recon_perceptual
        + semantic_weight * recon_semantic
        + roi_perceptual_weight * roi_perceptual
        + roi_semantic_weight * roi_semantic
        + sapiens2_weight * recon_sapiens2
        + sapiens2_roi_weight * roi_sapiens2
        + sapiens2_upper_roi_weight * upper_roi_sapiens2
        + gan_weight * gan_g_loss
    )
    lm_group = (
        selfsup_lm_weight * lm_mse
        + selfsup_lip_weight * lip_detail
        + brow_detail_weight * brow_detail
        + scrunch_weight * scrunch
    )
    geom_group = (
        cycle_weight * cycle_loss
        + stage1_anchor_weight * anchor_loss
        + laplacian_weight * laplacian_loss
        + contact_weight * contact_loss
        + prior_loss
    )
    if grad_balancer is not None:
        group_losses = {'photo': photo_group, 'lm': lm_group, 'geom': geom_group}
        grad_balancer.maybe_update(group_losses, list(encoder.expression_encoder.parameters()))
        total = grad_balancer.combine(group_losses)
    else:
        total = photo_group + lm_group + geom_group
    if generator_anchor_weight > 0.0:
        total = total + generator_anchor_weight * gen_anchor_loss
    metrics = {
        'total': float(total.item()),
        'recon_l1': float(recon_l1.item()),
        'recon_grad': float(recon_grad.item()),
        'perceptual': float(recon_perceptual.item()),
        'semantic': float(recon_semantic.item()),
        'roi_perceptual': float(roi_perceptual.item()),
        'roi_semantic': float(roi_semantic.item()),
        'sapiens2': float(recon_sapiens2.item()),
        'roi_sapiens2': float(roi_sapiens2.item()),
        'upper_roi_sapiens2': float(upper_roi_sapiens2.item()),
        'gan_g': float(gan_g_loss.item()),
        'gen_anchor': float(gen_anchor_loss.item()),
        'lm_mse': float(lm_mse.item()),
        'lip_detail': float(lip_detail.item()),
        'brow_detail': float(brow_detail.item()),
        'scrunch': float(scrunch.item()),
        'cycle': float(cycle_loss.item()),
        'anchor': float(anchor_loss.item()),
        'laplacian': float(laplacian_loss.item()),
        'contact': float(contact_loss.item()),
        'prior': float(prior_loss.item()),
    }
    return total, metrics, visuals


def main() -> None:
    """Train GNMEncoder on GPU while keeping SmirkGenerator frozen."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    if args.stage == 'selfsup' and args.resume is None and not args.allow_scratch_selfsup:
        raise ValueError(
            'Stage 2 (--stage selfsup) requires --resume pointing to a Stage 1 checkpoint '
            '(or pass --allow-scratch-selfsup for zero-FLAME scratch ablation)'
        )
    if args.stage == 'selfsup' and args.resume is None and args.allow_scratch_selfsup:
        if args.stage1_anchor_weight > 0.0:
            print(
                'Zero-FLAME scratch selfsup enabled without --resume: forcing stage1_anchor_weight=0.0',
                flush=True,
            )
            args.stage1_anchor_weight = 0.0
    if args.freeze_encoder:
        if args.cycle_weight > 0.0:
            print('freeze_encoder enabled: forcing cycle_weight=0.0 (encoder is frozen)', flush=True)
            args.cycle_weight = 0.0
        if args.dynamic_grad_balance:
            print('freeze_encoder enabled: disabling dynamic_grad_balance (encoder is frozen)', flush=True)
            args.dynamic_grad_balance = False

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
    neutral_face = gnm.template_vertex_positions.detach()[gnm_renderer.vertex_ids]
    face_scale = float((neutral_face.amax(dim=0) - neutral_face.amin(dim=0))[:2].max().item())
    laplacian_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]] = None
    spectral_expr_weights: Optional[torch.Tensor] = None
    if args.laplacian_weight > 0.0 or args.spectral_expr_prior_power > 0.0:
        lap_src, lap_dst, lap_inv_deg = build_uniform_laplacian_edges(
            gnm_renderer.faces, num_vertices=int(gnm_renderer.vertex_ids.numel())
        )
        if args.laplacian_weight > 0.0:
            lap_v_weights: Optional[torch.Tensor] = None
            if args.lip_laplacian_boost > 1.0:
                upper_lip = get_vertex_group_tensor(gnm, 'upper_lip_region').to(device) > 0.5
                lower_lip = get_vertex_group_tensor(gnm, 'lower_lip_region').to(device) > 0.5
                lip_mask_hm = (upper_lip | lower_lip)[gnm_renderer.vertex_ids]
                lap_v_weights = torch.where(
                    lip_mask_hm,
                    torch.full_like(lap_inv_deg, float(args.lip_laplacian_boost)),
                    torch.ones_like(lap_inv_deg),
                )
                print(
                    f'Enabled lip-weighted Laplacian boost ({args.lip_laplacian_boost:g}x on '
                    f'{int(lip_mask_hm.sum().item())}/{int(lip_mask_hm.numel())} hockey_mask lip vertices)',
                    flush=True,
                )
            laplacian_buffers = (lap_src, lap_dst, lap_inv_deg, face_scale, lap_v_weights)
        if args.spectral_expr_prior_power > 0.0:
            with torch.no_grad():
                e_dim = int(gnm.expression_dim)
                eye_expr = torch.eye(e_dim, device=device, dtype=torch.float32)
                zero_id_1 = torch.zeros((1, int(gnm.identity_dim)), device=device, dtype=torch.float32)
                zero_expr_1 = torch.zeros((1, e_dim), device=device, dtype=torch.float32)
                zero_rot_1 = torch.zeros((1, int(gnm.num_joints), 3), device=device, dtype=torch.float32)
                zero_tr_1 = torch.zeros((1, 3), device=device, dtype=torch.float32)
                neut_verts, _ = gnm.vertices_and_landmarks(
                    landmark_type,
                    identity=zero_id_1,
                    expression=zero_expr_1,
                    rotations=zero_rot_1,
                    translation=zero_tr_1,
                )
                neut_hm = neut_verts[:, gnm_renderer.vertex_ids]
                basis_chunks = []
                for start in range(0, e_dim, 64):
                    end = min(e_dim, start + 64)
                    c_len = end - start
                    c_verts, _ = gnm.vertices_and_landmarks(
                        landmark_type,
                        identity=zero_id_1.expand(c_len, -1),
                        expression=eye_expr[start:end],
                        rotations=zero_rot_1.expand(c_len, -1, -1),
                        translation=zero_tr_1.expand(c_len, -1),
                    )
                    basis_chunks.append(c_verts[:, gnm_renderer.vertex_ids] - neut_hm)
                basis_disp = torch.cat(basis_chunks, dim=0)
                spectral_expr_weights = compute_spectral_expression_weights(
                    basis_disp,
                    lap_src,
                    lap_dst,
                    lap_inv_deg,
                    power=args.spectral_expr_prior_power,
                )
            print(
                f'Enabled Graph-Fourier spectral expression prior (power={args.spectral_expr_prior_power:g}, '
                f'min={float(spectral_expr_weights.min()):.2f}, '
                f'median={float(spectral_expr_weights.median()):.2f}, '
                f'max={float(spectral_expr_weights.max()):.2f})',
                flush=True,
            )

    encoder = GNMEncoder(
        gnm, initial_camera, restrict_facial_dims=not args.full_dims
    ).to(device)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)

    perceptual_loss_fn: Optional[torch.nn.Module] = None
    if args.perceptual_weight > 0.0 or args.roi_perceptual_weight > 0.0:
        perceptual_loss_fn = VGGPerceptualLoss().to(device).eval()

    semantic_loss_fn: Optional[torch.nn.Module] = None
    if args.semantic_weight > 0.0 or args.roi_semantic_weight > 0.0:
        semantic_loss_fn = DINOv2SemanticLoss().to(device).eval()

    sapiens2_loss_fn: Optional[torch.nn.Module] = None
    sap2_enabled = (
        args.sapiens2_weight > 0.0
        or args.sapiens2_roi_weight > 0.0
        or args.sapiens2_upper_roi_weight > 0.0
    )
    if sap2_enabled:
        if args.sapiens2_checkpoint is None:
            raise ValueError('--sapiens2-checkpoint is required when any Sapiens2 loss weight > 0')
        sap2_device = torch.device(args.sapiens2_device) if args.sapiens2_device else device
        sapiens2_loss_fn = Sapiens2FeatureLoss(
            checkpoint_path=args.sapiens2_checkpoint.resolve(),
            arch=args.sapiens2_arch,
            code_path=args.sapiens2_code_path.resolve() if args.sapiens2_code_path is not None else None,
            img_size=args.sapiens2_img_size,
            mask_weighted_tokens=args.sapiens2_mask_weighted_tokens,
        ).to(sap2_device).eval()
        print(
            f'Loaded frozen Sapiens2FeatureLoss ({args.sapiens2_arch}, img_size={args.sapiens2_img_size}, '
            f'mask_weighted_tokens={args.sapiens2_mask_weighted_tokens}, '
            f'device={sap2_device}) from {args.sapiens2_checkpoint}',
            flush=True,
        )

    # Snapshot pretrained SMIRK generator weights before resuming/fine-tuning for L2 anchoring.
    generator_anchor_params: Optional[Dict[str, torch.Tensor]] = None
    if args.unfreeze_generator and args.generator_anchor_weight > 0.0:
        generator_anchor_params = {name: p.detach().clone() for name, p in generator.named_parameters()}

    clay_adapter: Optional[ClayAdapter] = None
    if args.use_clay_adapter:
        clay_adapter = ClayAdapter(hidden_channels=args.clay_adapter_channels).to(device)
        n_adapt = sum(p.numel() for p in clay_adapter.parameters())
        print(
            f'Enabled zero-init residual ClayAdapter (ch={args.clay_adapter_channels}, '
            f'{n_adapt:,} params, lr={args.clay_adapter_lr:g})',
            flush=True,
        )

    if args.resume is not None:
        resume_state = load_torch_checkpoint(args.resume.resolve())
        state_dict = resume_state.get('encoder_state_dict', resume_state)
        encoder.load_state_dict(state_dict, strict=True)
        print(f'Resumed GNMEncoder weights from {args.resume}', flush=True)
        if 'generator_state_dict' in resume_state:
            generator.load_state_dict(resume_state['generator_state_dict'], strict=True)
            print(f'Resumed SmirkGenerator weights from {args.resume}', flush=True)
        if 'clay_adapter_state_dict' in resume_state:
            if clay_adapter is None:
                ch = int(resume_state.get('clay_adapter_channels', args.clay_adapter_channels))
                clay_adapter = ClayAdapter(hidden_channels=ch).to(device)
            clay_adapter.load_state_dict(resume_state['clay_adapter_state_dict'], strict=True)
            print(f'Resumed ClayAdapter weights from {args.resume}', flush=True)
    else:
        loaded = encoder.load_smirk_backbones(smirk_ckpt)
        print(f'Initialized GNMEncoder backbones from SMIRK checkpoint: {loaded}', flush=True)

    if args.unfreeze_generator:
        for param in generator.parameters():
            param.requires_grad_(True)
        mode_str = 'decoupled frozen-encoder polish' if args.freeze_encoder else 'joint fine-tuning'
        print(f'Unfroze SmirkGenerator for {mode_str} (lr={args.generator_lr:g})', flush=True)
    if args.freeze_encoder and not args.unfreeze_generator and clay_adapter is None:
        raise ValueError('--freeze-encoder requires --unfreeze-generator or --use-clay-adapter (or a checkpoint with ClayAdapter)')

    discriminator: Optional[PatchGANDiscriminator] = None
    disc_optimizer: Optional[torch.optim.Optimizer] = None
    if args.gan_weight > 0.0:
        discriminator = PatchGANDiscriminator().to(device)
        disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.gan_lr, betas=(0.0, 0.9))
        for group in disc_optimizer.param_groups:
            group['base_lr'] = group['lr']
        n_disc = sum(p.numel() for p in discriminator.parameters())
        print(
            f'Enabled spectral-norm PatchGANDiscriminator ({n_disc:,} params, '
            f'gan_weight={args.gan_weight:g}, gan_lr={args.gan_lr:g})',
            flush=True,
        )

    anchor_encoder: Optional[torch.nn.Module] = None
    if (
        args.stage == 'selfsup'
        and args.resume is not None
        and not args.freeze_encoder
        and (args.stage1_anchor_weight > 0.0 or (args.cycle_weight > 0.0 and args.cycle_bank is None))
    ):
        anchor_encoder = copy.deepcopy(encoder).to(device).eval()
        for param in anchor_encoder.parameters():
            param.requires_grad_(False)

    cycle_bank: Optional[torch.Tensor] = None
    if args.stage == 'selfsup' and args.cycle_weight > 0.0 and args.cycle_bank is not None:
        bank_payload = load_torch_checkpoint(args.cycle_bank.resolve())
        bank_tensor = bank_payload['expressions'] if isinstance(bank_payload, dict) else bank_payload
        if bank_tensor.ndim != 2 or bank_tensor.shape[1] != gnm.expression_dim:
            raise ValueError(
                f'Invalid cycle bank shape {tuple(bank_tensor.shape)}, expected (N, {gnm.expression_dim})'
            )
        cycle_bank = bank_tensor.to(device=device, dtype=torch.float32)
        print(f'Loaded {cycle_bank.shape[0]} fixed expression templates from {args.cycle_bank}', flush=True)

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

    replay_dir = args.replay_data_dir.resolve() if args.replay_data_dir is not None else None
    train_dataset, replay_samples = build_train_dataset(
        args.data_dir.resolve(),
        augment=args.augment,
        replay_dir=replay_dir,
        replay_max_samples=args.replay_max_samples,
        seed=args.seed,
        robust_augment=args.robust_augment,
    )
    val_dataset = FaceCropDataset(args.data_dir.resolve(), split='val', augment=False)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    replay_val_loader = None
    if replay_dir is not None:
        replay_val_full = FaceCropDataset(replay_dir, split='val', augment=False)
        replay_val_sub = Subset(replay_val_full, list(range(min(200, len(replay_val_full)))))
        replay_val_loader = DataLoader(
            replay_val_sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
        )
    landmark_weights = default_landmark_weights(68, device)
    inner_lm_weights = inner_face_landmark_weights(68, device)
    mp_regressor: Optional[BarycentricLandmarkRegressor] = None
    if args.stage == 'selfsup' and args.mediapipe_regressor is not None:
        mp_regressor = BarycentricLandmarkRegressor.from_npz(args.mediapipe_regressor).to(device).eval()
        inner_lm_weights[17:27] = float(args.mediapipe_brow_weight)
        inner_lm_weights = inner_lm_weights * mp_regressor.valid_mask.to(inner_lm_weights.dtype)
        print(
            f'Loaded native GNM MediaPipe-68 barycentric regressor from {args.mediapipe_regressor} '
            f'(valid={int(mp_regressor.valid_mask.sum().item())}/68, brow_weight={args.mediapipe_brow_weight:g})',
            flush=True,
        )

    manifest_bytes = (args.data_dir.resolve() / 'manifest.json').read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    config = {
        'stage': args.stage,
        'git': git_metadata(REPO_ROOT),
        'manifest_sha256': manifest_sha256,
        'restrict_facial_dims': not args.full_dims,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'allow_scratch_selfsup': args.allow_scratch_selfsup,
        'unfreeze_generator': args.unfreeze_generator,
        'generator_lr': args.generator_lr if args.unfreeze_generator else None,
        'freeze_generator_norms': args.freeze_generator_norms,
        'generator_anchor_weight': args.generator_anchor_weight,
        'use_clay_adapter': clay_adapter is not None,
        'clay_adapter_channels': clay_adapter.hidden_channels if clay_adapter is not None else None,
        'clay_adapter_lr': args.clay_adapter_lr if clay_adapter is not None else None,
        'gan_weight': args.gan_weight,
        'gan_lr': args.gan_lr if args.gan_weight > 0.0 else None,
        'sapiens2_weight': args.sapiens2_weight,
        'sapiens2_roi_weight': args.sapiens2_roi_weight,
        'sapiens2_upper_roi_weight': args.sapiens2_upper_roi_weight,
        'sapiens2_mask_weighted_tokens': args.sapiens2_mask_weighted_tokens,
        'sapiens2_arch': args.sapiens2_arch if sap2_enabled else None,
        'sapiens2_img_size': args.sapiens2_img_size if sap2_enabled else None,
        'head_lr': args.head_lr,
        'backbone_lr': args.backbone_lr,
        'lr_schedule': args.lr_schedule,
        'min_lr_ratio': args.min_lr_ratio,
        'freeze_backbone_epochs': args.freeze_backbone_epochs,
        'freeze_encoder': args.freeze_encoder,
        'freeze_shape': args.freeze_shape,
        'freeze_expression_backbone': args.freeze_expression_backbone,
        'augment': args.augment,
        'robust_augment': args.robust_augment,
        'perceptual_weight': args.perceptual_weight,
        'semantic_weight': args.semantic_weight,
        'roi_perceptual_weight': args.roi_perceptual_weight,
        'roi_semantic_weight': args.roi_semantic_weight,
        'roi_crop_size': args.roi_crop_size,
        'zero_hint_midface': args.zero_hint_midface,
        'mediapipe_regressor': str(args.mediapipe_regressor.resolve()) if args.mediapipe_regressor is not None else None,
        'mediapipe_brow_weight': args.mediapipe_brow_weight if args.mediapipe_regressor is not None else None,
        'selfsup_lm_weight': args.selfsup_lm_weight,
        'selfsup_lip_weight': args.selfsup_lip_weight,
        'brow_detail_weight': args.brow_detail_weight,
        'scrunch_weight': args.scrunch_weight,
        'render_grad_weight': args.render_grad_weight,
        'midface_roi_boost': args.midface_roi_boost,
        'cycle_weight': args.cycle_weight,
        'cycle_bank': str(args.cycle_bank.resolve()) if (args.cycle_bank is not None and args.cycle_weight > 0.0) else None,
        'stage1_anchor_weight': args.stage1_anchor_weight,
        'expr_prior_weight': args.expr_prior_weight,
        'spectral_expr_prior_power': args.spectral_expr_prior_power,
        'detail_huber_beta': args.detail_huber_beta,
        'laplacian_weight': args.laplacian_weight,
        'lip_laplacian_boost': args.lip_laplacian_boost,
        'contact_weight': args.contact_weight,
        'contact_z_gate_tau': args.contact_z_gate_tau,
        'recon_grad_weight': args.recon_grad_weight,
        'dynamic_grad_balance': args.dynamic_grad_balance,
        'grad_balance_interval': args.grad_balance_interval if args.dynamic_grad_balance else None,
        'grad_balance_targets': list(args.grad_balance_targets) if args.dynamic_grad_balance else None,
        'adapt_generator_epochs': args.adapt_generator_epochs,
        'adapt_generator_lr': args.adapt_generator_lr if args.adapt_generator_epochs > 0 else None,
        'train_samples': len(train_dataset),
        'replay_samples': replay_samples,
        'val_samples': len(val_dataset),
        'device': str(device),
    }
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    defaults_paths = resolve_project_paths()
    known_roots = {
        'DATA_ROOT': defaults_paths['data_root'],
        'OUTPUT_ROOT': defaults_paths['output_root'],
        'REPO_ROOT': REPO_ROOT,
    }
    parameter_class = {
        'architecture': 'GNMEncoder (3x MobileNetV3-Large) + Apache-2.0 GNM (hockey_mask, 8870 tris)',
        'restrict_facial_dims': not args.full_dims,
        'active_dims': '170 facial id + 350 regional expr + 6 pose/cam' if not args.full_dims else '253 id + 383 expr + 6 pose/cam',
        'freeze_encoder': args.freeze_encoder,
        'freeze_shape': args.freeze_shape,
        'freeze_expression_backbone': args.freeze_expression_backbone,
        'unfreeze_generator': args.unfreeze_generator,
        'use_clay_adapter': clay_adapter is not None,
        'gan_weight': args.gan_weight,
        'sapiens2_weight': args.sapiens2_weight,
    }
    targets_list = (
        ['frozen_SMIRK_FLAME_render', 'FLAME_68_landmarks', 'real_RGB_recon']
        if args.stage == 'teacher'
        else [
            'real_RGB_input_photo (L1/Grad/VGG16/DINOv2/MidfaceROI)',
            'MediaPipe_2D_inner_face_landmarks',
            'Stage1_identity_camera_anchor',
            'canonical_3D_GNM_contact_and_laplacian',
        ]
    )
    dataset_info = {
        'primary': args.data_dir.resolve(),
        'replay': replay_dir,
        'train_samples': len(train_dataset),
        'replay_samples': replay_samples,
        'val_samples': len(val_dataset),
    }
    best_epoch_num: Optional[int] = None
    best_val_snapshot: Optional[Dict[str, float]] = None
    best_replay_snapshot: Optional[Dict[str, float]] = None
    write_run_manifest(
        output_dir,
        build_run_manifest(
            run_name=output_dir.name,
            stage=args.stage,
            git_info=config['git'],
            manifest_sha256=manifest_sha256,
            hyperparameters=config,
            parameter_class=parameter_class,
            targets=targets_list,
            dataset_info=dataset_info,
            status='running',
            known_roots=known_roots,
        ),
    )

    # Create a single persistent Adam optimizer so head moments are preserved when backbones unfreeze.
    start_unfrozen = (not args.freeze_encoder) and (args.freeze_backbone_epochs <= 0)
    if args.freeze_encoder:
        encoder.requires_grad_(False)
        encoder.eval()
        initial_groups = []
        backbones_added_to_optimizer = True
        print('Froze all GNMEncoder parameters & BatchNorm stats (3D geometry locked)', flush=True)
    else:
        encoder.set_backbones_trainable(start_unfrozen)
        if args.freeze_shape:
            encoder.shape_encoder.requires_grad_(False)
            encoder.shape_encoder.eval()
        if args.freeze_expression_backbone:
            encoder.expression_encoder.encoder.requires_grad_(False)
            encoder.expression_encoder.encoder.eval()
        initial_groups = encoder.parameter_groups(args.head_lr, args.backbone_lr)
        backbones_added_to_optimizer = start_unfrozen
    if args.unfreeze_generator:
        initial_groups.append({'params': list(generator.parameters()), 'lr': args.generator_lr})
    if clay_adapter is not None:
        initial_groups.append({'params': list(clay_adapter.parameters()), 'lr': args.clay_adapter_lr})
    for group in initial_groups:
        group['base_lr'] = group['lr']
    optimizer = torch.optim.Adam(initial_groups)

    if args.stage == 'selfsup' and args.adapt_generator_epochs > 0:
        print(
            f'Pre-adapting SmirkGenerator to GNM clay renders for {args.adapt_generator_epochs} epoch(s) '
            f'(encoder frozen, lr={args.adapt_generator_lr:g})...',
            flush=True,
        )
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad_(False)
        generator.train()
        for param in generator.parameters():
            param.requires_grad_(True)
        gen_opt = torch.optim.Adam(generator.parameters(), lr=args.adapt_generator_lr)
        for gen_ep in range(1, args.adapt_generator_epochs + 1):
            g_start = time.perf_counter()
            g_loss_sum = 0.0
            g_steps = 0
            for batch in train_loader:
                images = batch['image'].to(device)
                landmarks_px = batch['landmarks_px'].to(device)
                with torch.no_grad():
                    enc_params = encoder(images)
                    gnm_in = {k: v for k, v in enc_params.items() if k != 'camera'}
                    verts, lm3d = gnm.vertices_and_landmarks(landmark_type, **gnm_in)
                    gnm_render = gnm_renderer(verts, enc_params['camera'], landmarks=lm3d)['rendered_img']
                    gnm_mask = (gnm_render.abs().sum(dim=1, keepdim=True) > 0).float()
                    masked_in = build_gnm_masked_input(
                        images, landmarks_px, gnm_render, create_mask, masking_module, deterministic_seed=None
                    )
                gen_opt.zero_grad(set_to_none=True)
                gnm_recon = generator(torch.cat([gnm_render, masked_in], dim=1))
                g_l1 = masked_l1_loss(gnm_recon, images, gnm_mask) + 0.25 * masked_l1_loss(gnm_recon, images)
                g_grad = masked_gradient_l1_loss(gnm_recon, images, gnm_mask)
                g_perc = (
                    perceptual_loss_fn(gnm_recon, images, gnm_mask)
                    if perceptual_loss_fn is not None
                    else images.new_zeros(())
                )
                g_loss = g_l1 + 0.5 * g_grad + 0.1 * g_perc
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0, error_if_nonfinite=True)
                gen_opt.step()
                g_loss_sum += float(g_loss.item())
                g_steps += 1
            print(
                f'  [GenAdapt {gen_ep}/{args.adapt_generator_epochs}] loss={g_loss_sum / max(1, g_steps):.5f} '
                f'({time.perf_counter() - g_start:.1f}s)',
                flush=True,
            )
        torch.save({'generator_state_dict': generator.state_dict()}, output_dir / 'adapted_generator.pt')
        if not args.unfreeze_generator:
            generator.eval()
            for param in generator.parameters():
                param.requires_grad_(False)
        for param in encoder.parameters():
            param.requires_grad_(True)
        print(f'Saved GNM-adapted SmirkGenerator to {output_dir / "adapted_generator.pt"} and re-froze generator.', flush=True)

    grad_balancer: Optional[DynamicGradBalancer] = None
    if args.stage == 'selfsup' and args.dynamic_grad_balance:
        t_photo, t_lm, t_geom = args.grad_balance_targets
        grad_balancer = DynamicGradBalancer(
            {'photo': t_photo, 'lm': t_lm, 'geom': t_geom},
            update_interval=args.grad_balance_interval,
        )
        print(
            f'Enabled DynamicGradBalancer (targets photo={t_photo:.2f}, lm={t_lm:.2f}, geom={t_geom:.2f}, '
            f'interval={args.grad_balance_interval})', flush=True,
        )

    best_val_loss = float('inf')
    metrics_file = output_dir / 'metrics.jsonl'

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        backbones_unfrozen = (not args.freeze_encoder) and (epoch > args.freeze_backbone_epochs)
        if args.freeze_encoder:
            encoder.eval()
            encoder.requires_grad_(False)
        else:
            encoder.train()
            encoder.set_backbones_trainable(backbones_unfrozen)
            if args.freeze_shape:
                encoder.shape_encoder.requires_grad_(False)
                encoder.shape_encoder.eval()
            if args.freeze_expression_backbone:
                encoder.expression_encoder.encoder.requires_grad_(False)
                encoder.expression_encoder.encoder.eval()
        if args.unfreeze_generator:
            generator.train()
            if args.freeze_generator_norms:
                freeze_norm_layers(generator)
        if clay_adapter is not None:
            clay_adapter.train()
        if discriminator is not None:
            discriminator.train()

        if backbones_unfrozen and not backbones_added_to_optimizer:
            all_groups = encoder.parameter_groups(args.head_lr, args.backbone_lr)
            if len(all_groups) > 1:
                backbone_group = dict(all_groups[1])
                backbone_group['base_lr'] = backbone_group['lr']
                optimizer.add_param_group(backbone_group)
            backbones_added_to_optimizer = True

        lr_mult = apply_lr_schedule(
            optimizer, epoch, args.epochs, args.lr_schedule, args.min_lr_ratio
        )
        if disc_optimizer is not None:
            apply_lr_schedule(disc_optimizer, epoch, args.epochs, args.lr_schedule, args.min_lr_ratio)

        train_accum: Dict[str, float] = {}
        train_steps = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, batch_metrics, step_visuals = compute_batch_losses(
                args.stage,
                batch,
                encoder,
                gnm,
                gnm_renderer,
                generator,
                landmark_type,
                landmark_weights,
                inner_lm_weights,
                create_mask,
                masking_module,
                device,
                perceptual_loss_fn=perceptual_loss_fn,
                perceptual_weight=args.perceptual_weight,
                semantic_loss_fn=semantic_loss_fn,
                semantic_weight=args.semantic_weight,
                roi_perceptual_weight=args.roi_perceptual_weight,
                roi_semantic_weight=args.roi_semantic_weight,
                roi_crop_size=args.roi_crop_size,
                zero_hint_midface=args.zero_hint_midface,
                selfsup_lm_weight=args.selfsup_lm_weight,
                selfsup_lip_weight=args.selfsup_lip_weight,
                brow_detail_weight=args.brow_detail_weight,
                scrunch_weight=args.scrunch_weight,
                render_grad_weight=args.render_grad_weight,
                midface_roi_boost=args.midface_roi_boost,
                cycle_weight=args.cycle_weight,
                cycle_bank=cycle_bank,
                anchor_encoder=anchor_encoder,
                stage1_anchor_weight=args.stage1_anchor_weight,
                expr_prior_weight=args.expr_prior_weight,
                expr_dim_weights=spectral_expr_weights,
                detail_huber_beta=args.detail_huber_beta,
                laplacian_weight=args.laplacian_weight,
                laplacian_buffers=laplacian_buffers,
                contact_weight=args.contact_weight,
                contact_z_gate_tau=args.contact_z_gate_tau,
                recon_grad_weight=args.recon_grad_weight,
                grad_balancer=grad_balancer,
                face_scale=face_scale,
                mask_seed=None,
                clay_adapter=clay_adapter,
                sapiens2_loss_fn=sapiens2_loss_fn,
                sapiens2_weight=args.sapiens2_weight,
                sapiens2_roi_weight=args.sapiens2_roi_weight,
                sapiens2_upper_roi_weight=args.sapiens2_upper_roi_weight,
                discriminator=discriminator,
                gan_weight=args.gan_weight,
                generator_anchor_params=generator_anchor_params,
                generator_anchor_weight=args.generator_anchor_weight,
                mp_regressor=mp_regressor,
                freeze_encoder=args.freeze_encoder,
                teacher_encoder=teacher_encoder,
                flame=flame,
                flame_renderer=flame_renderer,
                batch_orth_proj_fn=batch_orth_proj,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at epoch {epoch}, step {train_steps}')
            loss.backward()
            if not args.freeze_encoder:
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0, error_if_nonfinite=True)
            if args.unfreeze_generator:
                torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0, error_if_nonfinite=True)
            if clay_adapter is not None:
                torch.nn.utils.clip_grad_norm_(clay_adapter.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if discriminator is not None and disc_optimizer is not None:
                for p in discriminator.parameters():
                    p.requires_grad_(True)
                disc_optimizer.zero_grad(set_to_none=True)
                real_logits = discriminator(step_visuals['images'])
                fake_logits = discriminator(step_visuals['recon_comp'].detach())
                d_loss = patchgan_discriminator_loss(real_logits, fake_logits)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0, error_if_nonfinite=True)
                disc_optimizer.step()
                batch_metrics['gan_d'] = float(d_loss.item())
            for key, val in batch_metrics.items():
                train_accum[key] = train_accum.get(key, 0.0) + val
            train_steps += 1

        train_avg = {key: val / max(1, train_steps) for key, val in train_accum.items()}

        encoder.eval()
        if args.unfreeze_generator:
            generator.eval()
        if clay_adapter is not None:
            clay_adapter.eval()
        if discriminator is not None:
            discriminator.eval()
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
                    inner_lm_weights,
                    create_mask,
                    masking_module,
                    device,
                    perceptual_loss_fn=perceptual_loss_fn,
                    perceptual_weight=args.perceptual_weight,
                    semantic_loss_fn=semantic_loss_fn,
                    semantic_weight=args.semantic_weight,
                    roi_perceptual_weight=args.roi_perceptual_weight,
                    roi_semantic_weight=args.roi_semantic_weight,
                    roi_crop_size=args.roi_crop_size,
                    zero_hint_midface=False,
                    selfsup_lm_weight=args.selfsup_lm_weight,
                    selfsup_lip_weight=args.selfsup_lip_weight,
                    brow_detail_weight=args.brow_detail_weight,
                    scrunch_weight=args.scrunch_weight,
                    render_grad_weight=args.render_grad_weight,
                    midface_roi_boost=args.midface_roi_boost,
                    cycle_weight=args.cycle_weight,
                    cycle_bank=cycle_bank,
                    anchor_encoder=anchor_encoder,
                    stage1_anchor_weight=args.stage1_anchor_weight,
                    expr_prior_weight=args.expr_prior_weight,
                    expr_dim_weights=spectral_expr_weights,
                    detail_huber_beta=args.detail_huber_beta,
                    laplacian_weight=args.laplacian_weight,
                    laplacian_buffers=laplacian_buffers,
                    contact_weight=args.contact_weight,
                    contact_z_gate_tau=args.contact_z_gate_tau,
                    recon_grad_weight=args.recon_grad_weight,
                    face_scale=face_scale,
                    mask_seed=args.seed * 10000 + val_steps,
                    clay_adapter=clay_adapter,
                    sapiens2_loss_fn=sapiens2_loss_fn,
                    sapiens2_weight=args.sapiens2_weight,
                    sapiens2_roi_weight=args.sapiens2_roi_weight,
                    sapiens2_upper_roi_weight=args.sapiens2_upper_roi_weight,
                    generator_anchor_params=generator_anchor_params,
                    generator_anchor_weight=args.generator_anchor_weight,
                    mp_regressor=mp_regressor,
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
        replay_val_avg: Optional[Dict[str, float]] = None
        if replay_val_loader is not None:
            rep_accum: Dict[str, float] = {}
            rep_steps = 0
            with torch.no_grad():
                for batch in replay_val_loader:
                    _, batch_metrics, _ = compute_batch_losses(
                        args.stage,
                        batch,
                        encoder,
                        gnm,
                        gnm_renderer,
                        generator,
                        landmark_type,
                        landmark_weights,
                        inner_lm_weights,
                        create_mask,
                        masking_module,
                        device,
                        perceptual_loss_fn=perceptual_loss_fn,
                        perceptual_weight=args.perceptual_weight,
                        semantic_loss_fn=semantic_loss_fn,
                        semantic_weight=args.semantic_weight,
                        roi_perceptual_weight=args.roi_perceptual_weight,
                        roi_semantic_weight=args.roi_semantic_weight,
                        roi_crop_size=args.roi_crop_size,
                        zero_hint_midface=False,
                        selfsup_lm_weight=args.selfsup_lm_weight,
                        selfsup_lip_weight=args.selfsup_lip_weight,
                        brow_detail_weight=args.brow_detail_weight,
                        scrunch_weight=args.scrunch_weight,
                        render_grad_weight=args.render_grad_weight,
                        midface_roi_boost=args.midface_roi_boost,
                        cycle_weight=args.cycle_weight,
                        cycle_bank=cycle_bank,
                        anchor_encoder=anchor_encoder,
                        stage1_anchor_weight=args.stage1_anchor_weight,
                        expr_prior_weight=args.expr_prior_weight,
                        expr_dim_weights=spectral_expr_weights,
                        detail_huber_beta=args.detail_huber_beta,
                        laplacian_weight=args.laplacian_weight,
                        laplacian_buffers=laplacian_buffers,
                        contact_weight=args.contact_weight,
                        contact_z_gate_tau=args.contact_z_gate_tau,
                        recon_grad_weight=args.recon_grad_weight,
                        face_scale=face_scale,
                        mask_seed=args.seed * 20000 + rep_steps,
                        clay_adapter=clay_adapter,
                        sapiens2_loss_fn=sapiens2_loss_fn,
                        sapiens2_weight=args.sapiens2_weight,
                        sapiens2_roi_weight=args.sapiens2_roi_weight,
                        sapiens2_upper_roi_weight=args.sapiens2_upper_roi_weight,
                        generator_anchor_params=generator_anchor_params,
                        generator_anchor_weight=args.generator_anchor_weight,
                        mp_regressor=mp_regressor,
                        teacher_encoder=teacher_encoder,
                        flame=flame,
                        flame_renderer=flame_renderer,
                        batch_orth_proj_fn=batch_orth_proj,
                    )
                    for key, val in batch_metrics.items():
                        rep_accum[key] = rep_accum.get(key, 0.0) + val
                    rep_steps += 1
            replay_val_avg = {key: val / max(1, rep_steps) for key, val in rep_accum.items()}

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
            'replay_val_metrics': replay_val_avg,
        }
        if args.unfreeze_generator or args.adapt_generator_epochs > 0:
            ckpt_payload['generator_state_dict'] = generator.state_dict()
        if clay_adapter is not None:
            ckpt_payload['clay_adapter_state_dict'] = clay_adapter.state_dict()
            ckpt_payload['clay_adapter_channels'] = clay_adapter.hidden_channels
        torch.save(ckpt_payload, output_dir / 'latest.pt')
        if val_avg['total'] < best_val_loss:
            best_val_loss = val_avg['total']
            best_epoch_num = epoch
            best_val_snapshot = dict(val_avg)
            best_replay_snapshot = dict(replay_val_avg) if replay_val_avg is not None else None
            torch.save(ckpt_payload, output_dir / 'best.pt')

        record: Dict[str, Any] = {
            'epoch': epoch,
            'backbones_unfrozen': backbones_unfrozen,
            'lr_mult': lr_mult,
            'seconds': time.perf_counter() - epoch_start,
            'train': train_avg,
            'val': val_avg,
        }
        if replay_val_avg is not None:
            record['replay_val'] = replay_val_avg
        with metrics_file.open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        extra = ''
        if args.stage == 'selfsup':
            extra = (
                f' val_lm={val_avg["lm_mse"]:.5f} val_lip={val_avg["lip_detail"]:.5f}'
                f' val_brow={val_avg["brow_detail"]:.5f} val_scr={val_avg["scrunch"]:.5f}'
                f' val_cyc={val_avg["cycle"]:.5f} val_perc={val_avg["perceptual"]:.4f}'
                f' val_sem={val_avg["semantic"]:.4f} val_anc={val_avg["anchor"]:.5f}'
                + (f' val_roip={val_avg["roi_perceptual"]:.4f}' if args.roi_perceptual_weight > 0.0 else '')
                + (f' val_rois={val_avg["roi_semantic"]:.4f}' if args.roi_semantic_weight > 0.0 else '')
                + (f' val_sap2={val_avg["sapiens2"]:.4f}' if args.sapiens2_weight > 0.0 else '')
                + (f' val_roisap2={val_avg["roi_sapiens2"]:.4f}' if args.sapiens2_roi_weight > 0.0 else '')
                + (f' val_upsap2={val_avg["upper_roi_sapiens2"]:.4f}' if args.sapiens2_upper_roi_weight > 0.0 else '')
                + (f' tr_ganD={train_avg.get("gan_d", 0.0):.3f}' if args.gan_weight > 0.0 else '')
                + (f' val_ganc={val_avg["gen_anchor"]:.2e}' if args.generator_anchor_weight > 0.0 else '')
                + (f' val_lap={val_avg["laplacian"]:.2e}' if args.laplacian_weight > 0.0 else '')
                + (f' val_cnt={val_avg["contact"]:.2e}' if args.contact_weight > 0.0 else '')
            )
        else:
            extra = (
                f' val_rl1={val_avg["render_l1"]:.5f} val_lip={val_avg["lip_detail"]:.5f}'
                f' val_brow={val_avg["brow_detail"]:.5f} val_scr={val_avg["scrunch"]:.5f}'
            )
        if replay_val_avg is not None:
            extra += f' replay_recon={replay_val_avg["recon_l1"]:.5f} replay_lm={replay_val_avg["lm_mse"]:.5f}'
        print(
            f'Epoch {epoch}/{args.epochs} (backbones={"on" if backbones_unfrozen else "frozen"}, '
            f'lr_mult={lr_mult:.3f}) train_total={train_avg["total"]:.5f} '
            f'val_total={val_avg["total"]:.5f} val_recon={val_avg["recon_l1"]:.5f}{extra} '
            f'({record["seconds"]:.1f}s)',
            flush=True,
        )

    final_manifest = build_run_manifest(
        run_name=output_dir.name,
        stage=args.stage,
        git_info=config['git'],
        manifest_sha256=manifest_sha256,
        hyperparameters=config,
        parameter_class=parameter_class,
        targets=targets_list,
        dataset_info=dataset_info,
        status='completed',
        best_epoch=best_epoch_num,
        best_val_metrics=best_val_snapshot,
        best_replay_metrics=best_replay_snapshot,
        artifacts=[
            f'{output_dir.name}/best.pt',
            f'{output_dir.name}/latest.pt',
            f'{output_dir.name}/metrics.jsonl',
            f'{output_dir.name}/val_epoch_{args.epochs:04d}.png',
        ],
        known_roots=known_roots,
    )
    write_run_manifest(output_dir, final_manifest)
    ledger_path = append_experiment_run(output_dir.parent, final_manifest)
    print(f'Logged completed run manifest to {ledger_path}', flush=True)


if __name__ == '__main__':
    main()
