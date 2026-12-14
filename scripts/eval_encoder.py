"""Quantitative head-to-head evaluator for GNMEncoder checkpoints vs. baseline SMIRK-FLAME.

Evaluates one or more trained ``GNMEncoder`` checkpoints on a fixed held-out split
(e.g., ``val``) using deterministic sparse-pixel masking and reports:
- Silhouette IoU (GNM render mask vs. FLAME render mask)
- Render L1 and Render Grad L1 (GNM vs. FLAME inside union mask)
- Inner-face 2D landmark NME + per-region NME (brows, nose, eyes, outer/inner lips) vs. MediaPipe
- Face Recon L1, Mouth-ROI Recon L1, PSNR (dB), local 11x11 windowed SSIM
- Blind AlexNet perceptual distance (never used in SMIRK or Stage 2 training) inside shared face mask
- Frozen DINOv2 semantic similarity (note: optimized in Stage 2 semantic runs)
- Paired per-sample deltas (GNM - FLAME) with 95% confidence intervals
- Pure GPU model+renderer latency (ms/img) separate from CPU masking
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.clay_adapter import ClayAdapter
from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, pixels_to_ndc
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.geometry import similarity
from smirk_gnm.losses import (
    DINOv2SemanticLoss,
    EYE_LIP_LOWER_IDS,
    EYE_LIP_UPPER_IDS,
    build_mouth_roi_mask_batch,
    build_uniform_laplacian_edges,
    contact_geometry_loss,
    masked_gradient_l1_loss,
    masked_l1_loss,
    mesh_laplacian_delta_loss,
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


class AlexNetPerceptualMetric(nn.Module):
    """Frozen ImageNet AlexNet multi-layer feature distance (LPIPS-style, blind to SMIRK & Stage 2).

    Neither baseline SMIRK-FLAME (VGG + ArcFace + EmotionNet) nor our Stage 2
    training (VGG16 + DINOv2) optimizes AlexNet features, making this an
    independent perceptual distance metric across the 5 conv-ReLU blocks.
    """

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import AlexNet_Weights, alexnet

        features = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features
        self.slices = nn.ModuleList([
            features[:2].eval(),   # relu1
            features[2:5].eval(),  # relu2
            features[5:8].eval(),  # relu3
            features[8:10].eval(), # relu4
            features[10:12].eval(),# relu5
        ])
        for param in self.parameters():
            param.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-image ``(B,)`` mean channel-normalized AlexNet L2 feature distance inside ``mask``."""
        x = (pred.clamp(0.0, 1.0) - self.mean) / self.std
        y = (target.clamp(0.0, 1.0) - self.mean) / self.std
        total = pred.new_zeros((pred.shape[0],))
        for block in self.slices:
            x = block(x)
            y = block(y)
            x_norm = F.normalize(x, p=2, dim=1, eps=1e-8)
            y_norm = F.normalize(y, p=2, dim=1, eps=1e-8)
            diff_sq = (x_norm - y_norm).square().sum(dim=1, keepdim=True)
            m = F.interpolate(mask, size=diff_sq.shape[-2:], mode='bilinear', align_corners=False)
            denom = m.flatten(1).sum(dim=1).clamp_min(1e-6)
            total = total + (diff_sq * m).flatten(1).sum(dim=1) / denom
        return total / float(len(self.slices))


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
    parser.add_argument('--no-alexnet', action='store_true', help='Skip blind AlexNet perceptual distance metric')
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


def compute_per_sample_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image PSNR (dB) on ``(B, 3, H, W)`` tensors in ``[0, 1]``."""
    mse = (pred - target).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def compute_per_sample_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute per-image local windowed SSIM over ``window_size x window_size`` neighborhoods."""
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
    return ssim_map.mean(dim=(1, 2, 3))


def compute_per_sample_masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute per-image masked L1 error on ``(B, C, H, W)`` tensors."""
    channels = pred.shape[1]
    diff = (pred - target).abs() * mask
    denom = (mask.flatten(1).sum(dim=1) * channels).clamp_min(1e-6)
    return diff.flatten(1).sum(dim=1) / denom


def compute_per_sample_region_nmes(pred_ndc: torch.Tensor, target_ndc: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Compute per-image inter-ocular NME overall (17..67) and per facial region."""
    iod = (target_ndc[:, 36] - target_ndc[:, 45]).norm(dim=-1).clamp_min(1e-4)
    dists = (pred_ndc - target_ndc).norm(dim=-1)
    out: Dict[str, torch.Tensor] = {'inner': dists[:, 17:68].mean(dim=-1) / iod}
    for name, slc in LANDMARK_REGIONS:
        out[name] = dists[:, slc].mean(dim=-1) / iod
    return out


def compute_silhouette_iou(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    """Compute mean per-image binary silhouette IoU for ``(B, 1, H, W)`` masks."""
    a = mask_a > 0.5
    b = mask_b > 0.5
    inter = (a & b).flatten(1).sum(dim=1).float()
    union = (a | b).flatten(1).sum(dim=1).float().clamp_min(1.0)
    return float((inter / union).mean().item())


def summarize_paired_deltas(
    candidate_vals: Sequence[float],
    baseline_vals: Sequence[float],
) -> Dict[str, Any]:
    """Compute mean paired difference ``(candidate - baseline)`` and 95% confidence interval."""
    n = len(candidate_vals)
    if n == 0 or n != len(baseline_vals):
        raise ValueError(f'Mismatched paired sample lengths: {len(candidate_vals)} vs {len(baseline_vals)}')
    diffs = [float(c) - float(b) for c, b in zip(candidate_vals, baseline_vals)]
    mean_diff = sum(diffs) / n
    if n < 2:
        ci95 = 0.0
    else:
        var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
        ci95 = 1.96 * math.sqrt(var / n)
    return {
        'mean_diff': mean_diff,
        'ci95_half': ci95,
        'includes_zero': abs(mean_diff) <= ci95,
    }


def format_markdown_table(rows: List[Dict[str, Any]]) -> str:
    """Render main evaluation metrics as a clean Markdown comparison table."""
    header = (
        '| Model | Sil. IoU | Render L1 | Render Grad L1 | Inner NME* | '
        'Face L1 | Mouth L1 | PSNR (dB) | SSIM (11x11) | AlexNet Dist (blind) | DINOv2 Sim* | GPU ms/img |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        iou_str = f"{row['silhouette_iou']:.4f}" if row['silhouette_iou'] is not None else '1.0000 (ref)'
        rl1_str = f"{row['render_l1']:.5f}" if row['render_l1'] is not None else '0.00000 (ref)'
        rg1_str = f"{row['render_grad_l1']:.5f}" if row.get('render_grad_l1') is not None else '0.00000 (ref)'
        alex_str = f"{row['alexnet_dist']:.4f}" if row.get('alexnet_dist') is not None else 'n/a'
        dino_str = f"{row['dinov2_sim']:.4f}" if row.get('dinov2_sim') is not None else 'n/a'
        lines.append(
            f"| {row['label']} | {iou_str} | {rl1_str} | {rg1_str} | {row['inner_nme_mp']:.4f} | "
            f"{row['recon_face_l1']:.5f} | {row['recon_mouth_l1']:.5f} | "
            f"{row['psnr_db']:.2f} | {row['ssim']:.4f} | {alex_str} | {dino_str} | {row['gpu_latency_ms']:.2f} |"
        )
    return '\n'.join(lines)


def format_paired_delta_table(rows: List[Dict[str, Any]]) -> str:
    """Render paired (GNM - SMIRK-FLAME) 95% confidence intervals to separate real gaps from ties."""
    header = (
        '| Model | ΔPSNR (dB) | ΔSSIM (11x11) | ΔFace L1 | ΔMouth L1 | ΔAlexNet Dist (blind) |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]

    def _fmt(entry: Dict[str, Any] | None, decimals: int) -> str:
        if entry is None:
            return 'n/a'
        tag = ' (tie)' if entry['includes_zero'] else ''
        return f"{entry['mean_diff']:+.{decimals}f} ± {entry['ci95_half']:.{decimals}f}{tag}"

    for row in rows:
        deltas = row.get('paired_delta_vs_flame')
        if not deltas:
            continue
        lines.append(
            f"| {row['label']} | {_fmt(deltas.get('psnr_db'), 3)} | "
            f"{_fmt(deltas.get('ssim'), 4)} | {_fmt(deltas.get('recon_face_l1'), 5)} | "
            f"{_fmt(deltas.get('recon_mouth_l1'), 5)} | {_fmt(deltas.get('alexnet_dist'), 4)} |"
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


@torch.no_grad()
def compute_canonical_contact_stats(
    expr_lm3d: torch.Tensor,
    neutral_lm3d: torch.Tensor,
    scale: float,
    z_gate_tau: float = 0.03,
) -> Dict[str, float]:
    """Compute ground-truth-free canonical 3D eyelid/lip contact loss, closed lip |dZ|/s, and penetration."""
    dy = (expr_lm3d[:, EYE_LIP_UPPER_IDS, 1] - expr_lm3d[:, EYE_LIP_LOWER_IDS, 1]) / float(scale)
    dz = (expr_lm3d[:, EYE_LIP_UPPER_IDS, 2] - expr_lm3d[:, EYE_LIP_LOWER_IDS, 2]) / float(scale)
    dz_neut = (neutral_lm3d[:, EYE_LIP_UPPER_IDS, 2] - neutral_lm3d[:, EYE_LIP_LOWER_IDS, 2]) / float(scale)
    pen = F.relu(-dy)
    close_gate = torch.exp(-F.relu(dy) / float(z_gate_tau))
    # Inner-lip pairs are indices 4..6 inside EYE_LIP_{UPPER,LOWER}_IDS (61-67, 62-66, 63-65).
    lip_z_shear = (close_gate[:, 4:] * (dz[:, 4:] - dz_neut[:, 4:]).abs()).mean()
    contact = contact_geometry_loss(expr_lm3d, neutral_lm3d, scale=scale, z_gate_tau=z_gate_tau)
    return {
        'contact_loss_e6': float(contact.item()) * 1e6,
        'lip_z_shear_e3': float(lip_z_shear.item()) * 1e3,
        'penetration_e3': float(pen.mean().item()) * 1e3,
    }


@torch.no_grad()
def compute_procrustes_3d_parity_mm(
    gnm_face_verts: torch.Tensor,
    gnm_lm3d: torch.Tensor,
    flame_verts: torch.Tensor,
    flame_lm3d: torch.Tensor,
) -> Dict[str, float]:
    """Compute Procrustes-aligned GNM front-face -> FLAME 3D surface and inner-landmark parity (mm)."""
    bsz = gnm_face_verts.shape[0]
    mean_dists: List[float] = []
    p95_dists: List[float] = []
    lm_dists: List[float] = []
    for idx in range(bsz):
        src_lm = gnm_lm3d[idx, 17:68].detach().cpu().numpy()
        tgt_lm = flame_lm3d[idx, 17:68].detach().cpu().numpy()
        scale, rot_np, trans_np = similarity(src_lm, tgt_lm, scaling=True)
        rot = torch.as_tensor(rot_np, dtype=gnm_face_verts.dtype, device=gnm_face_verts.device)
        trans = torch.as_tensor(trans_np, dtype=gnm_face_verts.dtype, device=gnm_face_verts.device)

        aligned_verts = float(scale) * (gnm_face_verts[idx] @ rot.T) + trans
        aligned_lm = float(scale) * (gnm_lm3d[idx, 17:68] @ rot.T) + trans

        # One-way GNM front-face -> FLAME nearest-vertex distance in mm (FLAME units are meters).
        # Avoid cdist's matrix-multiply shortcut so near-zero distances don't lose float32 precision.
        d_mat = torch.cdist(aligned_verts, flame_verts[idx], compute_mode='donot_use_mm_for_euclid_dist')
        min_d_mm = d_mat.amin(dim=-1) * 1000.0
        mean_dists.append(float(min_d_mm.mean().item()))
        p95_dists.append(float(torch.quantile(min_d_mm, 0.95).item()))
        lm_err_mm = (aligned_lm - flame_lm3d[idx, 17:68]).norm(dim=-1).mean().item() * 1000.0
        lm_dists.append(float(lm_err_mm))
    return {
        'mesh_to_flame_mean_mm': sum(mean_dists) / max(1, bsz),
        'mesh_to_flame_p95_mm': sum(p95_dists) / max(1, bsz),
        'lm3d_to_flame_mm': sum(lm_dists) / max(1, bsz),
    }


def format_mesh_3d_table(rows: List[Dict[str, Any]]) -> str:
    """Render 3D mesh parity vs. FLAME (mm) and intrinsic ground-truth-free 3D mesh quality."""
    header = (
        '| Model | Mesh→FLAME Mean (mm) | Mesh→FLAME P95 (mm) | 3D Inner LM vs FLAME (mm) | '
        'Contact Loss (×1e-6) | Closed Lip |ΔZ|/s (×1e-3) | Pen. (×1e-3) | Mesh Lap. (×1e-6) |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        m3d = row.get('mesh_3d') or {}
        m_mean = f"{m3d['mesh_to_flame_mean_mm']:.2f}" if m3d.get('mesh_to_flame_mean_mm') is not None else '0.00 (ref)'
        m_p95 = f"{m3d['mesh_to_flame_p95_mm']:.2f}" if m3d.get('mesh_to_flame_p95_mm') is not None else '0.00 (ref)'
        lm_mm = f"{m3d['lm3d_to_flame_mm']:.2f}" if m3d.get('lm3d_to_flame_mm') is not None else '0.00 (ref)'
        cnt = f"{m3d['contact_loss_e6']:.2f}" if m3d.get('contact_loss_e6') is not None else 'n/a'
        z_sh = f"{m3d['lip_z_shear_e3']:.2f}" if m3d.get('lip_z_shear_e3') is not None else 'n/a'
        pen = f"{m3d['penetration_e3']:.2f}" if m3d.get('penetration_e3') is not None else 'n/a'
        lap = f"{m3d['mesh_laplacian_e6']:.2f}" if m3d.get('mesh_laplacian_e6') is not None else 'n/a'
        lines.append(
            f"| {row['label']} | {m_mean} | {m_p95} | {lm_mm} | {cnt} | {z_sh} | {pen} | {lap} |"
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
    neutral_face = gnm.template_vertex_positions.detach()[gnm_renderer.vertex_ids]
    face_scale = float((neutral_face.amax(dim=0) - neutral_face.amin(dim=0))[:2].max().item())
    lap_src, lap_dst, lap_inv_deg = build_uniform_laplacian_edges(
        gnm_renderer.faces, num_vertices=int(gnm_renderer.vertex_ids.numel())
    )
    semantic_loss_fn = None if args.no_dinov2 else DINOv2SemanticLoss().to(device).eval()
    alexnet_metric_fn = None if args.no_alexnet else AlexNetPerceptualMetric().to(device).eval()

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

    # Cache FLAME reference renders, masks, and per-sample baseline metrics first.
    flame_cache: List[Dict[str, torch.Tensor]] = []
    flame_samples: Dict[str, List[float]] = {
        'recon_face_l1': [], 'recon_mouth_l1': [], 'psnr_db': [], 'ssim': [], 'alexnet_dist': [],
    }
    flame_dinov2_sum = 0.0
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

            reg_nmes = compute_per_sample_region_nmes(flame_lm_ndc, mp_ndc)
            for key, vec in reg_nmes.items():
                flame_nme_accum[key] += float(vec.sum().item())
            flame_samples['recon_face_l1'].extend(compute_per_sample_masked_l1(flame_recon, images, flame_mask).cpu().tolist())
            flame_samples['recon_mouth_l1'].extend(compute_per_sample_masked_l1(flame_recon, images, mouth_mask).cpu().tolist())
            flame_samples['psnr_db'].extend(compute_per_sample_psnr(flame_recon, images).cpu().tolist())
            flame_samples['ssim'].extend(compute_per_sample_ssim(flame_recon, images).cpu().tolist())
            if alexnet_metric_fn is not None:
                flame_samples['alexnet_dist'].extend(alexnet_metric_fn(flame_recon, images, flame_mask).cpu().tolist())
            if semantic_loss_fn is not None:
                flame_dinov2_sum += (1.0 - float(semantic_loss_fn(flame_recon, images, flame_mask).item())) * bsz
            flame_cache.append({
                'render': flame_render.cpu(),
                'mask': flame_mask.cpu(),
                'vertices': flame_out['vertices'].cpu(),
                'landmarks_3d': flame_out['landmarks_fan_3d'].cpu(),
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
        'recon_face_l1': sum(flame_samples['recon_face_l1']) / n_eval,
        'recon_mouth_l1': sum(flame_samples['recon_mouth_l1']) / n_eval,
        'psnr_db': sum(flame_samples['psnr_db']) / n_eval,
        'ssim': sum(flame_samples['ssim']) / n_eval,
        'alexnet_dist': (sum(flame_samples['alexnet_dist']) / n_eval) if alexnet_metric_fn is not None else None,
        'dinov2_sim': (flame_dinov2_sum / n_eval) if semantic_loss_fn is not None else None,
        'mesh_3d': {
            'mesh_to_flame_mean_mm': None,
            'mesh_to_flame_p95_mm': None,
            'lm3d_to_flame_mm': None,
            'contact_loss_e6': None,
            'lip_z_shear_e3': None,
            'penetration_e3': None,
            'mesh_laplacian_e6': None,
        },
        'gpu_latency_ms': (flame_gpu_time / max(1, total_timed)) * 1000.0,
    }]

    for ckpt_path in args.checkpoints:
        ckpt_resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(ckpt_resolved)
        restrict_facial_dims = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_facial_dims).to(device).eval()
        encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)
        has_custom_generator = 'generator_state_dict' in ckpt
        if has_custom_generator:
            cand_generator = copy.deepcopy(generator).to(device).eval()
            cand_generator.load_state_dict(ckpt['generator_state_dict'], strict=True)
            print(f'Loaded fine-tuned SmirkGenerator weights from {ckpt_resolved}', flush=True)
        else:
            cand_generator = generator
        has_clay_adapter = 'clay_adapter_state_dict' in ckpt
        cand_clay_adapter: Optional[ClayAdapter] = None
        if has_clay_adapter:
            ch = int(ckpt.get('clay_adapter_channels', 32))
            cand_clay_adapter = ClayAdapter(hidden_channels=ch).to(device).eval()
            cand_clay_adapter.load_state_dict(ckpt['clay_adapter_state_dict'], strict=True)
            print(f'Loaded ClayAdapter (ch={ch}) from {ckpt_resolved}', flush=True)

        accum = {
            'iou': 0.0,
            'render_l1': 0.0,
            'render_grad_l1': 0.0,
            'dinov2_sim': 0.0,
            'mesh_to_flame_mean_mm': 0.0,
            'mesh_to_flame_p95_mm': 0.0,
            'lm3d_to_flame_mm': 0.0,
            'contact_loss_e6': 0.0,
            'lip_z_shear_e3': 0.0,
            'penetration_e3': 0.0,
            'mesh_laplacian_e6': 0.0,
        }
        cand_samples: Dict[str, List[float]] = {
            'recon_face_l1': [], 'recon_mouth_l1': [], 'psnr_db': [], 'ssim': [], 'alexnet_dist': [],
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
                gen_clay = cand_clay_adapter(gnm_render) if cand_clay_adapter is not None else gnm_render
                gnm_recon = cand_generator(torch.cat([gen_clay, masked_input], dim=1))

                gnm_mask = (gnm_render.abs().sum(dim=1, keepdim=True) > 0).float()
                ref_render = flame_cache[step]['render'].to(device)
                ref_mask = flame_cache[step]['mask'].to(device)
                mouth_mask = build_mouth_roi_mask_batch(mp_ndc) * gnm_mask
                union_mask = ((gnm_mask > 0) | (ref_mask > 0)).float()

                reg_nmes = compute_per_sample_region_nmes(gnm_lm_ndc, mp_ndc)
                for key, vec in reg_nmes.items():
                    nme_accum[key] += float(vec.sum().item())
                accum['iou'] += compute_silhouette_iou(gnm_mask, ref_mask) * bsz
                accum['render_l1'] += float(masked_l1_loss(gnm_render, ref_render, union_mask).item()) * bsz
                accum['render_grad_l1'] += float(masked_gradient_l1_loss(gnm_render, ref_render, union_mask).item()) * bsz
                cand_samples['recon_face_l1'].extend(compute_per_sample_masked_l1(gnm_recon, images, gnm_mask).cpu().tolist())
                cand_samples['recon_mouth_l1'].extend(compute_per_sample_masked_l1(gnm_recon, images, mouth_mask).cpu().tolist())
                cand_samples['psnr_db'].extend(compute_per_sample_psnr(gnm_recon, images).cpu().tolist())
                cand_samples['ssim'].extend(compute_per_sample_ssim(gnm_recon, images).cpu().tolist())
                if alexnet_metric_fn is not None:
                    # Use shared ref_mask so FLAME and GNM are compared on identical spatial support.
                    cand_samples['alexnet_dist'].extend(alexnet_metric_fn(gnm_recon, images, ref_mask).cpu().tolist())
                if semantic_loss_fn is not None:
                    accum['dinov2_sim'] += (1.0 - float(semantic_loss_fn(gnm_recon, images, gnm_mask).item())) * bsz

                # 3D mesh parity vs. FLAME (Procrustes-aligned mm) + intrinsic canonical 3D quality.
                ref_verts = flame_cache[step]['vertices'].to(device)
                ref_lm3d = flame_cache[step]['landmarks_3d'].to(device)
                parity_3d = compute_procrustes_3d_parity_mm(
                    verts[:, gnm_renderer.vertex_ids], lm_3d, ref_verts, ref_lm3d
                )
                for k, v in parity_3d.items():
                    accum[k] += v * bsz

                zero_rot = torch.zeros_like(params['rotations'])
                zero_trans = torch.zeros_like(params['translation'])
                verts_expr_canon, lm_expr_canon = gnm.vertices_and_landmarks(
                    landmark_type,
                    identity=params['identity'],
                    expression=params['expression'],
                    rotations=zero_rot,
                    translation=zero_trans,
                )
                verts_neut_canon, lm_neut_canon = gnm.vertices_and_landmarks(
                    landmark_type,
                    identity=params['identity'],
                    expression=torch.zeros_like(params['expression']),
                    rotations=zero_rot,
                    translation=zero_trans,
                )
                c_stats = compute_canonical_contact_stats(lm_expr_canon, lm_neut_canon, scale=face_scale)
                for k, v in c_stats.items():
                    accum[k] += v * bsz
                delta_v = (verts_expr_canon - verts_neut_canon)[:, gnm_renderer.vertex_ids]
                lap_val = float(
                    mesh_laplacian_delta_loss(delta_v, lap_src, lap_dst, lap_inv_deg, scale=face_scale).item()
                ) * 1e6
                accum['mesh_laplacian_e6'] += lap_val * bsz

        paired_deltas: Dict[str, Any] = {
            metric_key: summarize_paired_deltas(cand_samples[metric_key], flame_samples[metric_key])
            for metric_key in ('psnr_db', 'ssim', 'recon_face_l1', 'recon_mouth_l1')
        }
        if alexnet_metric_fn is not None:
            paired_deltas['alexnet_dist'] = summarize_paired_deltas(
                cand_samples['alexnet_dist'], flame_samples['alexnet_dist']
            )

        label = ckpt_resolved.parent.name if ckpt_resolved.name in {'best.pt', 'latest.pt'} else ckpt_resolved.stem
        results.append({
            'label': label,
            'checkpoint': str(ckpt_resolved),
            'epoch': ckpt.get('epoch'),
            'stage': ckpt.get('stage'),
            'has_custom_generator': has_custom_generator,
            'has_clay_adapter': has_clay_adapter,
            'silhouette_iou': accum['iou'] / n_eval,
            'render_l1': accum['render_l1'] / n_eval,
            'render_grad_l1': accum['render_grad_l1'] / n_eval,
            'inner_nme_mp': nme_accum['inner'] / n_eval,
            'region_nme_mp': {name: nme_accum[name] / n_eval for name, _ in LANDMARK_REGIONS},
            'recon_face_l1': sum(cand_samples['recon_face_l1']) / n_eval,
            'recon_mouth_l1': sum(cand_samples['recon_mouth_l1']) / n_eval,
            'psnr_db': sum(cand_samples['psnr_db']) / n_eval,
            'ssim': sum(cand_samples['ssim']) / n_eval,
            'alexnet_dist': (sum(cand_samples['alexnet_dist']) / n_eval) if alexnet_metric_fn is not None else None,
            'dinov2_sim': (accum['dinov2_sim'] / n_eval) if semantic_loss_fn is not None else None,
            'mesh_3d': {
                'mesh_to_flame_mean_mm': accum['mesh_to_flame_mean_mm'] / n_eval,
                'mesh_to_flame_p95_mm': accum['mesh_to_flame_p95_mm'] / n_eval,
                'lm3d_to_flame_mm': accum['lm3d_to_flame_mm'] / n_eval,
                'contact_loss_e6': accum['contact_loss_e6'] / n_eval,
                'lip_z_shear_e3': accum['lip_z_shear_e3'] / n_eval,
                'penetration_e3': accum['penetration_e3'] / n_eval,
                'mesh_laplacian_e6': accum['mesh_laplacian_e6'] / n_eval,
            },
            'paired_delta_vs_flame': paired_deltas,
            'gpu_latency_ms': (gnm_gpu_time / max(1, timed_imgs)) * 1000.0,
        })

    print('\n' + format_markdown_table(results) + '\n', flush=True)
    print('* Note: Inner NME (MediaPipe) and DINOv2 Sim are optimized during Stage 2 training; AlexNet Dist is blind.\n', flush=True)
    print(f'Paired Δ vs. SMIRK-FLAME (mean ± 95% CI, N={n_eval}):\n' + format_paired_delta_table(results) + '\n', flush=True)
    print('Per-Region MediaPipe NME Breakdown:\n' + format_region_nme_table(results) + '\n', flush=True)
    print('3D Mesh Parity vs. FLAME (mm) & Intrinsic Canonical 3D Quality:\n' + format_mesh_3d_table(results) + '\n', flush=True)
    print('* Note: Mesh→FLAME (mm) measures 3D geometric parity to the FLAME baseline (not GT 3D scans); Contact/Lip |ΔZ|/Pen./Lap. are ground-truth-free intrinsic 3D mesh quality metrics.\n', flush=True)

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
