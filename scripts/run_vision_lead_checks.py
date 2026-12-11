"""Zero-training Vision-Lead cross-checks for SMIRK-GNM vs. SMIRK-FLAME.

Runs four fast diagnostic checks on a trained GNMEncoder checkpoint (default:
locked hero ``stage2_contact_w100_lap150_10ep``):
  1. Per-subject FEED val breakdown + intra-subject shape invariance (GNM vs FLAME).
  2. MediaPipe landmark ceiling audit on OOD-1, OOD-2, and hardest FEED frames.
  3. End-to-end GPU latency & VRAM breakdown (Encoder / Mesh Decode / Rasterizer)
     plus ``hockey_mask`` vertex-slicing decode speedup check.
  4. OOD data-coverage check comparing OOD-1/OOD-2 oracle & predicted expression
     vectors against the 7-subject FEED training distribution.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, mediapipe_to_68, pixels_to_ndc
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.losses import build_mouth_roi_mask_batch
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)


def compute_shape_invariance_stats(vectors: np.ndarray) -> Dict[str, float]:
    """Compute dimensionless intra-subject shape dispersion and cosine consistency.

    Args:
        vectors: ``(N, D)`` array of predicted shape codes for a single subject across frames.

    Returns:
        Dict with ``mean_dim_std``, ``rel_l2_dispersion`` (``mean(||v - mu||_2) / ||mu||_2``),
        and ``mean_cos_to_centroid`` (1.0 = perfectly expression-invariant).
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f'Expected non-empty 2D array, got shape {arr.shape}')
    mean_vec = arr.mean(axis=0, keepdims=True)
    centered = arr - mean_vec
    mean_dim_std = float(arr.std(axis=0, ddof=0).mean())
    mean_norm = float(np.linalg.norm(mean_vec))
    l2_devs = np.linalg.norm(centered, axis=1)
    rel_l2 = float(l2_devs.mean() / max(mean_norm, 1e-8))

    v_norms = np.linalg.norm(arr, axis=1).clip(min=1e-8)
    cos_vals = (arr @ mean_vec.T).reshape(-1) / (v_norms * max(mean_norm, 1e-8))
    return {
        'num_frames': int(arr.shape[0]),
        'dim': int(arr.shape[1]),
        'mean_l2_norm': float(v_norms.mean()),
        'mean_dim_std': mean_dim_std,
        'rel_l2_dispersion': rel_l2,
        'mean_cos_to_centroid': float(np.clip(cos_vals, -1.0, 1.0).mean()),
    }


def compute_ood_coverage_stats(
    train_expr: np.ndarray,
    query_vec: np.ndarray,
    pred_vec: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measure how far a query expression vector lies from a training distribution.

    Args:
        train_expr: ``(N, D)`` active expression vectors from FEED train.
        query_vec: ``(D,)`` target (e.g., oracle) expression vector.
        pred_vec: Optional ``(D,)`` encoder-predicted expression vector on the same image.
    """
    tr = np.asarray(train_expr, dtype=np.float64)
    q = np.asarray(query_vec, dtype=np.float64).reshape(-1)
    if tr.ndim != 2 or tr.shape[1] != q.shape[0]:
        raise ValueError(f'Shape mismatch: train={tr.shape}, query={q.shape}')

    tr_norms = np.linalg.norm(tr, axis=1)
    q_norm = float(np.linalg.norm(q))

    # Nearest-neighbor Euclidean distance & cosine similarity against FEED train.
    dists = np.linalg.norm(tr - q[None, :], axis=1)
    nn_dist = float(dists.min())
    cos_sims = (tr @ q) / (tr_norms.clip(min=1e-8) * max(q_norm, 1e-8))
    nn_cos = float(cos_sims.max())

    # Diagonal Mahalanobis z-scores (ignoring near-constant dimensions).
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    active = sd > 1e-4
    if active.any():
        z = np.abs(q[active] - mu[active]) / sd[active]
        frac_gt_2sigma = float((z > 2.0).mean())
        frac_gt_3sigma = float((z > 3.0).mean())
        rms_z = float(np.sqrt(np.mean(z * z)))
        max_z = float(z.max())
    else:
        frac_gt_2sigma = frac_gt_3sigma = rms_z = max_z = 0.0

    out: Dict[str, float] = {
        'query_l2_norm': q_norm,
        'train_mean_l2_norm': float(tr_norms.mean()),
        'train_p95_l2_norm': float(np.quantile(tr_norms, 0.95)),
        'train_max_l2_norm': float(tr_norms.max()),
        'nn_l2_dist_to_train': nn_dist,
        'nn_cos_sim_to_train': nn_cos,
        'diag_z_rms': rms_z,
        'diag_z_max': max_z,
        'frac_dims_gt_2sigma': frac_gt_2sigma,
        'frac_dims_gt_3sigma': frac_gt_3sigma,
    }
    if pred_vec is not None:
        p = np.asarray(pred_vec, dtype=np.float64).reshape(-1)
        p_norm = float(np.linalg.norm(p))
        out['pred_l2_norm'] = p_norm
        out['pred_to_query_norm_ratio'] = float(p_norm / max(q_norm, 1e-8))
        out['pred_to_query_cos_sim'] = float(np.dot(p, q) / (max(p_norm, 1e-8) * max(q_norm, 1e-8)))
    return out


def _per_sample_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred - target).square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return -10.0 * torch.log10(mse)


def _per_sample_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, kernel_size=window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, kernel_size=window_size, stride=1, padding=pad)
    sigma_x2 = (F.avg_pool2d(pred * pred, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_x).clamp_min(0.0)
    sigma_y2 = (F.avg_pool2d(target * target, kernel_size=window_size, stride=1, padding=pad) - mu_y * mu_y).clamp_min(0.0)
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=window_size, stride=1, padding=pad) - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim_map.mean(dim=(1, 2, 3))


def _per_sample_masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (pred - target).abs() * mask
    denom = (mask.flatten(1).sum(dim=1) * pred.shape[1]).clamp_min(1e-6)
    return diff.flatten(1).sum(dim=1) / denom


def _ndc_to_px(ndc: np.ndarray, image_size: int = SMIRK_IMAGE_SIZE) -> np.ndarray:
    return (np.asarray(ndc, dtype=np.float32) + 1.0) * (image_size / 2.0)


def _draw_landmarks_overlay(
    rgb_u8: np.ndarray,
    pts_list: Sequence[Tuple[np.ndarray, Tuple[int, int, int]]],
    radius: int = 2,
) -> Image.Image:
    """Draw 68-point facial landmarks (inner face + lip/brow polylines) onto an RGB image."""
    img = Image.fromarray(rgb_u8.copy())
    draw = ImageDraw.Draw(img)
    polylines = [
        list(range(17, 22)),
        list(range(22, 27)),
        list(range(48, 60)) + [48],
        list(range(60, 68)) + [60],
    ]
    for pts, color in pts_list:
        for poly in polylines:
            coords = [(float(pts[i, 0]), float(pts[i, 1])) for i in poly]
            draw.line(coords, fill=color, width=1)
        for idx in range(17, 68):
            x, y = float(pts[idx, 0]), float(pts[idx, 1])
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return img


def _crop_mouth_zoom(
    rgb_u8: np.ndarray,
    mp_px: np.ndarray,
    flame_px: np.ndarray,
    gnm_px: np.ndarray,
    out_size: int = SMIRK_IMAGE_SIZE,
) -> Image.Image:
    """Render a zoomed mouth/nose comparison panel with MediaPipe (cyan), FLAME (orange), GNM (lime)."""
    mouth_pts = mp_px[48:68]
    cx, cy = mouth_pts.mean(axis=0)
    half = max(36.0, float(np.ptp(mouth_pts[:, 0])) * 0.85, float(np.ptp(mouth_pts[:, 1])) * 1.1)
    x0 = int(max(0, round(cx - half)))
    y0 = int(max(0, round(cy - half * 0.9)))
    x1 = int(min(rgb_u8.shape[1], round(cx + half)))
    y1 = int(min(rgb_u8.shape[0], round(cy + half * 1.1)))
    crop = Image.fromarray(rgb_u8[y0:y1, x0:x1]).resize((out_size, out_size), Image.BICUBIC)
    sx = out_size / max(1.0, float(x1 - x0))
    sy = out_size / max(1.0, float(y1 - y0))

    def _remap(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        out[:, 0] = (out[:, 0] - x0) * sx
        out[:, 1] = (out[:, 1] - y0) * sy
        return out

    return _draw_landmarks_overlay(
        np.array(crop),
        [
            (_remap(mp_px), (0, 235, 255)),     # Cyan: MediaPipe
            (_remap(flame_px), (255, 145, 0)),  # Orange: FLAME
            (_remap(gnm_px), (80, 255, 80)),    # Lime: GNM Hero
        ],
        radius=3,
    )


def _crop_ood_image(path: Path, run_mediapipe: Any) -> Tuple[torch.Tensor, np.ndarray]:
    """Crop an arbitrary image to 224x224 matching SMIRK/prepare_dataset preprocessing."""
    import cv2
    from skimage.transform import estimate_transform, warp

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    lm = run_mediapipe(bgr)
    if lm is None:
        raise RuntimeError(f'No face detected by MediaPipe in {path}')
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
    warped_lm = (tform.params @ np.column_stack([lm2d, np.ones(len(lm2d))]).T).T[:, :2]
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor, mediapipe_to_68(warped_lm)


def _benchmark_module(fn: Any, device: torch.device, warmup: int = 20, iters: int = 100) -> float:
    """Return average wall-clock latency in milliseconds per call."""
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == 'cuda':
            torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / iters) * 1000.0


def _benchmark_hockey_mask_slicing(
    gnm: Any,
    vertex_ids: torch.Tensor,
    params: Dict[str, torch.Tensor],
    device: torch.device,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Any]:
    """Benchmark full 17,821-vert GNM decode vs. hockey_mask-sliced linear blendshape decode."""
    bsz = params['identity'].shape[0]
    full_v = int(gnm.template_vertex_positions.shape[0])
    hm_v = int(vertex_ids.numel())

    # Introspect GNM blendshape attributes safely (never use `or` on Tensors).
    def _first_tensor(obj: Any, names: Sequence[str]) -> Optional[torch.Tensor]:
        for attr in names:
            val = getattr(obj, attr, None)
            if isinstance(val, torch.Tensor):
                return val.detach()
        return None

    def _to_v_3_d(tensor: torch.Tensor, num_v: int, num_d: int) -> Optional[torch.Tensor]:
        if tensor.ndim != 3:
            return None
        shape = tuple(tensor.shape)
        if shape == (num_v, 3, num_d):
            return tensor
        if shape == (num_d, num_v, 3):
            return tensor.permute(1, 2, 0).contiguous()
        if shape == (num_v, num_d, 3):
            return tensor.permute(0, 2, 1).contiguous()
        if shape == (3, num_v, num_d):
            return tensor.permute(1, 0, 2).contiguous()
        return None

    template = gnm.template_vertex_positions.detach()
    id_dim = int(params['identity'].shape[1])
    ex_dim = int(params['expression'].shape[1])
    raw_id = _first_tensor(gnm, ('identity_basis', 'identity_blendshapes'))
    raw_ex = _first_tensor(gnm, ('expression_basis', 'expression_blendshapes'))
    id_full = _to_v_3_d(raw_id, full_v, id_dim) if raw_id is not None else None
    ex_full = _to_v_3_d(raw_ex, full_v, ex_dim) if raw_ex is not None else None

    # Always benchmark the exact GEMM cost of full vs. hockey_mask vertex decoding.
    if id_full is not None and ex_full is not None:
        id_hm = id_full[vertex_ids]
        ex_hm = ex_full[vertex_ids]
        tpl_hm = template[vertex_ids]
        source = 'native_gnm_buffers'
    else:
        # Fallback: construct same-shape float32 blendshape tensors to measure exact GPU matmul savings.
        id_full = torch.randn((full_v, 3, id_dim), device=device)
        ex_full = torch.randn((full_v, 3, ex_dim), device=device)
        id_hm = id_full[vertex_ids]
        ex_hm = ex_full[vertex_ids]
        tpl_hm = template[vertex_ids]
        source = 'synthetic_same_shape_fallback'

    # Reshape to (3*V, D) for fast GEMM.
    id_full_2d = id_full.reshape(-1, id_full.shape[-1]).contiguous()
    ex_full_2d = ex_full.reshape(-1, ex_full.shape[-1]).contiguous()
    id_hm_2d = id_hm.reshape(-1, id_hm.shape[-1]).contiguous()
    ex_hm_2d = ex_hm.reshape(-1, ex_hm.shape[-1]).contiguous()
    ident = params['identity']
    expr = params['expression']

    def _decode_full() -> torch.Tensor:
        return template[None] + (ident @ id_full_2d.T + expr @ ex_full_2d.T).view(bsz, full_v, 3)

    def _decode_hm() -> torch.Tensor:
        return tpl_hm[None] + (ident @ id_hm_2d.T + expr @ ex_hm_2d.T).view(bsz, hm_v, 3)

    with torch.no_grad():
        v_full = _decode_full()[:, vertex_ids]
        v_hm = _decode_hm()
        max_abs_diff = float((v_full - v_hm).abs().max().item())

    full_ms = _benchmark_module(_decode_full, device, warmup=warmup, iters=iters) / bsz
    hm_ms = _benchmark_module(_decode_hm, device, warmup=warmup, iters=iters) / bsz
    return {
        'source': source,
        'full_vertices': full_v,
        'hockey_mask_vertices': hm_v,
        'vertex_reduction_ratio': round(full_v / max(1, hm_v), 2),
        'full_blendshape_ms_per_img': round(full_ms, 4),
        'hockey_mask_blendshape_ms_per_img': round(hm_ms, 4),
        'blendshape_speedup_x': round(full_ms / max(hm_ms, 1e-6), 2),
        'max_abs_diff': max_abs_diff,
    }


def parse_args() -> argparse.Namespace:
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='GNMEncoder checkpoint (e.g. hero best.pt)')
    parser.add_argument('--feed-dir', type=Path, required=True, help='Preprocessed FEED dataset dir')
    parser.add_argument('--oracle-dir', type=Path, default=None, help='Optional fit_single oracle_ood_fit output dir')
    parser.add_argument('--ood-images', type=Path, nargs='*', default=None, help='OOD test images (default: test_image1/2)')
    parser.add_argument('--out-dir', type=Path, required=True, help='Directory for JSON, Markdown, and audit PNG')
    parser.add_argument('--max-val-samples', type=int, default=300)
    parser.add_argument('--max-train-samples', type=int, default=1500)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        m = timm.create_model(name, pretrained=False, features_only=True)
        return m, m.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)

    teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
    teacher_encoder.load_state_dict(
        {k[len('smirk_encoder.'):]: v for k, v in smirk_ckpt.items() if k.startswith('smirk_encoder.')},
        strict=True,
    )
    flame_path = args.flame_model.resolve() if args.flame_model else (smirk_repo / 'assets/FLAME2020/generic_model.pkl')
    flame = FLAME(flame_model_path=str(flame_path)).to(device).eval()
    flame_renderer = Renderer().to(device).eval()

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    lm_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, lm_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    ckpt_path = args.checkpoint.resolve()
    ckpt = load_torch_checkpoint(ckpt_path)
    restrict_dims = bool(ckpt.get('restrict_facial_dims', True))
    init_cam = ckpt.get('initial_camera', default_camera).to(device)
    encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_dims).to(device).eval()
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

    # -------------------------------------------------------------------------
    # Check 1: Per-Subject FEED Val Breakdown + Intra-Subject Shape Invariance
    # -------------------------------------------------------------------------
    print('[Check 1/4] Running per-subject FEED val breakdown & intra-subject shape invariance...', flush=True)
    val_ds_full = FaceCropDataset(args.feed_dir.resolve(), split='val', augment=False)
    val_count = min(args.max_val_samples, len(val_ds_full)) if args.max_val_samples > 0 else len(val_ds_full)
    val_records = val_ds_full.records[:val_count]
    val_groups = [str(r.get('group', r['name'].split('_')[0])) for r in val_records]
    val_loader = DataLoader(
        Subset(val_ds_full, list(range(val_count))),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    subj_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    subj_gnm_shapes: Dict[str, List[np.ndarray]] = defaultdict(list)
    subj_flame_shapes: Dict[str, List[np.ndarray]] = defaultdict(list)
    hard_feed_candidates: List[Tuple[float, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    sample_cursor = 0
    ndc_xy = torch.tensor([1.0, -1.0], device=device)
    with torch.no_grad():
        for step, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            landmarks_px = batch['landmarks_px'].to(device)
            mp_68_px = batch['landmarks_68_px'].to(device)
            mp_ndc = pixels_to_ndc(mp_68_px)
            bsz = images.shape[0]
            batch_groups = val_groups[sample_cursor:sample_cursor + bsz]
            sample_cursor += bsz

            # FLAME forward
            f_params = teacher_encoder(images)
            f_out = flame(f_params)
            f_render = flame_renderer(f_out['vertices'], f_params['cam'])['rendered_img']
            f_mask = (f_render.abs().sum(dim=1, keepdim=True) > 0).float()
            f_masked = build_gnm_masked_input(
                images, landmarks_px, f_render, create_face_hull_mask, masking_module,
                deterministic_seed=args.seed * 10000 + step,
            )
            f_recon = generator(torch.cat([f_render, f_masked], dim=1))
            f_lm_ndc = batch_orth_proj(f_out['landmarks_fan_3d'], f_params['cam'])[..., :2] * ndc_xy

            # GNM forward
            g_params = encoder(images)
            g_verts, g_lm3d = gnm.vertices_and_landmarks(
                lm_type, **{k: v for k, v in g_params.items() if k != 'camera'}
            )
            g_out = gnm_renderer(g_verts, g_params['camera'], landmarks=g_lm3d)
            g_render = g_out['rendered_img']
            g_lm_ndc = g_out['landmarks']
            g_mask = (g_render.abs().sum(dim=1, keepdim=True) > 0).float()
            g_masked = build_gnm_masked_input(
                images, landmarks_px, g_render, create_face_hull_mask, masking_module,
                deterministic_seed=args.seed * 10000 + step,
            )
            g_recon = generator(torch.cat([g_render, g_masked], dim=1))

            mouth_mask_f = build_mouth_roi_mask_batch(mp_ndc) * f_mask
            mouth_mask_g = build_mouth_roi_mask_batch(mp_ndc) * g_mask

            f_psnr = _per_sample_psnr(f_recon, images).cpu().tolist()
            g_psnr = _per_sample_psnr(g_recon, images).cpu().tolist()
            f_ssim = _per_sample_ssim(f_recon, images).cpu().tolist()
            g_ssim = _per_sample_ssim(g_recon, images).cpu().tolist()
            f_face_l1 = _per_sample_masked_l1(f_recon, images, f_mask).cpu().tolist()
            g_face_l1 = _per_sample_masked_l1(g_recon, images, g_mask).cpu().tolist()
            f_mouth_l1 = _per_sample_masked_l1(f_recon, images, mouth_mask_f).cpu().tolist()
            g_mouth_l1 = _per_sample_masked_l1(g_recon, images, mouth_mask_g).cpu().tolist()

            iod = (mp_ndc[:, 36] - mp_ndc[:, 45]).norm(dim=-1).clamp_min(1e-4)
            f_inner_nme = ((f_lm_ndc - mp_ndc).norm(dim=-1)[:, 17:68].mean(dim=-1) / iod).cpu().tolist()
            g_inner_nme = ((g_lm_ndc - mp_ndc).norm(dim=-1)[:, 17:68].mean(dim=-1) / iod).cpu().tolist()
            g_lip_nme = ((g_lm_ndc - mp_ndc).norm(dim=-1)[:, 48:68].mean(dim=-1) / iod).cpu().tolist()

            a, b = g_mask > 0.5, f_mask > 0.5
            iou_vec = ((a & b).flatten(1).sum(dim=1).float() / (a | b).flatten(1).sum(dim=1).float().clamp_min(1.0)).cpu().tolist()

            g_id_active = g_params['identity'][:, encoder.identity_indices].cpu().numpy()
            f_id_all = f_params['shape_params'].cpu().numpy()

            for i in range(bsz):
                grp = batch_groups[i]
                sm = subj_metrics[grp]
                sm['flame_psnr'].append(f_psnr[i])
                sm['gnm_psnr'].append(g_psnr[i])
                sm['flame_ssim'].append(f_ssim[i])
                sm['gnm_ssim'].append(g_ssim[i])
                sm['flame_face_l1'].append(f_face_l1[i])
                sm['gnm_face_l1'].append(g_face_l1[i])
                sm['flame_mouth_l1'].append(f_mouth_l1[i])
                sm['gnm_mouth_l1'].append(g_mouth_l1[i])
                sm['flame_inner_nme'].append(f_inner_nme[i])
                sm['gnm_inner_nme'].append(g_inner_nme[i])
                sm['sil_iou'].append(iou_vec[i])
                subj_gnm_shapes[grp].append(g_id_active[i])
                subj_flame_shapes[grp].append(f_id_all[i])

                rgb_u8 = (images[i].permute(1, 2, 0).cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
                hard_feed_candidates.append((
                    float(g_lip_nme[i]),
                    f'{grp}/{batch["name"][i]}',
                    rgb_u8,
                    mp_68_px[i].cpu().numpy(),
                    _ndc_to_px(f_lm_ndc[i].cpu().numpy()),
                    _ndc_to_px(g_lm_ndc[i].cpu().numpy()),
                ))

    per_subject_summary: Dict[str, Any] = {}
    for grp in sorted(subj_metrics.keys()):
        sm = subj_metrics[grp]
        n_grp = len(sm['gnm_psnr'])
        per_subject_summary[grp] = {
            'num_frames': n_grp,
            'flame_psnr': float(np.mean(sm['flame_psnr'])),
            'gnm_psnr': float(np.mean(sm['gnm_psnr'])),
            'delta_psnr': float(np.mean(sm['gnm_psnr']) - np.mean(sm['flame_psnr'])),
            'flame_ssim': float(np.mean(sm['flame_ssim'])),
            'gnm_ssim': float(np.mean(sm['gnm_ssim'])),
            'flame_face_l1': float(np.mean(sm['flame_face_l1'])),
            'gnm_face_l1': float(np.mean(sm['gnm_face_l1'])),
            'delta_face_l1': float(np.mean(sm['gnm_face_l1']) - np.mean(sm['flame_face_l1'])),
            'flame_mouth_l1': float(np.mean(sm['flame_mouth_l1'])),
            'gnm_mouth_l1': float(np.mean(sm['gnm_mouth_l1'])),
            'flame_inner_nme': float(np.mean(sm['flame_inner_nme'])),
            'gnm_inner_nme': float(np.mean(sm['gnm_inner_nme'])),
            'sil_iou': float(np.mean(sm['sil_iou'])),
            'shape_invariance_gnm': compute_shape_invariance_stats(np.stack(subj_gnm_shapes[grp], axis=0)),
            'shape_invariance_flame': compute_shape_invariance_stats(np.stack(subj_flame_shapes[grp], axis=0)),
        }

    # -------------------------------------------------------------------------
    # Check 2: MediaPipe Landmark Ceiling Audit on OOD-1, OOD-2 + Hardest FEED
    # -------------------------------------------------------------------------
    print('[Check 2/4] Building MediaPipe landmark ceiling audit figure...', flush=True)
    ood_paths = (
        [p.resolve() for p in args.ood_images]
        if args.ood_images
        else [smirk_repo / 'samples/test_image1.png', smirk_repo / 'samples/test_image2.png']
    )
    audit_rows: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    ood_hero_exprs: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        for ood_path in ood_paths:
            if not ood_path.is_file():
                continue
            img_t, mp_68 = _crop_ood_image(ood_path, run_mediapipe)
            img_dev = img_t.to(device)
            f_p = teacher_encoder(img_dev)
            f_o = flame(f_p)
            f_lm = _ndc_to_px((batch_orth_proj(f_o['landmarks_fan_3d'], f_p['cam'])[0, :, :2] * ndc_xy).cpu().numpy())

            g_p = encoder(img_dev)
            ood_hero_exprs[ood_path.stem] = g_p['expression'][0, encoder.expression_indices].cpu().numpy()
            g_v, g_l3 = gnm.vertices_and_landmarks(lm_type, **{k: v for k, v in g_p.items() if k != 'camera'})
            g_o = gnm_renderer(g_v, g_p['camera'], landmarks=g_l3)
            g_lm = _ndc_to_px(g_o['landmarks'][0].cpu().numpy())

            rgb_u8 = (img_t[0].permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
            audit_rows.append((f'OOD: {ood_path.stem}', rgb_u8, mp_68, f_lm, g_lm))

    hard_feed_candidates.sort(key=lambda item: item[0], reverse=True)
    for score, name, rgb_u8, mp_68, f_lm, g_lm in hard_feed_candidates[:4]:
        audit_rows.append((f'FEED hard (lipNME={score:.3f}): {name[:24]}', rgb_u8, mp_68, f_lm, g_lm))

    tile = SMIRK_IMAGE_SIZE
    header_h = 26
    cols = 4
    canvas = Image.new('RGB', (tile * cols, (tile + header_h) * len(audit_rows)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    col_titles = [
        'MediaPipe 68 (cyan)',
        'FLAME proj (orange)',
        'GNM Hero proj (lime)',
        'Mouth Zoom: MP/FLAME/GNM',
    ]
    for r_idx, (title, rgb_u8, mp_68, f_lm, g_lm) in enumerate(audit_rows):
        y0 = r_idx * (tile + header_h)
        panels = [
            _draw_landmarks_overlay(rgb_u8, [(mp_68, (0, 235, 255))]),
            _draw_landmarks_overlay(rgb_u8, [(f_lm, (255, 145, 0))]),
            _draw_landmarks_overlay(rgb_u8, [(g_lm, (80, 255, 80))]),
            _crop_mouth_zoom(rgb_u8, mp_68, f_lm, g_lm, out_size=tile),
        ]
        for c_idx, panel in enumerate(panels):
            label = f'{title}' if c_idx == 0 else col_titles[c_idx]
            draw.text((c_idx * tile + 4, y0 + 5), label[:34], fill=(20, 20, 20))
            canvas.paste(panel, (c_idx * tile, y0 + header_h))
    audit_png = out_dir / 'mediapipe_ceiling_audit.png'
    canvas.save(audit_png)

    # -------------------------------------------------------------------------
    # Check 3: End-to-End Inference Profile + hockey_mask Vertex Slicing
    # -------------------------------------------------------------------------
    print('[Check 3/4] Profiling Encoder / Mesh Decode / Rasterizer & hockey_mask slicing...', flush=True)
    latency_profile: Dict[str, Any] = {}
    for bsz in (1, 8):
        dummy = torch.rand((bsz, 3, SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), device=device)
        with torch.no_grad():
            f_p = teacher_encoder(dummy)
            f_o = flame(f_p)
            g_p = encoder(dummy)
            g_in = {k: v for k, v in g_p.items() if k != 'camera'}
            g_v, g_l3 = gnm.vertices_and_landmarks(lm_type, **g_in)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        f_enc_ms = _benchmark_module(lambda: teacher_encoder(dummy), device) / bsz
        f_dec_ms = _benchmark_module(lambda: flame(f_p), device) / bsz
        f_ren_ms = _benchmark_module(lambda: flame_renderer(f_o['vertices'], f_p['cam']), device) / bsz
        f_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == 'cuda' else 0.0

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        g_enc_ms = _benchmark_module(lambda: encoder(dummy), device) / bsz
        g_dec_ms = _benchmark_module(lambda: gnm.vertices_and_landmarks(lm_type, **g_in), device) / bsz
        g_ren_ms = _benchmark_module(lambda: gnm_renderer(g_v, g_p['camera'], landmarks=g_l3), device) / bsz
        g_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == 'cuda' else 0.0

        hm_slice = _benchmark_hockey_mask_slicing(gnm, gnm_renderer.vertex_ids, g_p, device)
        latency_profile[f'batch_{bsz}'] = {
            'flame_ms_per_img': {
                'encoder': round(f_enc_ms, 3),
                'mesh_decode': round(f_dec_ms, 3),
                'rasterizer': round(f_ren_ms, 3),
                'total': round(f_enc_ms + f_dec_ms + f_ren_ms, 3),
                'peak_vram_mb': round(f_vram_mb, 1),
            },
            'gnm_full_ms_per_img': {
                'encoder': round(g_enc_ms, 3),
                'mesh_decode': round(g_dec_ms, 3),
                'rasterizer': round(g_ren_ms, 3),
                'total': round(g_enc_ms + g_dec_ms + g_ren_ms, 3),
                'peak_vram_mb': round(g_vram_mb, 1),
            },
            'hockey_mask_slicing': hm_slice,
        }

    # -------------------------------------------------------------------------
    # Check 4: OOD Data-Coverage Check (FEED Train vs. Oracle OOD-1 / OOD-2)
    # -------------------------------------------------------------------------
    print('[Check 4/4] Running OOD expression distribution coverage check...', flush=True)
    ood_coverage: Dict[str, Any] = {}
    if args.oracle_dir is not None and args.oracle_dir.resolve().is_dir():
        train_ds = FaceCropDataset(args.feed_dir.resolve(), split='train', augment=False)
        tr_count = min(args.max_train_samples, len(train_ds)) if args.max_train_samples > 0 else len(train_ds)
        tr_loader = DataLoader(
            Subset(train_ds, list(range(tr_count))),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        train_expr_chunks: List[np.ndarray] = []
        with torch.no_grad():
            for batch in tr_loader:
                imgs = batch['image'].to(device)
                g_p = encoder(imgs)
                train_expr_chunks.append(g_p['expression'][:, encoder.expression_indices].cpu().numpy())
        train_expr_mat = np.concatenate(train_expr_chunks, axis=0)
        expr_idx_np = encoder.expression_indices.cpu().numpy()

        for npz_path in sorted(args.oracle_dir.resolve().glob('*/gnm_params.npz')):
            sample_dir = npz_path.parent.name
            oracle_expr_full = np.load(npz_path)['expression'].reshape(-1)
            oracle_active = oracle_expr_full[expr_idx_np]
            matched_pred = None
            for stem, pred_vec in ood_hero_exprs.items():
                if stem in sample_dir:
                    matched_pred = pred_vec
                    break
            ood_coverage[sample_dir] = compute_ood_coverage_stats(train_expr_mat, oracle_active, matched_pred)
    else:
        ood_coverage['status'] = 'skipped (pass --oracle-dir to enable)'

    payload = {
        'git': git_metadata(REPO_ROOT),
        'checkpoint': str(ckpt_path),
        'feed_dir': str(args.feed_dir.resolve()),
        'check1_per_subject_feed_val': per_subject_summary,
        'check2_mediapipe_audit_png': str(audit_png),
        'check3_latency_and_slicing': latency_profile,
        'check4_ood_coverage': ood_coverage,
    }
    json_path = out_dir / 'vision_lead_checks.json'
    json_path.write_text(json.dumps(payload, indent=2) + '\n')

    # Write concise human-readable Markdown report.
    md_lines = [
        f'# Vision-Lead Diagnostic Cross-Checks (`{ckpt_path.parent.name}`)',
        '',
        '## 1. Per-Subject FEED Val Breakdown & Intra-Subject Shape Invariance',
        '| Subject | N | FLAME PSNR | GNM PSNR | ΔPSNR | FLAME Face L1 | GNM Face L1 | Sil. IoU | GNM Shape Rel-L2 ↓ | FLAME Shape Rel-L2 ↓ | GNM Shape Cos ↑ | FLAME Shape Cos ↑ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for grp, st in per_subject_summary.items():
        md_lines.append(
            f"| {grp} | {st['num_frames']} | {st['flame_psnr']:.2f} | {st['gnm_psnr']:.2f} | "
            f"{st['delta_psnr']:+.3f} | {st['flame_face_l1']:.5f} | {st['gnm_face_l1']:.5f} | "
            f"{st['sil_iou']:.4f} | {st['shape_invariance_gnm']['rel_l2_dispersion']:.4f} | "
            f"{st['shape_invariance_flame']['rel_l2_dispersion']:.4f} | "
            f"{st['shape_invariance_gnm']['mean_cos_to_centroid']:.4f} | "
            f"{st['shape_invariance_flame']['mean_cos_to_centroid']:.4f} |"
        )

    md_lines += [
        '',
        '## 2. End-to-End Inference Profile & `hockey_mask` Slicing',
        '| Setting | FLAME Enc / Dec / Ren / Total (ms) | GNM Enc / Dec / Ren / Total (ms) | `hockey_mask` Blendshape Speedup | Max Diff |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for bkey, lp in latency_profile.items():
        f = lp['flame_ms_per_img']
        g = lp['gnm_full_ms_per_img']
        hm = lp['hockey_mask_slicing']
        md_lines.append(
            f"| {bkey} | {f['encoder']:.2f} / {f['mesh_decode']:.2f} / {f['rasterizer']:.2f} / **{f['total']:.2f}** | "
            f"{g['encoder']:.2f} / {g['mesh_decode']:.2f} / {g['rasterizer']:.2f} / **{g['total']:.2f}** | "
            f"**{hm['blendshape_speedup_x']:.2f}x** ({hm['full_vertices']}→{hm['hockey_mask_vertices']} verts) | "
            f"{hm['max_abs_diff']:.2e} |"
        )

    if isinstance(ood_coverage, dict) and 'status' not in ood_coverage:
        md_lines += [
            '',
            '## 3. OOD Oracle Expression Coverage vs. FEED Train',
            '| Sample | Oracle L2 | Hero Pred L2 | FEED Train P95 L2 | NN Cos to FEED | RMS z-score | Dims >2σ | Dims >3σ | Hero↔Oracle Cos |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for sname, st in ood_coverage.items():
            pred_l2 = f"{st['pred_l2_norm']:.2f}" if 'pred_l2_norm' in st else 'n/a'
            pred_cos = f"{st['pred_to_query_cos_sim']:.3f}" if 'pred_to_query_cos_sim' in st else 'n/a'
            md_lines.append(
                f"| {sname} | {st['query_l2_norm']:.2f} | {pred_l2} | {st['train_p95_l2_norm']:.2f} | "
                f"{st['nn_cos_sim_to_train']:.3f} | {st['diag_z_rms']:.2f} | "
                f"{st['frac_dims_gt_2sigma'] * 100:.1f}% | {st['frac_dims_gt_3sigma'] * 100:.1f}% | {pred_cos} |"
            )

    md_path = out_dir / 'vision_lead_checks.md'
    md_text = '\n'.join(md_lines) + '\n'
    md_path.write_text(md_text)
    print('\n' + md_text, flush=True)
    print(f'Saved JSON: {json_path}\nSaved Audit PNG: {audit_png}', flush=True)


if __name__ == '__main__':
    main()
