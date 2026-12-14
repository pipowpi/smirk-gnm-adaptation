"""CPU-safe first-principles 3D CV evaluation checks for SMIRK-GNM vs. SMIRK-FLAME.

Runs two ground-truth-free, parameterization-free 3D Computer Vision checks
using only the lightweight MobileNetV3 encoders and linear blendshape decoders
(zero nvdiffrast / PyTorch3D rasterization, zero UNet rendering):

  1. FEED Multi-View 3D Consistency (mm):
     Pairs Center/Left/Right (C/L/R) camera views of the exact same subject
     and expression sequence (exact frame match or within ``--max-frame-gap``
     when per-camera MP4 lengths differ by a few frames), decodes canonical
     (zero head rotation) 3D inner-face landmarks (51 pts, 17..67) in physical
     millimeters, and measures rigid-Procrustes cross-view 3D consistency
     (full inner face, mouth/lips 48..67, mouth |ΔZ| depth, and pure
     expression-delta consistency). Replaces FLAME-as-GT circularity with real
     multi-view 3D geometry.

  2. Parameterization-Free Neutral-Mesh 3D Shape Invariance (mm):
     Zeros all expression and pose parameters for both FLAME and GNM, decodes
     the neutral 3D face in physical millimeters, and measures intra-subject
     3D dispersion (mm) across all expressions and views on the shared 51
     inner-face 3D anatomical landmarks (apples-to-apples across topologies)
     plus each model's full facial surface vertices.

Both checks report paired deltas (GNM - FLAME) with both pair-level 95% CIs
and subject-clustered bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.geometry import get_vertex_group_tensor, similarity
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    ensure_numpy2_flame_compat,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)

# Match FEED extracted frame names such as:
#   000002_FF_NR_C_f000185, orig_000045_MAU_mild_L_f000046, angry_em_R_f000012.jpg
_PREPARE_PREFIX_RE = re.compile(r'^(?:[a-zA-Z0-9]+_)?(?:\d{4,}_)+')
_FEED_VIEW_RE = re.compile(r'^(?P<prefix>.+)_(?P<view>[CLR])_f(?P<frame>\d+)$', re.IGNORECASE)
_FEED_VIEW_FALLBACK_RE = re.compile(r'^(?P<prefix>.+)_(?P<view>[CLR])$', re.IGNORECASE)


def parse_feed_multiview_key(name: str, group: str) -> Optional[Tuple[str, str, int]]:
    """Extract ``(seq_key, view, frame_idx)`` from a FEED sample name and subject group.

    Strips leading numeric prefixes added by ``prepare_dataset.py`` (e.g.
    ``000002_`` or ``orig_000045_``) so ``C``/``L``/``R`` views from the same
    subject and sequence share ``seq_key``.

    Example:
        ``parse_feed_multiview_key('000045_MAU_mild_L_f000046', 'ID_7')``
        -> ``('ID_7::MAU_mild', 'L', 46)``

    Returns ``None`` if no ``_C``/``_L``/``_R`` view tag is present.
    """
    stem = _PREPARE_PREFIX_RE.sub('', Path(name).stem)
    m = _FEED_VIEW_RE.match(stem)
    if m:
        seq_key = f"{group}::{m.group('prefix')}"
        return seq_key, m.group('view').upper(), int(m.group('frame'))
    m2 = _FEED_VIEW_FALLBACK_RE.match(stem)
    if m2:
        seq_key = f"{group}::{m2.group('prefix')}"
        return seq_key, m2.group('view').upper(), 0
    return None


def rigid_procrustes_error_mm(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    subset: Optional[slice] = None,
) -> Tuple[float, float]:
    """Rigidly align ``pts_a`` to ``pts_b`` (no scaling) and return ``(mean_3d_mm, mean_abs_dz_mm)``.

    Alignment is estimated on all points in ``pts_a``/``pts_b`` (e.g. all 51
    inner-face landmarks) so mouth/lip errors reflect genuine local 3D geometry
    differences rather than global head-translation drift.
    """
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f'Expected matching (K, 3) arrays, got {a.shape} and {b.shape}')
    _, rot, trans = similarity(a, b, scaling=False)
    aligned = a @ rot.T + trans
    diff = aligned - b
    if subset is not None:
        diff = diff[subset]
    mean_3d = float(np.linalg.norm(diff, axis=-1).mean())
    mean_dz = float(np.abs(diff[:, 2]).mean())
    return mean_3d, mean_dz


def compute_neutral_mesh_dispersion_mm(meshes_mm: np.ndarray) -> Dict[str, float]:
    """Compute parameterization-free intra-subject 3D shape dispersion in millimeters."""
    arr = np.asarray(meshes_mm, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 2 or arr.shape[2] != 3:
        raise ValueError(f'Expected (N>=2, K, 3) array, got {arr.shape}')
    centered = arr - arr.mean(axis=1, keepdims=True)
    mean_shape = centered.mean(axis=0, keepdims=True)
    dists = np.linalg.norm(centered - mean_shape, axis=-1)  # (N, K)
    per_frame = dists.mean(axis=1)
    return {
        'num_frames': int(arr.shape[0]),
        'num_points': int(arr.shape[1]),
        'mean_3d_disp_mm': float(per_frame.mean()),
        'rms_3d_disp_mm': float(np.sqrt(np.mean(dists * dists))),
        'p95_3d_disp_mm': float(np.quantile(per_frame, 0.95)),
    }


def summarize_clustered_paired_delta(
    cand_vals: Sequence[float],
    base_vals: Sequence[float],
    cluster_ids: Sequence[str],
    num_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired ``(cand - base)`` mean with both naive and subject-clustered 95% CIs."""
    n = len(cand_vals)
    if n == 0 or n != len(base_vals) or n != len(cluster_ids):
        raise ValueError('Mismatched lengths for paired clustered delta')
    diffs = np.asarray(cand_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    mean_diff = float(diffs.mean())
    naive_ci = 0.0 if n < 2 else float(1.96 * diffs.std(ddof=1) / math.sqrt(n))

    by_cluster: Dict[str, List[float]] = defaultdict(list)
    for d, cid in zip(diffs.tolist(), cluster_ids):
        by_cluster[str(cid)].append(d)
    clusters = sorted(by_cluster.keys())
    cluster_arrays = [np.asarray(by_cluster[c], dtype=np.float64) for c in clusters]
    k = len(cluster_arrays)

    if k < 2:
        lo, hi = mean_diff, mean_diff
    else:
        rng = np.random.default_rng(seed)
        boot_means = np.empty(num_boot, dtype=np.float64)
        for b in range(num_boot):
            chosen = rng.integers(0, k, size=k)
            total_sum = 0.0
            total_cnt = 0
            for idx in chosen:
                arr = cluster_arrays[int(idx)]
                total_sum += float(arr.sum())
                total_cnt += int(arr.size)
            boot_means[b] = total_sum / max(1, total_cnt)
        lo = float(np.quantile(boot_means, 0.025))
        hi = float(np.quantile(boot_means, 0.975))

    return {
        'n_items': int(n),
        'n_subjects': int(k),
        'mean_diff': mean_diff,
        'naive_ci95_half': naive_ci,
        'naive_includes_zero': abs(mean_diff) <= naive_ci,
        'cluster_ci95_low': lo,
        'cluster_ci95_high': hi,
        'cluster_includes_zero': (lo <= 0.0 <= hi),
    }


def compute_neutral_camera_cpu(model: Any, vertex_ids: torch.Tensor, extent: float = 1.65) -> torch.Tensor:
    """Compute GNM neutral orthographic camera without importing GNMRenderer/PyTorch3D."""
    neutral = model.template_vertex_positions.detach()[vertex_ids]
    low = neutral.amin(dim=0)
    high = neutral.amax(dim=0)
    center = 0.5 * (low + high)
    span_xy = (high - low)[:2].max()
    scale = extent / span_xy
    return torch.stack([scale, -center[0], -center[1]])


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def parse_args() -> argparse.Namespace:
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoints (e.g. Hero, 20ep_1to1, huber002, prior5e4)',
    )
    parser.add_argument('--feed-dir', type=Path, required=True, help='Preprocessed FEED dataset dir with manifest.json')
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--max-samples', type=int, default=0, help='Max samples to process (0 = all val frames)')
    parser.add_argument(
        '--max-frame-gap',
        type=int,
        default=5,
        help='Max frame-index gap when pairing C/L/R views of the same sequence (0 = exact only)',
    )
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--out-dir', type=Path, required=True, help='Output directory for JSON and Markdown summary')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def _evaluate_model_geometry(
    records: List[Dict[str, Any]],
    canon_expr_lm_mm: np.ndarray,
    canon_neut_lm_mm: np.ndarray,
    canon_neut_verts_mm: np.ndarray,
    max_frame_gap: int = 5,
) -> Dict[str, Any]:
    """Compute multi-view 3D consistency and neutral-mesh shape invariance from cached 3D predictions."""
    # Slice indices inside the 51 inner landmarks (original 17..67 -> local 0..50):
    # Mouth/lips are original 48..67 -> local 31..51.
    mouth_slc = slice(31, 51)
    expr_delta_mm = canon_expr_lm_mm - canon_neut_lm_mm

    # 1. Group frames by (subject, sequence) and camera view.
    seq_views: Dict[str, Dict[str, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    seq_subject: Dict[str, str] = {}
    by_subject: Dict[str, List[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        grp = str(rec.get('group', rec['name'].split('_')[0]))
        by_subject[grp].append(idx)
        parsed = parse_feed_multiview_key(str(rec['name']), grp)
        if parsed is not None:
            seq_key, view, frame_idx = parsed
            seq_views[seq_key][view].append((frame_idx, idx))
            seq_subject[seq_key] = grp

    pair_records: List[Dict[str, Any]] = []
    for seq_key in sorted(seq_views.keys()):
        views = sorted(seq_views[seq_key].keys())
        if len(views) < 2:
            continue
        subj = seq_subject[seq_key]
        for i in range(len(views)):
            for j in range(i + 1, len(views)):
                v1, v2 = views[i], views[j]
                list1 = sorted(seq_views[seq_key][v1])
                list2 = sorted(seq_views[seq_key][v2])
                used2: set[int] = set()
                for f1, idx1 in list1:
                    best_gap = max_frame_gap + 1
                    best_pos = -1
                    for pos2, (f2, _idx2) in enumerate(list2):
                        if pos2 in used2:
                            continue
                        gap = abs(f1 - f2)
                        if gap < best_gap:
                            best_gap = gap
                            best_pos = pos2
                    if best_pos < 0 or best_gap > max_frame_gap:
                        continue
                    used2.add(best_pos)
                    f2, idx2 = list2[best_pos]
                    full_3d, full_dz = rigid_procrustes_error_mm(canon_expr_lm_mm[idx1], canon_expr_lm_mm[idx2])
                    mouth_3d, mouth_dz = rigid_procrustes_error_mm(
                        canon_expr_lm_mm[idx1], canon_expr_lm_mm[idx2], subset=mouth_slc
                    )
                    delta_full = float(np.linalg.norm(expr_delta_mm[idx1] - expr_delta_mm[idx2], axis=-1).mean())
                    delta_mouth = float(np.linalg.norm(expr_delta_mm[idx1, mouth_slc] - expr_delta_mm[idx2, mouth_slc], axis=-1).mean())
                    delta_mouth_dz = float(np.abs(expr_delta_mm[idx1, mouth_slc, 2] - expr_delta_mm[idx2, mouth_slc, 2]).mean())
                    pair_records.append({
                        'sync_key': f'{seq_key}::{f1}-{f2}',
                        'subject': subj,
                        'pair': f'{v1}-{v2}',
                        'frame_gap': int(best_gap),
                        'full_3d_mm': full_3d,
                        'full_dz_mm': full_dz,
                        'mouth_3d_mm': mouth_3d,
                        'mouth_dz_mm': mouth_dz,
                        'expr_delta_full_mm': delta_full,
                        'expr_delta_mouth_mm': delta_mouth,
                        'expr_delta_mouth_dz_mm': delta_mouth_dz,
                    })

    # 2. Per-subject neutral-mesh 3D shape invariance (mm).
    per_subject_shape: Dict[str, Any] = {}
    for subj in sorted(by_subject.keys()):
        idxs = by_subject[subj]
        if len(idxs) < 2:
            continue
        lm_disp = compute_neutral_mesh_dispersion_mm(canon_neut_lm_mm[idxs])
        vert_disp = compute_neutral_mesh_dispersion_mm(canon_neut_verts_mm[idxs])
        per_subject_shape[subj] = {
            'num_frames': len(idxs),
            'neutral_lm51_disp_mm': lm_disp['mean_3d_disp_mm'],
            'neutral_lm51_p95_mm': lm_disp['p95_3d_disp_mm'],
            'neutral_mesh_disp_mm': vert_disp['mean_3d_disp_mm'],
            'neutral_mesh_p95_mm': vert_disp['p95_3d_disp_mm'],
        }

    def _mean(key: str) -> float:
        return float(np.mean([r[key] for r in pair_records])) if pair_records else float('nan')

    mv_summary = {
        'num_sync_moments': len({r['sync_key'] for r in pair_records}),
        'num_view_pairs': len(pair_records),
        'num_exact_gap0_pairs': sum(1 for r in pair_records if r['frame_gap'] == 0),
        'mean_frame_gap': _mean('frame_gap'),
        'max_frame_gap_allowed': int(max_frame_gap),
        'num_subjects': len({r['subject'] for r in pair_records}),
        'full_3d_mm': _mean('full_3d_mm'),
        'mouth_3d_mm': _mean('mouth_3d_mm'),
        'mouth_dz_mm': _mean('mouth_dz_mm'),
        'expr_delta_full_mm': _mean('expr_delta_full_mm'),
        'expr_delta_mouth_mm': _mean('expr_delta_mouth_mm'),
        'expr_delta_mouth_dz_mm': _mean('expr_delta_mouth_dz_mm'),
    }
    shape_summary = {
        'num_subjects': len(per_subject_shape),
        'mean_neutral_lm51_disp_mm': float(np.mean([v['neutral_lm51_disp_mm'] for v in per_subject_shape.values()])) if per_subject_shape else float('nan'),
        'mean_neutral_mesh_disp_mm': float(np.mean([v['neutral_mesh_disp_mm'] for v in per_subject_shape.values()])) if per_subject_shape else float('nan'),
        'per_subject': per_subject_shape,
    }
    return {
        'multiview_summary': mv_summary,
        'multiview_pairs': pair_records,
        'neutral_shape_summary': shape_summary,
    }


def main() -> None:
    args = parse_args()
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested, but no GPU is available')
        device = torch.device(args.device)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[eval_cv_rigor_checks] Running on device={device} (zero rasterizer, CPU-safe)', flush=True)

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)
    ensure_numpy2_flame_compat()

    import timm
    from gnm.shape import gnm_pytorch
    import src.smirk_encoder as smirk_enc
    from src.FLAME.FLAME import FLAME
    from smirk_gnm.gnm_encoder import GNMEncoder

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        m = timm.create_model(name, pretrained=False, features_only=True)
        return m, m.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
    teacher_encoder.load_state_dict(
        {k[len('smirk_encoder.'):]: v for k, v in smirk_ckpt.items() if k.startswith('smirk_encoder.')},
        strict=True,
    )
    flame = FLAME(flame_model_path=str(resolve_flame_model_path(smirk_repo, args.flame_model))).to(device).eval()

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    lm_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, lm_type, device)
    hm_mask = get_vertex_group_tensor(gnm, 'hockey_mask') > 0.5
    gnm_hm_ids = torch.nonzero(hm_mask, as_tuple=False).flatten().to(device)
    default_camera = compute_neutral_camera_cpu(gnm, gnm_hm_ids)

    # Calibrate GNM -> physical millimeters using neutral FLAME (meters * 1000) inner landmarks (17..67).
    with torch.no_grad():
        dummy_img = torch.zeros((1, 3, 224, 224), device=device)
        f_dummy = teacher_encoder(dummy_img)
        f_zero = {k: torch.zeros_like(v) for k, v in f_dummy.items()}
        f_neut = flame(f_zero)
        flame_neut_lm_m = f_neut['landmarks_fan_3d'][0, 17:68].cpu().numpy()
        flame_iod_mm = float(np.linalg.norm(
            f_neut['landmarks_fan_3d'][0, 36].cpu().numpy() - f_neut['landmarks_fan_3d'][0, 45].cpu().numpy()
        ) * 1000.0)

        _, g_zero_lm = gnm.vertices_and_landmarks(
            lm_type,
            identity=torch.zeros((1, gnm.identity_dim), device=device),
            expression=torch.zeros((1, gnm.expression_dim), device=device),
            rotations=torch.zeros((1, gnm.num_joints, 3), device=device),
            translation=torch.zeros((1, 3), device=device),
        )
        gnm_neut_lm_raw = g_zero_lm[0, 17:68].cpu().numpy()
        gnm_to_flame_scale, _, _ = similarity(gnm_neut_lm_raw, flame_neut_lm_m, scaling=True)
        gnm_to_mm = float(gnm_to_flame_scale) * 1000.0
        gnm_iod_mm = float(np.linalg.norm(
            g_zero_lm[0, 36].cpu().numpy() - g_zero_lm[0, 45].cpu().numpy()
        ) * gnm_to_mm)
        rng_v = np.random.default_rng(args.seed)
        flame_v_all = int(f_neut['vertices'].shape[1])
        flame_v_sub = torch.as_tensor(
            np.sort(rng_v.choice(flame_v_all, min(1000, flame_v_all), replace=False)),
            dtype=torch.long,
            device=device,
        )
        gnm_hm_sub = gnm_hm_ids[
            torch.as_tensor(
                np.sort(rng_v.choice(int(gnm_hm_ids.numel()), min(1000, int(gnm_hm_ids.numel())), replace=False)),
                dtype=torch.long,
                device=device,
            )
        ]

    print(
        f'[Scale Calibration] FLAME neutral IOD={flame_iod_mm:.2f} mm | '
        f'GNM->mm scale={gnm_to_mm:.4f} (GNM neutral IOD={gnm_iod_mm:.2f} mm)',
        flush=True,
    )

    full_ds = FaceCropDataset(args.feed_dir.resolve(), split=args.split, augment=False)
    n_eval = min(args.max_samples, len(full_ds)) if args.max_samples > 0 else len(full_ds)
    records = list(full_ds.records[:n_eval])
    eval_ds: Any = Subset(full_ds, list(range(n_eval))) if n_eval < len(full_ds) else full_ds
    loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    print(f'[Dataset] {n_eval} frames from {args.feed_dir} ({args.split}), max_frame_gap={args.max_frame_gap}', flush=True)

    # 1. Run SMIRK-FLAME baseline.
    t0 = time.perf_counter()
    f_expr_lm_list: List[np.ndarray] = []
    f_neut_lm_list: List[np.ndarray] = []
    f_neut_v_list: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            imgs = batch['image'].to(device)
            fp = teacher_encoder(imgs)
            fp_canon_expr = dict(fp)
            if 'pose_params' in fp_canon_expr:
                fp_canon_expr['pose_params'] = torch.zeros_like(fp_canon_expr['pose_params'])
            out_expr = flame(fp_canon_expr)
            f_expr_lm_list.append((out_expr['landmarks_fan_3d'][:, 17:68].cpu().numpy()) * 1000.0)

            fp_canon_neut = dict(fp)
            for k in ('expression_params', 'jaw_params', 'eyelid_params', 'pose_params', 'neck_pose_params', 'eye_pose_params'):
                if k in fp_canon_neut:
                    fp_canon_neut[k] = torch.zeros_like(fp_canon_neut[k])
            out_neut = flame(fp_canon_neut)
            f_neut_lm_list.append((out_neut['landmarks_fan_3d'][:, 17:68].cpu().numpy()) * 1000.0)
            f_neut_v_list.append((out_neut['vertices'][:, flame_v_sub].cpu().numpy()) * 1000.0)

    flame_res = _evaluate_model_geometry(
        records,
        np.concatenate(f_expr_lm_list, axis=0),
        np.concatenate(f_neut_lm_list, axis=0),
        np.concatenate(f_neut_v_list, axis=0),
        max_frame_gap=args.max_frame_gap,
    )
    mv0 = flame_res['multiview_summary']
    print(
        f'[SMIRK-FLAME] Done in {time.perf_counter() - t0:.1f}s '
        f'(pairs={mv0["num_view_pairs"]}, exact_gap0={mv0["num_exact_gap0_pairs"]}, '
        f'mean_gap={mv0["mean_frame_gap"]:.2f} fr)',
        flush=True,
    )

    all_models: List[Dict[str, Any]] = [{
        'label': 'SMIRK-FLAME (baseline)',
        'checkpoint': str(args.smirk_checkpoint.resolve()),
        'multiview': mv0,
        'neutral_shape': flame_res['neutral_shape_summary'],
        'paired_delta_vs_flame': None,
    }]

    flame_pair_map = {(r['sync_key'], r['pair']): r for r in flame_res['multiview_pairs']}

    # 2. Run each GNM checkpoint.
    for ckpt_path in args.checkpoints:
        ckpt_resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(ckpt_resolved)
        restrict_dims = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_dims).to(device).eval()
        encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

        t1 = time.perf_counter()
        g_expr_lm_list: List[np.ndarray] = []
        g_neut_lm_list: List[np.ndarray] = []
        g_neut_v_list: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                imgs = batch['image'].to(device)
                gp = encoder(imgs)
                zero_rot = torch.zeros_like(gp['rotations'])
                zero_trans = torch.zeros_like(gp['translation'])
                _, lm_expr = gnm.vertices_and_landmarks(
                    lm_type,
                    identity=gp['identity'],
                    expression=gp['expression'],
                    rotations=zero_rot,
                    translation=zero_trans,
                )
                v_neut, lm_neut = gnm.vertices_and_landmarks(
                    lm_type,
                    identity=gp['identity'],
                    expression=torch.zeros_like(gp['expression']),
                    rotations=zero_rot,
                    translation=zero_trans,
                )
                g_expr_lm_list.append((lm_expr[:, 17:68].cpu().numpy()) * gnm_to_mm)
                g_neut_lm_list.append((lm_neut[:, 17:68].cpu().numpy()) * gnm_to_mm)
                g_neut_v_list.append((v_neut[:, gnm_hm_sub].cpu().numpy()) * gnm_to_mm)

        g_res = _evaluate_model_geometry(
            records,
            np.concatenate(g_expr_lm_list, axis=0),
            np.concatenate(g_neut_lm_list, axis=0),
            np.concatenate(g_neut_v_list, axis=0),
            max_frame_gap=args.max_frame_gap,
        )
        label = ckpt_resolved.parent.name if ckpt_resolved.name in {'best.pt', 'latest.pt'} else ckpt_resolved.stem

        paired_keys = ['full_3d_mm', 'mouth_3d_mm', 'mouth_dz_mm', 'expr_delta_full_mm', 'expr_delta_mouth_mm']
        paired_stats: Dict[str, Any] = {}
        if g_res['multiview_pairs'] and flame_pair_map:
            aligned_pairs = [
                (r, flame_pair_map[(r['sync_key'], r['pair'])])
                for r in g_res['multiview_pairs']
                if (r['sync_key'], r['pair']) in flame_pair_map
            ]
            cids = [r[0]['subject'] for r in aligned_pairs]
            for key in paired_keys:
                paired_stats[key] = summarize_clustered_paired_delta(
                    [r[0][key] for r in aligned_pairs],
                    [r[1][key] for r in aligned_pairs],
                    cids,
                    seed=args.seed,
                )

        print(f'[{label}] Done in {time.perf_counter() - t1:.1f}s', flush=True)
        all_models.append({
            'label': label,
            'checkpoint': str(ckpt_resolved),
            'multiview': g_res['multiview_summary'],
            'neutral_shape': g_res['neutral_shape_summary'],
            'paired_delta_vs_flame': paired_stats,
        })

    payload = {
        'git': git_metadata(REPO_ROOT),
        'feed_dir': str(args.feed_dir.resolve()),
        'split': args.split,
        'num_samples': n_eval,
        'max_frame_gap': args.max_frame_gap,
        'scale_calibration': {
            'flame_neutral_iod_mm': flame_iod_mm,
            'gnm_to_mm': gnm_to_mm,
            'gnm_neutral_iod_mm': gnm_iod_mm,
        },
        'models': all_models,
    }
    json_path = out_dir / 'cv_rigor_checks.json'
    json_path.write_text(json.dumps(payload, indent=2) + '\n')

    md_lines = [
        '# Pure-CV Rigor Checks: Multi-View 3D Consistency & Neutral-Mesh Shape Invariance (mm)',
        '',
        f'- Dataset: `{args.feed_dir.resolve()}` (`{args.split}`, `N={n_eval}` frames, `max_frame_gap={args.max_frame_gap}`)',
        f'- Physical Scale Calibration: FLAME neutral IOD = `{flame_iod_mm:.2f} mm`, GNM neutral IOD = `{gnm_iod_mm:.2f} mm`',
        f'- Synchronized View Pairs: `{mv0["num_view_pairs"]}` (`exact_gap0={mv0["num_exact_gap0_pairs"]}`, mean frame gap=`{mv0["mean_frame_gap"]:.2f}` fr)',
        '',
        '## 1. FEED Multi-View 3D Consistency (Lower is Better, mm)',
        '| Model | View Pairs | Full Inner 3D (mm) ↓ | Mouth 3D (mm) ↓ | Mouth |ΔZ| (mm) ↓ | Expr-Delta 3D (mm) ↓ | Expr-Delta Mouth (mm) ↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for m in all_models:
        mv = m['multiview']
        md_lines.append(
            f"| `{m['label']}` | {mv['num_view_pairs']} | {mv['full_3d_mm']:.3f} | "
            f"{mv['mouth_3d_mm']:.3f} | {mv['mouth_dz_mm']:.3f} | "
            f"{mv['expr_delta_full_mm']:.3f} | {mv['expr_delta_mouth_mm']:.3f} |"
        )

    md_lines += [
        '',
        '### Paired Δ vs. SMIRK-FLAME (Negative = GNM More View-Consistent; Subject-Clustered 95% CI)',
        '| Model | ΔFull 3D (mm) [Cluster CI] | ΔMouth 3D (mm) [Cluster CI] | ΔMouth |ΔZ| (mm) [Cluster CI] |',
        '| --- | ---: | ---: | ---: |',
    ]
    for m in all_models:
        pd = m.get('paired_delta_vs_flame')
        if not pd:
            continue

        def _fmt_c(st: Dict[str, Any]) -> str:
            tag = ' (tie)' if st['cluster_includes_zero'] else ''
            return f"{st['mean_diff']:+.3f} [{st['cluster_ci95_low']:+.3f}, {st['cluster_ci95_high']:+.3f}]{tag}"

        md_lines.append(
            f"| `{m['label']}` | {_fmt_c(pd['full_3d_mm'])} | {_fmt_c(pd['mouth_3d_mm'])} | {_fmt_c(pd['mouth_dz_mm'])} |"
        )

    md_lines += [
        '',
        '## 2. Parameterization-Free Neutral-Mesh 3D Shape Invariance (Lower is Better, mm)',
        '| Model | Subjects | Neutral 51-LM Disp. (mm) ↓ | Neutral Surface Mesh Disp. (mm) ↓ |',
        '| --- | ---: | ---: | ---: |',
    ]
    for m in all_models:
        ns = m['neutral_shape']
        md_lines.append(
            f"| `{m['label']}` | {ns['num_subjects']} | {ns['mean_neutral_lm51_disp_mm']:.3f} | "
            f"{ns['mean_neutral_mesh_disp_mm']:.3f} |"
        )

    md_text = '\n'.join(md_lines) + '\n'
    md_path = out_dir / 'cv_rigor_checks.md'
    md_path.write_text(md_text)
    print('\n' + md_text, flush=True)
    print(f'Saved: {json_path}\nSaved: {md_path}', flush=True)


if __name__ == '__main__':
    main()
