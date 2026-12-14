"""Per-loss gradient-norm diagnostic for Stage 2 GNMEncoder loss balancing.

Runs ``--num-batches`` forward/backward probes (no optimizer steps) on a given
Stage 2 config and checkpoint, measuring the exact L2 gradient norm
``||d(w_k * L_k) / d(theta_expr)||_2`` on ``encoder.expression_encoder`` for
every active loss term. Exposes dominant vs. starved terms immediately without
blind grid search.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset, build_gnm_masked_input, pixels_to_ndc
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.losses import (
    DINOv2SemanticLoss,
    VGGPerceptualLoss,
    brow_detail_loss,
    build_midface_roi_mask_batch,
    build_uniform_laplacian_edges,
    contact_geometry_loss,
    crop_and_resize_midface_roi,
    gnm_parameter_prior,
    inner_face_landmark_weights,
    landmark_reprojection_mse,
    lip_and_eye_detail_loss,
    masked_gradient_l1_loss,
    masked_l1_loss,
    mesh_laplacian_delta_loss,
    nose_mouth_scrunch_loss,
)
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Stage 2 gradient-norm diagnostic."""
    defaults = resolve_project_paths()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=Path, required=True, help='Stage 2 experiment JSON config to audit')
    pre_args, _ = pre.parse_known_args()
    cfg = json.loads(pre_args.config.read_text())

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=defaults['output_root'] / cfg['resume_rel'] if 'resume_rel' in cfg else None,
        help='Checkpoint to probe (defaults to config resume_rel; pass hero best.pt to audit converged gradients)',
    )
    parser.add_argument('--data-dir', type=Path, default=defaults['data_root'] / cfg['dataset_rel'])
    parser.add_argument('--num-batches', type=int, default=25, help='Number of training batches to average gradient norms over')
    parser.add_argument('--batch-size', type=int, default=int(cfg.get('batch_size', 8)))
    parser.add_argument('--out-json', type=Path, default=None)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.cfg = cfg
    return args


def _grad_l2_norm(loss_tensor: torch.Tensor, params: List[torch.nn.Parameter]) -> float:
    """Compute L2 gradient norm of ``loss_tensor`` with respect to ``params``."""
    if not loss_tensor.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss_tensor, params, retain_graph=True, allow_unused=True)
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            sq_sum += float(g.detach().square().sum().item())
    return math.sqrt(sq_sum)


def main() -> None:
    """Run per-loss gradient-norm audit on ``encoder.expression_encoder``."""
    args = parse_args()
    cfg = args.cfg
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bootstrap_external_repos(args.smirk_repo.resolve(), args.gnm_repo.resolve(), chdir_smirk=True)
    from gnm.shape import gnm_pytorch
    import src.utils.masking as masking_module
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    initial_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    neutral_face = gnm.template_vertex_positions.detach()[gnm_renderer.vertex_ids]
    face_scale = float((neutral_face.amax(dim=0) - neutral_face.amin(dim=0))[:2].max().item())
    lap_src, lap_dst, lap_inv_deg = build_uniform_laplacian_edges(
        gnm_renderer.faces, num_vertices=int(gnm_renderer.vertex_ids.numel())
    )

    encoder = GNMEncoder(gnm, initial_camera, restrict_facial_dims=not cfg.get('full_dims', False)).to(device)
    ckpt = load_torch_checkpoint(args.checkpoint.resolve())
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(True)
    expr_params = [p for p in encoder.expression_encoder.parameters() if p.requires_grad]

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    generator = load_frozen_smirk_generator(smirk_ckpt, device)

    perc_w = float(cfg.get('perceptual_weight', 0.06))
    sem_w = float(cfg.get('semantic_weight', 0.12))
    roi_perc_w = float(cfg.get('roi_perceptual_weight', 0.0))
    roi_sem_w = float(cfg.get('roi_semantic_weight', 0.0))
    roi_size = int(cfg.get('roi_crop_size', 112))
    zero_hint = bool(cfg.get('zero_hint_midface', False))
    lm_w = float(cfg.get('selfsup_lm_weight', 2.5))
    lip_w = float(cfg.get('selfsup_lip_weight', 3.5))
    brow_w = float(cfg.get('brow_detail_weight', 2.5))
    scr_w = float(cfg.get('scrunch_weight', 3.0))
    cnt_w = float(cfg.get('contact_weight', 0.0))
    lap_w = float(cfg.get('laplacian_weight', 0.0))
    prior_w = float(cfg.get('expr_prior_weight', 3e-5))
    huber_beta = float(cfg.get('detail_huber_beta', 0.0))

    perceptual_fn: Optional[VGGPerceptualLoss] = (
        VGGPerceptualLoss().to(device).eval() if (perc_w > 0 or roi_perc_w > 0) else None
    )
    semantic_fn: Optional[DINOv2SemanticLoss] = (
        DINOv2SemanticLoss().to(device).eval() if (sem_w > 0 or roi_sem_w > 0) else None
    )

    dataset = FaceCropDataset(args.data_dir.resolve(), split='train', augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    inner_lm_weights = inner_face_landmark_weights(68, device)

    accum_raw: Dict[str, List[float]] = {}
    accum_wval: Dict[str, List[float]] = {}
    accum_gnorm: Dict[str, List[float]] = {}
    weights_map = {
        'recon_l1': 1.0,
        'recon_grad': 0.5,
        'perceptual': perc_w,
        'semantic': sem_w,
        'roi_perceptual': roi_perc_w,
        'roi_semantic': roi_sem_w,
        'lm_mse': lm_w,
        'lip_detail': lip_w,
        'brow_detail': brow_w,
        'scrunch': scr_w,
        'contact': cnt_w,
        'laplacian': lap_w,
        'prior': 1.0,
    }

    for step, batch in enumerate(loader):
        if step >= args.num_batches:
            break
        images = batch['image'].to(device)
        landmarks_px = batch['landmarks_px'].to(device)
        mp_lm_ndc = pixels_to_ndc(batch['landmarks_68_px'].to(device))

        params = encoder(images)
        gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
        vertices, landmarks_3d = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
        gnm_out = gnm_renderer(vertices, params['camera'], landmarks=landmarks_3d)
        gnm_render = gnm_out['rendered_img']
        gnm_lm_ndc = gnm_out['landmarks']

        exclude_mask = build_midface_roi_mask_batch(mp_lm_ndc) if zero_hint else None
        masked_input = build_gnm_masked_input(
            images,
            landmarks_px,
            gnm_render,
            create_face_hull_mask,
            masking_module,
            deterministic_seed=args.seed * 1000 + step,
            exclude_hint_mask=exclude_mask,
        )
        gnm_recon = generator(torch.cat([gnm_render, masked_input], dim=1))
        gnm_mask = (gnm_render.detach().abs().sum(dim=1, keepdim=True) > 0).float()

        zero_rot = torch.zeros_like(params['rotations'])
        zero_trans = torch.zeros_like(params['translation'])
        id_det = params['identity'].detach()
        verts_expr_canon, lm_expr_canon = gnm.vertices_and_landmarks(
            landmark_type, identity=id_det, expression=params['expression'], rotations=zero_rot, translation=zero_trans
        )
        with torch.no_grad():
            verts_neut_canon, lm_neut_canon = gnm.vertices_and_landmarks(
                landmark_type,
                identity=id_det,
                expression=torch.zeros_like(params['expression']),
                rotations=zero_rot,
                translation=zero_trans,
            )

        terms: Dict[str, torch.Tensor] = {
            'recon_l1': masked_l1_loss(gnm_recon, images, gnm_mask) + 0.25 * masked_l1_loss(gnm_recon, images),
            'recon_grad': masked_gradient_l1_loss(gnm_recon, images, gnm_mask),
            'lm_mse': landmark_reprojection_mse(gnm_lm_ndc, mp_lm_ndc, inner_lm_weights),
            'lip_detail': lip_and_eye_detail_loss(gnm_lm_ndc, mp_lm_ndc, huber_beta=huber_beta),
            'brow_detail': brow_detail_loss(gnm_lm_ndc, mp_lm_ndc),
            'scrunch': nose_mouth_scrunch_loss(gnm_lm_ndc, mp_lm_ndc, huber_beta=huber_beta),
            'prior': gnm_parameter_prior(
                params['identity'], params['expression'], params['rotations'], encoder.head_joint, expression_weight=prior_w
            ),
        }
        if perc_w > 0 and perceptual_fn is not None:
            terms['perceptual'] = perceptual_fn(gnm_recon, images, gnm_mask)
        if sem_w > 0 and semantic_fn is not None:
            terms['semantic'] = semantic_fn(gnm_recon, images, gnm_mask)
        if (roi_perc_w > 0 and perceptual_fn is not None) or (roi_sem_w > 0 and semantic_fn is not None):
            pred_roi, target_roi = crop_and_resize_midface_roi(gnm_recon, images, mp_lm_ndc, out_size=roi_size)
            if roi_perc_w > 0 and perceptual_fn is not None:
                terms['roi_perceptual'] = perceptual_fn(pred_roi, target_roi)
            if roi_sem_w > 0 and semantic_fn is not None:
                terms['roi_semantic'] = semantic_fn(pred_roi, target_roi)
        if cnt_w > 0:
            terms['contact'] = contact_geometry_loss(lm_expr_canon, lm_neut_canon, scale=face_scale)
        if lap_w > 0:
            delta_v = (verts_expr_canon - verts_neut_canon)[:, gnm_renderer.vertex_ids]
            terms['laplacian'] = mesh_laplacian_delta_loss(delta_v, lap_src, lap_dst, lap_inv_deg, scale=face_scale)

        for name, raw_t in terms.items():
            w = weights_map[name]
            weighted = w * raw_t
            gnorm = _grad_l2_norm(weighted, expr_params)
            accum_raw.setdefault(name, []).append(float(raw_t.detach().item()))
            accum_wval.setdefault(name, []).append(float(weighted.detach().item()))
            accum_gnorm.setdefault(name, []).append(gnorm)

    rows = []
    total_gnorm = sum(sum(v) / len(v) for v in accum_gnorm.values())
    for name in accum_raw:
        mean_raw = sum(accum_raw[name]) / len(accum_raw[name])
        mean_wval = sum(accum_wval[name]) / len(accum_wval[name])
        mean_gnorm = sum(accum_gnorm[name]) / len(accum_gnorm[name])
        share = 100.0 * mean_gnorm / max(total_gnorm, 1e-12)
        rows.append({
            'term': name,
            'weight': weights_map[name],
            'raw_loss': mean_raw,
            'weighted_loss': mean_wval,
            'expr_grad_l2': mean_gnorm,
            'grad_share_pct': share,
        })
    rows.sort(key=lambda r: r['expr_grad_l2'], reverse=True)

    print(f'\n=== Per-Loss Expression-Encoder Gradient-Norm Audit ({args.config.name}, N={args.num_batches} batches) ===\n')
    print('| Loss Term | Weight | Raw Loss | Weighted Loss | ||∇_expr||₂ | Grad Share (%) |')
    print('| --- | ---: | ---: | ---: | ---: | ---: |')
    for r in rows:
        print(
            f"| `{r['term']}` | {r['weight']:g} | {r['raw_loss']:.5f} | "
            f"{r['weighted_loss']:.5f} | {r['expr_grad_l2']:.4f} | {r['grad_share_pct']:.1f}% |"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({'config': args.config.name, 'num_batches': args.num_batches, 'rows': rows}, indent=2) + '\n')
        print(f'\nSaved audit JSON to {args.out_json}')


if __name__ == '__main__':
    main()
