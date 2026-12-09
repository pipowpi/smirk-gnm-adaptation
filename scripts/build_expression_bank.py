"""Extract a fixed GNM expression template bank from an expressive dataset (e.g. FEED).

Mirrors SMIRK's FaMoS expression template bank using zero FLAME dependency: runs a
trained ``GNMEncoder`` over ``<data_dir>`` (``train`` split), selects the highest-norm
expressive frames, and saves a compact ``.pt`` bank for fixed-target cycle consistency.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.dataset import FaceCropDataset
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.runtime import bootstrap_external_repos, load_torch_checkpoint


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building a fixed GNM expression template bank."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint',
        type=Path,
        required=True,
        help='Trained GNMEncoder checkpoint (e.g. stage2_selfsup_feed/best.pt or stage1_teacher_expressive/best.pt)',
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=defaults['data_root'] / 'processed/feed_v1',
        help='Preprocessed expressive dataset directory (default: $DATA_ROOT/processed/feed_v1)',
    )
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    parser.add_argument(
        '--output',
        type=Path,
        default=defaults['output_root'] / 'expression_bank_feed.pt',
        help='Output .pt file path for the fixed expression template bank',
    )
    parser.add_argument(
        '--top-fraction',
        type=float,
        default=0.5,
        help='Retain the most expressive fraction of frames by L2 expression norm (0..1]',
    )
    parser.add_argument(
        '--max-templates',
        type=int,
        default=2000,
        help='Maximum number of templates to keep after filtering (0 = keep all filtered)',
    )
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def select_expressive_templates(
    expressions: torch.Tensor,
    top_fraction: float = 0.5,
    max_templates: int = 2000,
    seed: int = 42,
) -> torch.Tensor:
    """Filter to the highest-norm expressive subset and deterministically cap template count."""
    if expressions.ndim != 2 or expressions.shape[0] == 0:
        raise ValueError(f'Expected non-empty 2D tensor, got shape {tuple(expressions.shape)}')
    frac = min(max(float(top_fraction), 1e-3), 1.0)
    norms = expressions.norm(dim=-1)
    keep_count = max(1, int(round(expressions.shape[0] * frac)))
    top_indices = torch.topk(norms, k=keep_count, largest=True, sorted=True).indices
    filtered = expressions[top_indices]

    if max_templates > 0 and filtered.shape[0] > max_templates:
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(filtered.shape[0], size=max_templates, replace=False).tolist())
        filtered = filtered[chosen]
    return filtered.contiguous()


@torch.no_grad()
def main() -> None:
    """Extract and save a fixed GNM expression bank for SMIRK-style cycle augmentation."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)

    bootstrap_external_repos(args.smirk_repo.resolve(), args.gnm_repo.resolve(), chdir_smirk=True)

    from gnm.shape import gnm_pytorch
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    gnm_renderer = GNMRenderer(gnm).to(device).eval()

    ckpt_path = args.checkpoint.resolve()
    ckpt = load_torch_checkpoint(ckpt_path)
    init_cam = ckpt.get('initial_camera', compute_neutral_camera(gnm, gnm_renderer.vertex_ids)).to(device)
    restrict_dims = bool(ckpt.get('restrict_facial_dims', True))
    encoder = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict_dims).to(device).eval()
    encoder.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

    dataset = FaceCropDataset(args.data_dir.resolve(), split=args.split, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
    )

    expr_chunks = []
    for batch in loader:
        images = batch['image'].to(device)
        expr = encoder(images)['expression'].detach().cpu()
        expr_chunks.append(expr)

    all_expressions = torch.cat(expr_chunks, dim=0)
    selected = select_expressive_templates(
        all_expressions,
        top_fraction=args.top_fraction,
        max_templates=args.max_templates,
        seed=args.seed,
    )

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'expressions': selected,
        'num_source_frames': int(all_expressions.shape[0]),
        'mean_norm': float(selected.norm(dim=-1).mean().item()),
        'source_checkpoint': str(ckpt_path),
        'data_dir': str(args.data_dir.resolve()),
        'split': args.split,
        'top_fraction': args.top_fraction,
        'git': git_metadata(REPO_ROOT),
    }
    torch.save(payload, out_path)
    print(
        f'Saved {selected.shape[0]} expression templates (dim={selected.shape[1]}, '
        f'mean_norm={payload["mean_norm"]:.2f}) to {out_path}',
        flush=True,
    )


if __name__ == '__main__':
    main()
