"""Unattended, crash-resilient ~18h Weekend Deep Discovery Suite for SMIRK-GNM.

Chains 8 orthogonal, hypothesis-driven training studies (including Vision-Dev's
Zero-FLAME Wild-Extreme Expression Flywheel) plus unified evaluation and Hybrid
Amortized + 15-Step Test-Time Optimization (TTO) on the 12-train / 4-unseen-val
merged FEED dataset (+ CelebA+FFHQ replay), then compiles ``WEEKEND_DISCOVERY_SUMMARY.md``.

Studies (run sequentially on 1 GPU with ``--part all``, or split across 2 GPUs with
``--part gpu0`` / ``--part gpu1`` followed by ``--part eval``):

  [Part A / gpu0 — ~8.5h]
  1. ``prior5e4``      — OOD code-inflation cure (expr_prior_weight=5e-4 vs. 3e-5).
  2. ``huber002``      — MediaPipe profile-outlier protection (detail_huber_beta=0.02,
                         contact=150, lap=250).
  3. ``midface_roi``   — Zoomed midface ROI VGG+DINOv2 + zero_hint_midface (lip_nose_v2).
  4. ``cycle_hero``    — Fixed-bank vertex-transfer expression cycle (cycle_weight=0.002)
                         combined with Hero (contact=100, lap=150, DINOv2).
  5. ``flywheel``      — Vision-Dev #1: Zero-FLAME Synthetic Wild-Extreme Expression
                         Flywheel (6,000 CelebA+FFHQ train identities x FEED train
                         extreme expressions, exact 3D-projected 68-pt GNM landmarks,
                         zero val leakage) + 10-ep Stage 2 with expr_prior=5e-4.

  [Part B / gpu1 — ~7.5h]
  6. ``20ep_1to1``     — Convergence horizon & 1:1 replay scaling (20 ep, replay=12.9k).
  7. ``full_dims``     — First-principles DEC-003 ablation: Stage 1 (10 ep) + Stage 2
                         (10 ep) with ``--full-dims`` (253 id + 383 expr vs. 170/350).
  8. ``genadapt2_15ep``— Staged 2-epoch GNM generator pre-adaptation + 15-ep Stage 2
                         with static Hero weights on 12 subjects.

  [Eval / --part eval or automatic at end of --part all — ~2.5h]
  9. Unified ``eval_encoder.py`` on unseen 4-subject FEED (N=500) & CelebA+FFHQ (N=300),
     SMIRK Table 2 fresh 5-epoch UNet probe, ``dafoe.mp4`` temporal jitter, 4x4 transfer
     grids, Vision-Lead OOD oracle checks (``prior5e4`` & ``flywheel``), and Vision-Dev #2:
     Hybrid Amortized + 15-Step Zero-FLAME TTO benchmark (``eval_hybrid_tto.py``).

Every step skips automatically if its expected output exists (unless ``--force``) and is
crash-isolated so a single failure never aborts the rest of the queue.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.env import resolve_project_paths


def parse_args() -> argparse.Namespace:
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--feed-merged-dir',
        type=Path,
        required=True,
        help='Path to merged 12-train / 4-val FEED dataset dir (with manifest.json)',
    )
    parser.add_argument(
        '--celeba-dir',
        type=Path,
        default=defaults['data_root'] / 'processed/celeba_ffhq_20k_v1',
        help='Path to CelebA+FFHQ replay/eval dataset dir',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=defaults['output_root'] / 'weekend_discovery',
        help='Directory where suite logs, evals, and summary report are written',
    )
    parser.add_argument(
        '--hero-ckpt',
        type=Path,
        default=defaults['output_root'] / 'stage2_contact_w100_lap150_10ep/best.pt',
        help='Locked 7-subject Hero checkpoint for baseline comparison & flywheel generation',
    )
    parser.add_argument(
        '--hero-12subj-ckpt',
        type=Path,
        default=defaults['output_root'] / 'stage2_hero_feed12subj_10ep/best.pt',
        help='Optional 12-subject Hero checkpoint (included in eval if it exists)',
    )
    parser.add_argument(
        '--oracle-dir',
        type=Path,
        default=defaults['output_root'] / 'oracle_ood_fit',
        help='Optional oracle_ood_fit dir for Vision-Lead OOD Check 4',
    )
    parser.add_argument(
        '--video',
        type=Path,
        default=defaults['smirk_repo'] / 'samples/dafoe.mp4',
        help='In-the-wild video path for temporal jitter benchmark (skipped if missing)',
    )
    parser.add_argument(
        '--part',
        choices=['all', 'gpu0', 'gpu1', 'eval'],
        default='all',
        help='Run all studies sequentially (all), split training across gpu0/gpu1, or run eval only',
    )
    parser.add_argument(
        '--gpu',
        type=str,
        default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
        help='CUDA_VISIBLE_DEVICES value (default: current env or 0)',
    )
    parser.add_argument('--flywheel-samples', type=int, default=4000)
    parser.add_argument('--eval-feed-samples', type=int, default=500)
    parser.add_argument('--eval-celeba-samples', type=int, default=300)
    parser.add_argument('--force', action='store_true', help='Re-run steps even if outputs already exist')
    parser.add_argument('--dry-run', action='store_true', help='Print planned commands and exit')
    return parser.parse_args()


def run_step(
    name: str,
    cmd: Sequence[str],
    expected_output: Path,
    log_dir: Path,
    env: Dict[str, str],
    *,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run one subprocess step with skip-if-exists, logging, and crash isolation."""
    if expected_output.is_file() and not force:
        print(f'[SKIP] {name} (exists: {expected_output})', flush=True)
        return {'name': name, 'status': 'skipped', 'output': str(expected_output), 'seconds': 0.0}

    cmd_str = ' '.join(str(c) for c in cmd)
    if dry_run:
        print(f'[DRY-RUN] {name}:\n  {cmd_str}\n  -> {expected_output}', flush=True)
        return {'name': name, 'status': 'dry_run', 'output': str(expected_output), 'seconds': 0.0}

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'{name}.log'
    print(f'[START] {name} -> log: {log_path}', flush=True)
    t0 = time.perf_counter()
    with log_path.open('w') as log_f:
        log_f.write(f'CMD: {cmd_str}\n\n')
        log_f.flush()
        proc = subprocess.run(
            [str(c) for c in cmd],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - t0
    ok = proc.returncode == 0 and expected_output.is_file()
    status = 'ok' if ok else 'failed'
    print(f'[{status.upper()}] {name} ({elapsed / 60.0:.1f} min, rc={proc.returncode})', flush=True)
    return {
        'name': name,
        'status': status,
        'returncode': int(proc.returncode),
        'output': str(expected_output),
        'log': str(log_path),
        'seconds': round(elapsed, 1),
    }


def _fmt(val: Any, spec: str = '.4f', default: str = 'n/a') -> str:
    if isinstance(val, (int, float)):
        return format(float(val), spec)
    return default


def _format_eval_table(title: str, json_path: Path) -> List[str]:
    if not json_path.is_file():
        return [f'### {title}', '', f'_Missing eval JSON: `{json_path}`_', '']
    payload = json.loads(json_path.read_text())
    rows = payload.get('results', [])
    lines = [
        f'### {title} (`N={payload.get("num_samples", "?")}`)',
        '',
        '| Model | Sil. IoU | Inner NME* | Face L1 | Mouth L1 | PSNR (dB) | ΔPSNR vs FLAME | AlexNet (blind) | 3D (mm) | Lip |ΔZ|/s | Lap (1e-6) |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in rows:
        pd = (r.get('paired_delta_vs_flame') or {}).get('psnr_db') or {}
        d_psnr = (
            f"{pd['mean_diff']:+.3f} ± {pd['ci95_half']:.3f}"
            if isinstance(pd.get('mean_diff'), (int, float))
            else 'ref'
        )
        m3 = r.get('mesh_3d') or {}
        lines.append(
            f"| `{r.get('label', '?')}` "
            f"| {_fmt(r.get('silhouette_iou'), '.4f')} "
            f"| {_fmt(r.get('inner_nme_mp'), '.4f')} "
            f"| {_fmt(r.get('recon_face_l1'), '.5f')} "
            f"| {_fmt(r.get('recon_mouth_l1'), '.5f')} "
            f"| {_fmt(r.get('psnr_db'), '.2f')} "
            f"| {d_psnr} "
            f"| {_fmt(r.get('alexnet_dist'), '.4f')} "
            f"| {_fmt(m3.get('mesh_to_flame_mean_mm'), '.2f')} "
            f"| {_fmt(m3.get('lip_z_shear_e3'), '.2f')} "
            f"| {_fmt(m3.get('mesh_laplacian_e6'), '.2f')} |"
        )
    lines.append('')
    return lines


def _format_table2_section(table2_json: Path) -> List[str]:
    if not table2_json.is_file():
        return ['### SMIRK Table 2 Fresh 5-Epoch UNet Probe', '', f'_Not generated: `{table2_json}`_', '']
    payload = json.loads(table2_json.read_text())
    lines = ['### SMIRK Table 2 Fresh 5-Epoch UNet Probe', '']
    for split_name, block in (payload.get('eval_results') or {}).items():
        lines.append(f"#### Split: `{split_name}`")
        lines.append('')
        lines.append('| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG ↓ | Mouth L1 ↓ | AlexNet (blind) ↓ | PSNR ↑ | SSIM ↑ |')
        lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
        for r in block.get('rows', []):
            lines.append(
                f"| `{r.get('label', '?')}` | {_fmt(r.get('face_l1'), '.5f')} | {_fmt(r.get('vgg_loss'), '.4f')} "
                f"| {_fmt(r.get('mouth_l1'), '.5f')} | {_fmt(r.get('alexnet_dist'), '.4f')} "
                f"| {_fmt(r.get('psnr_db'), '.2f')} | {_fmt(r.get('ssim'), '.4f')} |"
            )
        lines.append('')
    return lines


def write_summary(
    out_root: Path,
    step_records: List[Dict[str, Any]],
    feed_eval_json: Path,
    celeba_eval_json: Path,
    table2_json: Path,
    jitter_json: Path,
    vl_prior5_json: Path,
    vl_flywheel_json: Path,
    tto_json: Path,
) -> None:
    """Write WEEKEND_DISCOVERY_SUMMARY.md and weekend_discovery_summary.json."""
    summary_json = {
        'steps': step_records,
        'feed_eval_json': str(feed_eval_json),
        'celeba_eval_json': str(celeba_eval_json),
        'table2_json': str(table2_json),
        'jitter_json': str(jitter_json),
        'vl_prior5_json': str(vl_prior5_json),
        'vl_flywheel_json': str(vl_flywheel_json),
        'tto_json': str(tto_json),
    }
    (out_root / 'weekend_discovery_summary.json').write_text(json.dumps(summary_json, indent=2) + '\n')

    md: List[str] = [
        '# SMIRK-GNM Weekend Deep Discovery Summary',
        '',
        '## 1. Execution Status',
        '',
        '| Step | Status | Wall Time (min) | Log / Output |',
        '| --- | --- | ---: | --- |',
    ]
    for rec in step_records:
        md.append(
            f"| `{rec['name']}` | **{rec['status']}** | {rec['seconds'] / 60.0:.1f} | `{rec.get('log', rec['output'])}` |"
        )
    md.append('')
    md.append('## 2. Quantitative Comparisons')
    md.append('')
    md.extend(_format_eval_table('Unseen 4-Subject FEED Val (`ID_7, ID_8, ID_9, ID_10`)', feed_eval_json))
    md.extend(_format_eval_table('Held-Out CelebA+FFHQ Val (In-the-Wild)', celeba_eval_json))
    md.extend(_format_table2_section(table2_json))

    if jitter_json.is_file():
        jp = json.loads(jitter_json.read_text())
        md.append('### Temporal Stability (`dafoe.mp4`)')
        md.append('')
        md.append('| Model | Inner Jitter ↓ | Mouth Jitter ↓ | Render ΔL1 ↓ | GPU ms/fr |')
        md.append('| --- | ---: | ---: | ---: | ---: |')
        for r in jp.get('results', []):
            acc = r.get('jitter_accel_iod') or {}
            md.append(
                f"| `{r.get('label', '?')}` | {_fmt(acc.get('inner'), '.5f')} | {_fmt(acc.get('mouth'), '.5f')} "
                f"| {_fmt(r.get('render_temporal_l1'), '.5f')} | {_fmt(r.get('gpu_latency_ms'), '.2f')} |"
            )
        md.append('')

    if tto_json.is_file():
        tp = json.loads(tto_json.read_text())
        md.append(f"### Vision-Dev #2: Hybrid Amortized + {tp.get('steps', 15)}-Step Zero-FLAME TTO")
        md.append('')
        md.append('| Split | N | TTO ms/img | Inner NME* (blind) 0st → Kst | PSNR 0st → Kst (Δ) | Face L1 0st → Kst | Lip |ΔZ|/s 0st → Kst | Lap 0st → Kst | Expr L2 0st → Kst |')
        md.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        for sname, agg in (tp.get('splits') or {}).items():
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
        md.append('')

    for title, vpath in (
        ('OOD Oracle Coverage Check: `expr_prior=5e-4`', vl_prior5_json),
        ('OOD Oracle Coverage Check: `Wild-Expr Flywheel + prior=5e-4`', vl_flywheel_json),
    ):
        if vpath.is_file():
            vl = json.loads(vpath.read_text())
            md.append(f'### {title}')
            md.append('')
            c4 = vl.get('check4_ood_coverage') or {}
            if c4:
                md.append('```json')
                md.append(json.dumps(c4, indent=2)[:2000])
                md.append('```')
            else:
                md.append(f'See full diagnostics in `{vpath}`.')
            md.append('')

    report_path = out_root / 'WEEKEND_DISCOVERY_SUMMARY.md'
    report_path.write_text('\n'.join(md) + '\n')
    print(f'\nWrote final summary report to: {report_path}', flush=True)


def main() -> None:
    args = parse_args()
    defaults = resolve_project_paths()
    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir = out_root / 'logs'
    runs_root = defaults['output_root']

    env = os.environ.copy()
    env['TMPDIR'] = '/tmp'
    env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    env['PYTHONPATH'] = f"{REPO_ROOT / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(':')
    py = sys.executable

    s1_cfg = REPO_ROOT / 'configs/experiments/stage1_teacher_robust_aug.json'
    hero_cfg = REPO_ROOT / 'configs/experiments/stage2_contact_w100_lap150_10ep.json'
    midface_cfg = REPO_ROOT / 'configs/experiments/stage2_lip_nose_v2_10ep.json'

    ckpt_prior5 = runs_root / 'stage2_disc_prior5e4_12subj_10ep/best.pt'
    ckpt_huber = runs_root / 'stage2_disc_huber002_c150_l250_12subj_10ep/best.pt'
    ckpt_midface = runs_root / 'stage2_disc_midface_roi_12subj_10ep/best.pt'
    ckpt_cycle = runs_root / 'stage2_disc_cycle_hero_12subj_10ep/best.pt'
    ckpt_flywheel = runs_root / 'stage2_disc_flywheel_prior5e4_12subj_10ep/best.pt'
    ckpt_20ep = runs_root / 'stage2_disc_20ep_1to1_12subj/best.pt'
    ckpt_s1_full = runs_root / 'stage1_disc_full_dims_12subj_10ep/best.pt'
    ckpt_s2_full = runs_root / 'stage2_disc_full_dims_12subj_10ep/best.pt'
    ckpt_genadapt2 = runs_root / 'stage2_disc_genadapt2_15ep_12subj/best.pt'

    bank_path = out_root / 'expression_bank_feed12subj.pt'
    flywheel_dir = out_root / 'wild_expr_flywheel_v1'
    flywheel_merged_dir = out_root / 'feed12_plus_flywheel_manifest'

    records: List[Dict[str, Any]] = []
    run_gpu0 = args.part in ('all', 'gpu0')
    run_gpu1 = args.part in ('all', 'gpu1')
    run_eval = args.part in ('all', 'eval')

    if run_gpu0:
        # Study 1: OOD code-inflation cure (expr_prior_weight=5e-4)
        records.append(run_step(
            '01_train_prior5e4_12subj_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--expr-prior-weight', '5e-4',
                '--output-dir', ckpt_prior5.parent,
            ],
            ckpt_prior5, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 2: MediaPipe profile-outlier protection (Huber beta=0.02 + stronger contact/lap)
        records.append(run_step(
            '02_train_huber002_c150_l250_12subj_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--detail-huber-beta', '0.02',
                '--contact-weight', '150.0',
                '--laplacian-weight', '250.0',
                '--output-dir', ckpt_huber.parent,
            ],
            ckpt_huber, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 3: Zoomed midface ROI VGG+DINOv2 + zero_hint_midface
        records.append(run_step(
            '03_train_midface_roi_12subj_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', midface_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--output-dir', ckpt_midface.parent,
            ],
            ckpt_midface, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 4: Fixed expression bank + Hero vertex-transfer expression cycle
        records.append(run_step(
            '04a_build_expression_bank_12subj',
            [
                py, 'scripts/build_expression_bank.py',
                '--checkpoint', args.hero_ckpt,
                '--data-dir', args.feed_merged_dir,
                '--split', 'train',
                '--max-templates', '2000',
                '--output', bank_path,
            ],
            bank_path, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))
        records.append(run_step(
            '04b_train_cycle_hero_12subj_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--cycle-weight', '0.002',
                '--cycle-bank', bank_path,
                '--output-dir', ckpt_cycle.parent,
            ],
            ckpt_cycle, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 5 (Vision-Dev #1): Zero-FLAME Synthetic Wild-Extreme Expression Flywheel
        flywheel_gen_ckpt = args.hero_12subj_ckpt if args.hero_12subj_ckpt.is_file() else args.hero_ckpt
        records.append(run_step(
            '05a_generate_wild_expr_flywheel',
            [
                py, 'scripts/generate_wild_expr_flywheel.py',
                '--checkpoint', flywheel_gen_ckpt,
                '--feed-dir', args.feed_merged_dir,
                '--celeba-dir', args.celeba_dir,
                '--output-dir', flywheel_dir,
                '--merged-out-dir', flywheel_merged_dir,
                '--num-samples', str(args.flywheel_samples),
            ],
            flywheel_merged_dir / 'manifest.json', log_dir, env, force=args.force, dry_run=args.dry_run,
        ))
        records.append(run_step(
            '05b_train_flywheel_prior5e4_12subj_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', flywheel_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--expr-prior-weight', '5e-4',
                '--output-dir', ckpt_flywheel.parent,
            ],
            ckpt_flywheel, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

    if run_gpu1:
        # Study 6: Convergence horizon & 1:1 replay scaling (20 epochs, ~12.9k replay)
        records.append(run_step(
            '06_train_20ep_1to1_12subj',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '0',
                '--epochs', '20',
                '--output-dir', ckpt_20ep.parent,
            ],
            ckpt_20ep, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 7: Full GNM subspace ablation (DEC-003): Stage 1 + Stage 2 with --full-dims
        records.append(run_step(
            '07a_train_stage1_full_dims_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', s1_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--epochs', '10',
                '--full-dims',
                '--output-dir', ckpt_s1_full.parent,
            ],
            ckpt_s1_full, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))
        records.append(run_step(
            '07b_train_stage2_full_dims_10ep',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--resume', ckpt_s1_full,
                '--full-dims',
                '--output-dir', ckpt_s2_full.parent,
            ],
            ckpt_s2_full, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        # Study 8: Staged 2-epoch GNM generator pre-adaptation + 15-ep Stage 2 (static weights)
        records.append(run_step(
            '08_train_genadapt2_15ep_12subj',
            [
                py, 'scripts/train_encoder.py',
                '--config', hero_cfg,
                '--data-dir', args.feed_merged_dir,
                '--replay-data-dir', args.celeba_dir,
                '--replay-max-samples', '8000',
                '--adapt-generator-epochs', '2',
                '--adapt-generator-lr', '5e-5',
                '--epochs', '15',
                '--output-dir', ckpt_genadapt2.parent,
            ],
            ckpt_genadapt2, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

    feed_eval_json = out_root / 'eval_weekend_unseen_feed.json'
    celeba_eval_json = out_root / 'eval_weekend_celeba.json'
    table2_json = out_root / 'table2_weekend_fresh_unet.json'
    jitter_json = out_root / 'dafoe_weekend_jitter.json'
    vl_prior5_json = out_root / 'vision_lead_prior5e4/vision_lead_checks.json'
    vl_flywheel_json = out_root / 'vision_lead_flywheel/vision_lead_checks.json'
    tto_dir = out_root / 'hybrid_tto_benchmark'
    tto_json = tto_dir / 'tto_benchmark.json'

    if run_eval:
        all_candidates: List[Path] = [
            args.hero_ckpt,
            args.hero_12subj_ckpt,
            ckpt_prior5,
            ckpt_huber,
            ckpt_midface,
            ckpt_cycle,
            ckpt_flywheel,
            ckpt_20ep,
            ckpt_s2_full,
            ckpt_genadapt2,
        ]
        eval_ckpts = [p for p in all_candidates if args.dry_run or p.is_file()]

        if eval_ckpts:
            records.append(run_step(
                '09a_eval_unseen_feed',
                [
                    py, 'scripts/eval_encoder.py',
                    '--checkpoints', *[str(p) for p in eval_ckpts],
                    '--data-dir', args.feed_merged_dir,
                    '--split', 'val',
                    '--max-samples', str(args.eval_feed_samples),
                    '--out-json', feed_eval_json,
                ],
                feed_eval_json, log_dir, env, force=args.force, dry_run=args.dry_run,
            ))
            records.append(run_step(
                '09b_eval_celeba_ffhq',
                [
                    py, 'scripts/eval_encoder.py',
                    '--checkpoints', *[str(p) for p in eval_ckpts],
                    '--data-dir', args.celeba_dir,
                    '--split', 'val',
                    '--max-samples', str(args.eval_celeba_samples),
                    '--out-json', celeba_eval_json,
                ],
                celeba_eval_json, log_dir, env, force=args.force, dry_run=args.dry_run,
            ))

        # SMIRK Table 2 fresh 5-epoch UNet probe on top architectural hypotheses
        t2_ckpts = [
            p for p in (args.hero_ckpt, ckpt_prior5, ckpt_flywheel, ckpt_huber, ckpt_20ep)
            if args.dry_run or p.is_file()
        ]
        if t2_ckpts:
            records.append(run_step(
                '09c_table2_fresh_unet_probe',
                [
                    py, 'scripts/eval_smirk_table2_unet.py',
                    '--checkpoints', *[str(p) for p in t2_ckpts],
                    '--train-data-dir', args.feed_merged_dir,
                    '--replay-data-dir', args.celeba_dir,
                    '--eval-dirs', args.feed_merged_dir, args.celeba_dir,
                    '--max-train-samples', '4000',
                    '--max-replay-samples', '4000',
                    '--max-eval-samples', '300',
                    '--out-json', table2_json,
                ],
                table2_json, log_dir, env, force=args.force, dry_run=args.dry_run,
            ))

        # Temporal video jitter on dafoe.mp4
        jitter_ckpts = [
            p for p in (args.hero_ckpt, ckpt_prior5, ckpt_flywheel, ckpt_huber, ckpt_cycle, ckpt_20ep)
            if args.dry_run or p.is_file()
        ]
        if jitter_ckpts and (args.dry_run or args.video.is_file()):
            records.append(run_step(
                '09d_eval_video_jitter_dafoe',
                [
                    py, 'scripts/eval_video_jitter.py',
                    '--video', args.video,
                    '--checkpoints', *[str(p) for p in jitter_ckpts],
                    '--out-video', out_root / 'dafoe_weekend_compare.mp4',
                    '--out-keyframes', out_root / 'dafoe_weekend_keyframes.png',
                    '--out-json', jitter_json,
                ],
                jitter_json, log_dir, env, force=args.force, dry_run=args.dry_run,
            ))

        # 4x4 expression transfer grids
        for tag, ckpt in (
            ('flywheel_prior5e4', ckpt_flywheel),
            ('cycle_hero', ckpt_cycle),
            ('20ep_1to1', ckpt_20ep),
        ):
            if args.dry_run or ckpt.is_file():
                clay_out = out_root / f'transfer_4x4_{tag}_clay.png'
                recon_out = out_root / f'transfer_4x4_{tag}_recon.png'
                records.append(run_step(
                    f'09e_transfer_grid_{tag}',
                    [
                        py, 'scripts/make_expression_transfer_grid.py',
                        '--checkpoint', ckpt,
                        '--feed-dir', args.feed_merged_dir,
                        '--celeba-dir', args.celeba_dir,
                        '--out-clay-path', clay_out,
                        '--out-recon-path', recon_out,
                    ],
                    recon_out, log_dir, env, force=args.force, dry_run=args.dry_run,
                ))

        # Vision-Lead OOD code-inflation checks on prior5e4 & flywheel
        oracle_args = ['--oracle-dir', str(args.oracle_dir)] if (args.dry_run or args.oracle_dir.is_dir()) else []
        for tag, ckpt, vl_json in (
            ('prior5e4', ckpt_prior5, vl_prior5_json),
            ('flywheel', ckpt_flywheel, vl_flywheel_json),
        ):
            if args.dry_run or ckpt.is_file():
                records.append(run_step(
                    f'09f_vision_lead_{tag}',
                    [
                        py, 'scripts/run_vision_lead_checks.py',
                        '--checkpoint', ckpt,
                        '--feed-dir', args.feed_merged_dir,
                        *oracle_args,
                        '--out-dir', vl_json.parent,
                    ],
                    vl_json, log_dir, env, force=args.force, dry_run=args.dry_run,
                ))

        # Vision-Dev #2: Hybrid Amortized + 15-Step Zero-FLAME TTO benchmark
        records.append(run_step(
            '09g_hybrid_tto_benchmark',
            [
                py, 'scripts/eval_hybrid_tto.py',
                '--checkpoint', args.hero_ckpt,
                '--feed-dir', args.feed_merged_dir,
                '--celeba-dir', args.celeba_dir,
                '--out-dir', tto_dir,
                '--steps', '15',
            ],
            tto_json, log_dir, env, force=args.force, dry_run=args.dry_run,
        ))

        if not args.dry_run:
            write_summary(
                out_root,
                records,
                feed_eval_json,
                celeba_eval_json,
                table2_json,
                jitter_json,
                vl_prior5_json,
                vl_flywheel_json,
                tto_json,
            )


if __name__ == '__main__':
    main()
