"""Backfill historical SMIRK-GNM experiments and sync future runs into local MLflow.

Requires the ``MLFLOW_HOME`` environment variable to point to an existing directory.
Stores SQLite metadata in ``$MLFLOW_HOME/mlflow.db`` and artifacts in ``$MLFLOW_HOME/mlruns``.

Usage (on laptop or server):
    export MLFLOW_HOME="$HOME/mlflow_store"
    python scripts/sync_mlflow.py --backfill
    python scripts/sync_mlflow.py --ledger /path/to/outputs/experiment_runs.jsonl
    mlflow ui --backend-store-uri "sqlite:///$MLFLOW_HOME/mlflow.db" --default-artifact-root "$MLFLOW_HOME/mlruns"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_mlflow_home() -> Path:
    """Validate and return the ``MLFLOW_HOME`` directory; raise if unset or invalid."""
    raw = os.environ.get('MLFLOW_HOME', '').strip()
    if not raw:
        raise RuntimeError(
            'MLFLOW_HOME environment variable is not set. '
            'Create a directory (e.g., mkdir -p ~/mlflow_store) and export MLFLOW_HOME before running.'
        )
    path = Path(os.path.expandvars(raw)).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f'MLFLOW_HOME points to a non-existent directory: {path}. Create it first (mkdir -p).'
        )
    if not path.is_dir():
        raise NotADirectoryError(f'MLFLOW_HOME must be a directory, got file: {path}')
    return path

LABEL_ALIASES: Dict[str, str] = {
    'SMIRK-FLAME (baseline)': 'SMIRK-FLAME',
    'S1-Robust': 'stage1_teacher_robust_aug',
    'S2-RobustSem': 'stage2_from_s1robust_semantic',
    'S2-ContactLap': 'stage2_contact_w100_lap150_10ep',
    'stage2_contact_w100_10ep': 'stage2_contact_w100',
}


def _canonical_name(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def _flatten_numeric(prefix: str, obj: Any, out: Dict[str, float]) -> None:
    """Flatten nested numeric dicts into MLflow-safe metric keys."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out[prefix] = float(obj)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {'includes_zero', 'n'}:
                continue
            key = f'{prefix}.{k}' if prefix else str(k)
            _flatten_numeric(key, v, out)


def _load_configs(configs_dir: Path) -> Dict[str, Dict[str, Any]]:
    configs: Dict[str, Dict[str, Any]] = {}
    for p in sorted(configs_dir.glob('*.json')):
        cfg = json.loads(p.read_text())
        name = cfg.get('run_name', p.stem)
        configs[name] = cfg
    return configs


def _collect_historical_runs(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    """Aggregate hyperparameters, metrics, and figures across repo configs and local eval JSONs."""
    runs: Dict[str, Dict[str, Any]] = {}

    def _ensure(name: str) -> Dict[str, Any]:
        if name not in runs:
            runs[name] = {
                'params': {},
                'metrics': {},
                'tags': {'source': 'historical_backfill'},
                'artifacts': [],
                'step_metrics': {},
            }
        return runs[name]

    # 1. Committed experiment configs.
    for name, cfg in _load_configs(repo_root / 'configs' / 'experiments').items():
        rec = _ensure(name)
        for k, v in cfg.items():
            rec['params'][k] = str(v)
        rec['tags']['stage'] = str(cfg.get('stage', 'unknown'))
        rec['tags']['config_file'] = f'configs/experiments/{name}.json'

    # 2. Local eval_encoder JSONs (ablation ladder, causal, smooth, laplacian, contact, mesh3d).
    results_root = repo_root / 'docs' / 'results'
    for jp in sorted(results_root.rglob('eval_*.json')):
        if jp.name == 'eval_smirk_table2_unet.json':
            continue
        data = json.loads(jp.read_text())
        data_dir_str = str(data.get('data_dir', '')).lower()
        split_tag = 'feed' if 'feed' in data_dir_str or 'feed' in jp.stem else 'celeba'
        for row in data.get('results', []):
            name = _canonical_name(str(row.get('label', 'unknown')))
            rec = _ensure(name)
            if row.get('stage'):
                rec['tags']['stage'] = str(row['stage'])
            if row.get('epoch') is not None:
                rec['params'].setdefault('eval_epoch', str(row['epoch']))
            for metric_key in (
                'silhouette_iou', 'render_l1', 'render_grad_l1', 'inner_nme_mp',
                'recon_face_l1', 'recon_mouth_l1', 'psnr_db', 'ssim',
                'alexnet_dist', 'dinov2_sim', 'gpu_latency_ms',
            ):
                if isinstance(row.get(metric_key), (int, float)):
                    rec['metrics'][f'{split_tag}.{metric_key}'] = float(row[metric_key])
            if isinstance(row.get('region_nme_mp'), dict):
                _flatten_numeric(f'{split_tag}.nme', row['region_nme_mp'], rec['metrics'])
            if isinstance(row.get('mesh_3d'), dict):
                _flatten_numeric(f'{split_tag}.mesh3d', row['mesh_3d'], rec['metrics'])

    # 3. SMIRK Table 2 fresh 5-epoch UNet benchmark JSON.
    t2_path = results_root / 'smirk_benchmark' / 'eval_smirk_table2_unet.json'
    if t2_path.is_file():
        t2 = json.loads(t2_path.read_text())
        for split_name, payload in (t2.get('eval_results') or {}).items():
            split_tag = 'feed' if 'feed' in split_name.lower() else 'celeba'
            for row in payload.get('rows', []):
                name = _canonical_name(str(row.get('label', 'unknown')))
                rec = _ensure(name)
                for mk in ('face_l1', 'vgg_loss', 'mouth_l1', 'alexnet_dist', 'psnr_db', 'ssim'):
                    if isinstance(row.get(mk), (int, float)):
                        rec['metrics'][f'table2.{split_tag}.{mk}'] = float(row[mk])
        for label, hist in (t2.get('train_histories') or {}).items():
            name = _canonical_name(label)
            rec = _ensure(name)
            for ep_rec in hist:
                step = int(ep_rec['epoch'])
                rec['step_metrics'].setdefault(step, {})['table2.unet_train_total'] = float(ep_rec['train_total'])
                rec['step_metrics'][step]['table2.unet_train_l1'] = float(ep_rec['train_l1'])
                rec['step_metrics'][step]['table2.unet_train_vgg'] = float(ep_rec['train_vgg'])

    # 4. Temporal video jitter JSON (dafoe.mp4).
    jitter_path = results_root / 'research_exp' / 'dafoe_final_jitter.json'
    if jitter_path.is_file():
        jdata = json.loads(jitter_path.read_text())
        for row in jdata.get('results', []):
            name = _canonical_name(str(row.get('label', 'unknown')))
            rec = _ensure(name)
            if isinstance(row.get('render_temporal_l1'), (int, float)):
                rec['metrics']['dafoe.render_temporal_l1'] = float(row['render_temporal_l1'])
            if isinstance(row.get('gpu_latency_ms'), (int, float)):
                rec['metrics']['dafoe.gpu_latency_ms'] = float(row['gpu_latency_ms'])
            if isinstance(row.get('jitter_accel_iod'), dict):
                _flatten_numeric('dafoe.jitter', row['jitter_accel_iod'], rec['metrics'])

    # 5. Attach key curated PNG artifacts to matching runs.
    artifact_map = {
        'stage2_contact_w100_lap150_10ep': [
            results_root / 'research_exp' / 'contact_stage2_clay_compare.png',
            results_root / 'research_exp' / 'dafoe_final_compare_keyframes.png',
            results_root / 'research_exp' / 'transfer_final_4x4_clay.png',
            results_root / 'research_exp' / 'transfer_final_4x4_recon.png',
        ],
        'stage2_from_s1robust_semantic': [
            results_root / 'cv_upgrade' / 'ablation_progression_clay_boxes.png',
            results_root / 'research_exp' / 'contact_stage2_clay_compare.png',
        ],
        'stage1_teacher_celeba_5k_v2': [
            results_root / 'stage1_teacher_celeba_5k_v2' / 'val_epoch_0015.png',
            results_root / 'stage1_teacher_celeba_5k_v2' / 'demo_test_image1.png',
        ],
        'stage1_teacher_celeba_ffhq_20k': [
            results_root / 'stage1_teacher_celeba_ffhq_20k' / 'val_epoch_0015.png',
            results_root / 'stage1_teacher_celeba_ffhq_20k' / 'demo_test_image1.png',
        ],
        'stage2_selfsup_feed': [
            results_root / 'stage2_selfsup_feed' / 'val_epoch_0010.png',
            results_root / 'stage2_selfsup_feed' / 'test_image1.png',
        ],
    }
    for name, paths in artifact_map.items():
        if name in runs:
            runs[name]['artifacts'] = [p for p in paths if p.is_file()]

    return runs


def _upsert_mlflow_run(
    mlflow: Any,
    experiment_id: str,
    run_name: str,
    params: Dict[str, str],
    metrics: Dict[str, float],
    tags: Dict[str, str],
    step_metrics: Optional[Dict[int, Dict[str, float]]] = None,
    artifacts: Optional[Iterable[Path]] = None,
) -> str:
    """Create or update an MLflow run keyed by ``tags.smirk_gnm_run_key`` (idempotent)."""
    existing = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.smirk_gnm_run_key = '{run_name}'",
        max_results=1,
    )
    run_id = existing.iloc[0]['run_id'] if len(existing) > 0 else None
    with mlflow.start_run(run_id=run_id, experiment_id=experiment_id, run_name=run_name) as run:
        mlflow.set_tag('smirk_gnm_run_key', run_name)
        for tk, tv in tags.items():
            mlflow.set_tag(tk, str(tv))
        if run_id is None:
            for pk, pv in params.items():
                mlflow.log_param(pk, str(pv)[:250])
        for mk, mv in metrics.items():
            mlflow.log_metric(mk, float(mv))
        if step_metrics:
            for step, smap in sorted(step_metrics.items()):
                for mk, mv in smap.items():
                    mlflow.log_metric(mk, float(mv), step=int(step))
        if artifacts:
            for ap in artifacts:
                if ap.is_file():
                    mlflow.log_artifact(str(ap), artifact_path='figures')
        return run.info.run_id


def sync_ledger(mlflow: Any, experiment_id: str, ledger_path: Path) -> int:
    """Ingest future runs from ``experiment_runs.jsonl`` (plus per-epoch ``metrics.jsonl`` if present)."""
    count = 0
    for line in ledger_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        run_name = str(rec.get('run_name', 'unnamed'))
        params = {str(k): str(v) for k, v in (rec.get('hyperparameters') or {}).items()}
        metrics: Dict[str, float] = {}
        _flatten_numeric('val', rec.get('best_val_metrics') or {}, metrics)
        _flatten_numeric('replay', rec.get('best_replay_metrics') or {}, metrics)
        tags = {
            'source': 'experiment_runs_jsonl',
            'stage': str(rec.get('stage', 'unknown')),
            'status': str(rec.get('status', 'unknown')),
            'git_commit': str((rec.get('git') or {}).get('commit', ''))[:12],
        }
        step_metrics: Dict[int, Dict[str, float]] = {}
        run_dir = ledger_path.parent / run_name
        metrics_jsonl = run_dir / 'metrics.jsonl'
        if metrics_jsonl.is_file():
            for mline in metrics_jsonl.read_text().splitlines():
                if not mline.strip():
                    continue
                ep = json.loads(mline)
                s = int(ep['epoch'])
                step_metrics[s] = {}
                _flatten_numeric('train', ep.get('train') or {}, step_metrics[s])
                _flatten_numeric('val', ep.get('val') or {}, step_metrics[s])
        artifacts = sorted(run_dir.glob('val_epoch_*.png')) if run_dir.is_dir() else []
        _upsert_mlflow_run(mlflow, experiment_id, run_name, params, metrics, tags, step_metrics, artifacts)
        count += 1
    return count


def main() -> None:
    """Backfill historical runs and/or sync experiment_runs.jsonl into local MLflow."""
    mlflow_home = resolve_mlflow_home()
    default_db = mlflow_home / 'mlflow.db'
    default_artifacts = mlflow_home / 'mlruns'
    default_artifacts.mkdir(parents=True, exist_ok=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-uri', type=str, default=f'sqlite:///{default_db}')
    parser.add_argument('--artifact-root', type=Path, default=default_artifacts)
    parser.add_argument('--experiment', type=str, default='smirk-gnm')
    parser.add_argument('--backfill', action='store_true', help='Restore all historical runs from repo configs & docs/results/')
    parser.add_argument('--ledger', type=Path, default=None, help='Path to experiment_runs.jsonl to sync')
    args = parser.parse_args()

    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit('mlflow is not installed. Run: pip install mlflow') from exc

    mlflow.set_tracking_uri(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    exp_id = exp.experiment_id if exp is not None else mlflow.create_experiment(
        args.experiment, artifact_location=args.artifact_root.resolve().as_uri()
    )

    if args.backfill:
        hist = _collect_historical_runs(REPO_ROOT)
        for name, data in sorted(hist.items()):
            _upsert_mlflow_run(
                mlflow,
                exp_id,
                name,
                data['params'],
                data['metrics'],
                data['tags'],
                step_metrics=data['step_metrics'],
                artifacts=data['artifacts'],
            )
        print(f'Backfilled {len(hist)} historical runs into MLflow experiment "{args.experiment}".')

    if args.ledger is not None:
        n = sync_ledger(mlflow, exp_id, args.ledger.resolve())
        print(f'Synced {n} ledger runs from {args.ledger} into MLflow experiment "{args.experiment}".')

    if not args.backfill and args.ledger is None:
        parser.print_help()


if __name__ == '__main__':
    main()
