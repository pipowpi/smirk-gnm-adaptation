"""Lightweight, offline-safe structured experiment tracking for SMIRK-GNM.

Writes a per-run ``run_manifest.json`` inside ``output_dir`` and appends a compact
single-line JSON record to ``<output_root>/experiment_runs.jsonl`` so every
training run and hyperparameter sweep is automatically queryable without manual
Markdown transcription or external cloud dependencies.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _sanitize_value(val: Any, known_roots: Optional[Dict[str, Path]] = None) -> Any:
    """Convert Path/non-JSON objects cleanly and strip machine-specific absolute roots."""
    if isinstance(val, Path):
        resolved = val.resolve()
        if known_roots:
            for label, root in known_roots.items():
                try:
                    rel = resolved.relative_to(root.resolve())
                    return f'${label}/{rel.as_posix()}'
                except ValueError:
                    continue
        return resolved.name
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v, known_roots) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(v, known_roots) for v in val]
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return str(val)


def build_run_manifest(
    run_name: str,
    stage: str,
    git_info: Dict[str, Any],
    manifest_sha256: str,
    hyperparameters: Dict[str, Any],
    parameter_class: Dict[str, Any],
    targets: List[str],
    dataset_info: Dict[str, Any],
    status: str = 'running',
    best_epoch: Optional[int] = None,
    best_val_metrics: Optional[Dict[str, float]] = None,
    best_replay_metrics: Optional[Dict[str, float]] = None,
    artifacts: Optional[List[str]] = None,
    known_roots: Optional[Dict[str, Path]] = None,
) -> Dict[str, Any]:
    """Build a portable, machine-independent experiment manifest dictionary."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {
        'schema_version': '1.0',
        'run_name': run_name,
        'timestamp_utc': now_utc,
        'status': status,
        'stage': stage,
        'git': git_info,
        'manifest_sha256': manifest_sha256,
        'dataset': _sanitize_value(dataset_info, known_roots),
        'parameter_class': _sanitize_value(parameter_class, known_roots),
        'targets': list(targets),
        'hyperparameters': _sanitize_value(hyperparameters, known_roots),
        'best_epoch': best_epoch,
        'best_val_metrics': best_val_metrics,
        'best_replay_metrics': best_replay_metrics,
        'artifacts': list(artifacts) if artifacts else [],
    }


def write_run_manifest(output_dir: Path, manifest: Dict[str, Any]) -> Path:
    """Write ``run_manifest.json`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'run_manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    return path


def append_experiment_run(output_root: Path, manifest: Dict[str, Any]) -> Path:
    """Append a single-line JSON record to ``<output_root>/experiment_runs.jsonl``."""
    output_root.mkdir(parents=True, exist_ok=True)
    ledger = output_root / 'experiment_runs.jsonl'
    with ledger.open('a') as handle:
        handle.write(json.dumps(manifest) + '\n')
    return ledger
