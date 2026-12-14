"""Render a sortable Markdown or CSV summary table from experiment_runs.jsonl."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def load_runs(ledger_path: Path) -> List[Dict[str, Any]]:
    """Load experiment records from a JSONL ledger (keeping latest entry per run_name)."""
    by_name: Dict[str, Dict[str, Any]] = {}
    for line in ledger_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = f"{rec.get('run_name', 'unknown')}@{rec.get('timestamp_utc', '')}"
        by_name[rec.get('run_name', key)] = rec
    return list(by_name.values())


def format_markdown_table(runs: List[Dict[str, Any]]) -> str:
    """Format experiment runs as a compact Markdown comparison table."""
    header = (
        '| Run Name | Stage | Status | Best Ep | Val Total | Val Recon | Val LM | '
        'Contact / Lap | Zero-Hint / ROI | Git Commit |'
    )
    sep = '| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |'
    lines = [header, sep]
    for r in runs:
        hp = r.get('hyperparameters') or {}
        vm = r.get('best_val_metrics') or {}
        git_sha = (r.get('git') or {}).get('commit', 'n/a')[:7]
        cnt = hp.get('contact_weight', 0.0)
        lap = hp.get('laplacian_weight', 0.0)
        zh = 'yes' if hp.get('zero_hint_midface') else 'no'
        roi_p = hp.get('roi_perceptual_weight', 0.0)
        roi_s = hp.get('roi_semantic_weight', 0.0)
        val_tot = f"{vm['total']:.5f}" if 'total' in vm else 'n/a'
        val_rec = f"{vm['recon_l1']:.5f}" if 'recon_l1' in vm else 'n/a'
        val_lm = f"{vm['lm_mse']:.5f}" if 'lm_mse' in vm else 'n/a'
        lines.append(
            f"| `{r.get('run_name', 'n/a')}` | {r.get('stage', 'n/a')} | {r.get('status', 'n/a')} | "
            f"{r.get('best_epoch', 'n/a')} | {val_tot} | {val_rec} | {val_lm} | "
            f"{cnt:g} / {lap:g} | {zh} ({roi_p:g}/{roi_s:g}) | `{git_sha}` |"
        )
    return '\n'.join(lines)


def write_csv(runs: List[Dict[str, Any]], out_csv: Path) -> None:
    """Export flat experiment summary to CSV for spreadsheet/notebook analysis."""
    fieldnames = [
        'run_name', 'timestamp_utc', 'stage', 'status', 'git_commit', 'best_epoch',
        'val_total', 'val_recon_l1', 'val_lm_mse', 'val_lip_detail', 'val_scrunch',
        'contact_weight', 'laplacian_weight', 'zero_hint_midface',
        'roi_perceptual_weight', 'roi_semantic_weight', 'perceptual_weight', 'semantic_weight',
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in runs:
            hp = r.get('hyperparameters') or {}
            vm = r.get('best_val_metrics') or {}
            writer.writerow({
                'run_name': r.get('run_name'),
                'timestamp_utc': r.get('timestamp_utc'),
                'stage': r.get('stage'),
                'status': r.get('status'),
                'git_commit': (r.get('git') or {}).get('commit', '')[:7],
                'best_epoch': r.get('best_epoch'),
                'val_total': vm.get('total'),
                'val_recon_l1': vm.get('recon_l1'),
                'val_lm_mse': vm.get('lm_mse'),
                'val_lip_detail': vm.get('lip_detail'),
                'val_scrunch': vm.get('scrunch'),
                'contact_weight': hp.get('contact_weight', 0.0),
                'laplacian_weight': hp.get('laplacian_weight', 0.0),
                'zero_hint_midface': hp.get('zero_hint_midface', False),
                'roi_perceptual_weight': hp.get('roi_perceptual_weight', 0.0),
                'roi_semantic_weight': hp.get('roi_semantic_weight', 0.0),
                'perceptual_weight': hp.get('perceptual_weight', 0.0),
                'semantic_weight': hp.get('semantic_weight', 0.0),
            })


def main() -> None:
    """CLI entry point for rendering experiment_runs.jsonl."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True, help='Path to experiment_runs.jsonl')
    parser.add_argument('--stage', choices=['teacher', 'selfsup'], default=None)
    parser.add_argument('--sort-by', type=str, default=None, help='Sort by val metric key (e.g. recon_l1, total)')
    parser.add_argument('--out-csv', type=Path, default=None)
    args = parser.parse_args()

    runs = load_runs(args.ledger)
    if args.stage:
        runs = [r for r in runs if r.get('stage') == args.stage]
    if args.sort_by:
        runs.sort(key=lambda r: (r.get('best_val_metrics') or {}).get(args.sort_by, float('inf')))

    print(format_markdown_table(runs))
    if args.out_csv is not None:
        write_csv(runs, args.out_csv)
        print(f'\nSaved CSV to {args.out_csv}')


if __name__ == '__main__':
    main()
