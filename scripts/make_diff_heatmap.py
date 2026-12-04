"""Generate a 4-column FLAME vs. GNM signed render diff and reconstruction abs diff heatmap."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.heatmap import build_diff_heatmap


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for the FLAME vs. GNM error heatmap generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run-dir',
        type=Path,
        required=True,
        help='Directory containing sample subfolders',
    )
    parser.add_argument(
        '--gain',
        type=float,
        default=6.0,
        help='Error amplification factor',
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help='Output PNG path (default: <run-dir>/diff_heatmap.png)',
    )
    return parser.parse_args()


def main() -> None:
    """Generate the 4-column FLAME vs. GNM error heatmap PNG for a run directory."""
    args = parse_args()
    try:
        output_path = build_diff_heatmap(args.run_dir, gain=args.gain, output_path=args.out)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print('Saved:', output_path)


if __name__ == '__main__':
    main()
