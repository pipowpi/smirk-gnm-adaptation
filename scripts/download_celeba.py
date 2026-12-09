"""Download a reproducible subset of CelebA images from Hugging Face for Stage 1 training."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.env import git_metadata

DEFAULT_DATASET_ID = 'flwrlabs/celeba'


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for CelebA streaming download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination directory for downloaded JPEG images')
    parser.add_argument('--dataset-id', type=str, default=DEFAULT_DATASET_ID, help='Hugging Face dataset identifier')
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--revision', type=str, default=None, help='Optional Hugging Face dataset commit hash to pin')
    parser.add_argument('--max-images', type=int, default=5000, help='Maximum number of images to save')
    parser.add_argument('--jpeg-quality', type=int, default=95)
    return parser.parse_args()


def main() -> None:
    """Stream CelebA images to disk and record a ``download_manifest.json`` provenance file."""
    args = parse_args()
    if args.max_images <= 0:
        raise ValueError(f'--max-images must be positive, got {args.max_images}')

    # Prevent upstream SMIRK's top-level datasets/ folder from shadowing Hugging Face datasets.
    sys.path = [p for p in sys.path if not (Path(p) / 'datasets' / 'base_dataset.py').is_file()]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            f'Failed to import Hugging Face "datasets" ({exc}). Install it with: pip install datasets'
        ) from exc

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = {'split': args.split, 'streaming': True}
    if args.revision is not None:
        load_kwargs['revision'] = args.revision
    dataset = load_dataset(args.dataset_id, **load_kwargs)

    saved = 0
    for idx, sample in enumerate(dataset):
        if saved >= args.max_images:
            break
        image = sample['image'].convert('RGB')
        image.save(output_dir / f'{idx:06d}.jpg', quality=args.jpeg_quality)
        saved += 1
        if saved % 500 == 0 or saved == args.max_images:
            print(f'Saved {saved}/{args.max_images} images to {output_dir}', flush=True)

    manifest = {
        'git': git_metadata(REPO_ROOT),
        'dataset_id': args.dataset_id,
        'split': args.split,
        'revision': args.revision,
        'saved_images': saved,
        'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Done. Manifest written to {output_dir / "download_manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
