"""Preprocess a folder of face images into 224x224 crops and MediaPipe landmarks for training."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.transform import estimate_transform, warp

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.env import git_metadata, resolve_project_paths

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
_WORKER_RUN_MEDIAPIPE: Any = None


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preprocessing."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True, help='Folder containing raw face images (e.g. CelebA)')
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination folder for crops, landmarks, and manifest.json')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--max-images', type=int, default=0, help='Optional cap on processed images (0 = all)')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Fraction of valid samples assigned to val split')
    parser.add_argument(
        '--split-by-folder',
        action='store_true',
        help='Group train/val splits by parent folder (subject/video ID) to prevent subject leakage',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Number of parallel CPU worker processes for MediaPipe/warping (e.g. 4-8 on multi-core servers)',
    )
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def discover_images(input_dir: Path) -> List[Path]:
    """Recursively list supported image files under ``input_dir`` in deterministic order."""
    return sorted(
        path for path in input_dir.rglob('*')
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def crop_with_mediapipe(
    image_path: Path,
    run_mediapipe: Any,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detect landmarks and warp the face to a 224x224 RGB crop matching SMIRK preprocessing."""
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return None
    landmarks = run_mediapipe(bgr)
    if landmarks is None:
        return None
    landmarks_2d = landmarks[:, :2]
    left, top = landmarks_2d.min(axis=0)
    right, bottom = landmarks_2d.max(axis=0)
    crop_size = int(((right - left + bottom - top) / 2.0) * 1.4)
    if crop_size < 16:
        return None

    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    src_pts = np.array([
        [center_x - crop_size / 2.0, center_y - crop_size / 2.0],
        [center_x - crop_size / 2.0, center_y + crop_size / 2.0],
        [center_x + crop_size / 2.0, center_y - crop_size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    transform = estimate_transform('similarity', src_pts, dst_pts)
    warped_bgr = warp(
        bgr, transform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE), preserve_range=True
    ).astype(np.uint8)
    warped_lm = (transform.params @ np.column_stack([landmarks_2d, np.ones(len(landmarks_2d))]).T).T[:, :2]
    return warped_bgr, warped_lm.astype(np.float32)


def _init_worker(smirk_repo_str: str) -> None:
    """Initialize one isolated MediaPipe FaceLandmarker per spawned worker process."""
    global _WORKER_RUN_MEDIAPIPE
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    cv2.setNumThreads(1)
    if smirk_repo_str not in sys.path:
        sys.path.insert(0, smirk_repo_str)
    # Upstream SMIRK's mediapipe helper resolves assets/face_landmarker.task relative to cwd.
    os.chdir(smirk_repo_str)
    from utils.mediapipe_utils import run_mediapipe

    _WORKER_RUN_MEDIAPIPE = run_mediapipe


def _process_candidate_worker(task: Tuple[int, str, str, str]) -> Optional[Dict[str, str]]:
    """Run MediaPipe cropping and save outputs for a single candidate image in a worker process."""
    idx, image_path_str, input_dir_str, output_dir_str = task
    image_path = Path(image_path_str)
    output_dir = Path(output_dir_str)
    result = crop_with_mediapipe(image_path, _WORKER_RUN_MEDIAPIPE)
    if result is None:
        return None
    warped_bgr, warped_lm = result
    sample_name = f'{idx:06d}_{image_path.stem}'
    crop_rel = f'crops/{sample_name}.png'
    lm_rel = f'landmarks/{sample_name}.npy'
    cv2.imwrite(str(output_dir / crop_rel), warped_bgr)
    np.save(output_dir / lm_rel, warped_lm)
    group_id = str(image_path.parent.relative_to(Path(input_dir_str)))
    return {
        'name': sample_name,
        'group': group_id,
        'crop': crop_rel,
        'landmarks': lm_rel,
    }


def main() -> None:
    """Crop raw face images, extract landmarks, and write ``manifest.json`` with train/val splits."""
    args = parse_args()
    smirk_repo = args.smirk_repo.resolve()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    candidates = discover_images(input_dir)
    if not candidates:
        raise SystemExit(f'No images found under {input_dir}')

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    if args.max_images > 0:
        candidates = candidates[:args.max_images]

    crops_dir = output_dir / 'crops'
    landmarks_dir = output_dir / 'landmarks'
    crops_dir.mkdir(parents=True, exist_ok=True)
    landmarks_dir.mkdir(parents=True, exist_ok=True)

    samples: List[Dict[str, str]] = []
    skipped = 0

    if args.workers <= 1:
        sys.path.insert(0, str(smirk_repo))
        os.chdir(smirk_repo)
        from utils.mediapipe_utils import run_mediapipe

        for idx, image_path in enumerate(candidates):
            result = crop_with_mediapipe(image_path, run_mediapipe)
            if result is None:
                skipped += 1
                continue
            warped_bgr, warped_lm = result
            sample_name = f'{idx:06d}_{image_path.stem}'
            crop_rel = f'crops/{sample_name}.png'
            lm_rel = f'landmarks/{sample_name}.npy'
            cv2.imwrite(str(output_dir / crop_rel), warped_bgr)
            np.save(output_dir / lm_rel, warped_lm)
            group_id = str(image_path.parent.relative_to(input_dir))
            samples.append({
                'name': sample_name,
                'group': group_id,
                'crop': crop_rel,
                'landmarks': lm_rel,
            })
            if len(samples) % 250 == 0:
                print(f'Processed {len(samples)} valid faces ({skipped} skipped)...', flush=True)
    else:
        tasks = [
            (idx, str(image_path), str(input_dir), str(output_dir))
            for idx, image_path in enumerate(candidates)
        ]
        # Spawn avoids fork-safety deadlocks with MediaPipe/TFLite C++ thread pools.
        ctx = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(str(smirk_repo),),
        ) as executor:
            for record in executor.map(_process_candidate_worker, tasks, chunksize=16):
                if record is None:
                    skipped += 1
                    continue
                samples.append(record)
                if len(samples) % 250 == 0:
                    print(f'Processed {len(samples)} valid faces ({skipped} skipped)...', flush=True)

    if not samples:
        raise SystemExit('No valid faces were detected in the input directory.')

    if args.split_by_folder:
        groups = sorted({record['group'] for record in samples})
        rng.shuffle(groups)
        val_group_count = max(1, int(round(len(groups) * args.val_ratio))) if len(groups) > 1 else 0
        val_groups = set(groups[:val_group_count])
        for record in samples:
            record['split'] = 'val' if record['group'] in val_groups else 'train'
    else:
        val_count = max(1, int(round(len(samples) * args.val_ratio))) if len(samples) > 1 else 0
        for idx, record in enumerate(samples):
            record['split'] = 'val' if idx < val_count else 'train'

    val_total = sum(1 for record in samples if record['split'] == 'val')
    manifest = {
        'git': git_metadata(REPO_ROOT),
        'seed': args.seed,
        'val_ratio': args.val_ratio,
        'split_by_folder': args.split_by_folder,
        'total_valid': len(samples),
        'total_skipped': skipped,
        'train_count': len(samples) - val_total,
        'val_count': val_total,
        'samples': samples,
    }
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(
        f'Prepared {len(samples)} samples '
        f'(train={manifest["train_count"]}, val={manifest["val_count"]}, skipped={skipped}) '
        f'in {output_dir}',
        flush=True,
    )


if __name__ == '__main__':
    main()
