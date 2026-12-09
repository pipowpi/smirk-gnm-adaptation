"""Extract uniformly sampled RGB frames from FEED subject videos (with optional Drive streaming).

Supports three workflows:
1. Local/server folder of subject subdirectories (``ID_1/*.mp4``, ``ID_2/*.mp4``, ...):
   ``python scripts/extract_feed_frames.py --input-dir /path/to/feed_raw --output-dir "$DATA_ROOT/raw/feed"``
2. Single subject folder (``ID_1/*.mp4``):
   ``python scripts/extract_feed_frames.py --input-dir /path/to/ID_1 --subject-id ID_1 --output-dir "$DATA_ROOT/raw/feed"``
3. Direct Google Drive file (``.zip``) or folder streaming with automatic cleanup (``--delete-raw``):
   ``python scripts/extract_feed_frames.py --gdrive-urls-file feed_urls.txt --output-dir "$DATA_ROOT/raw/feed" --delete-raw``
   where ``feed_urls.txt`` has one ``<subject_id> <gdrive_url_or_id>`` per line.

By default, skips ``tongue_*`` videos because GNM's ``hockey_mask`` excludes internal
tongue geometry, and uniformly samples ``--frames-per-video`` frames per MP4 into
``<output_dir>/<subject_id>/`` so ``prepare_dataset.py --split-by-folder`` creates
strictly subject-disjoint train/val splits.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import List, Sequence, Tuple

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv'}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for FEED frame extraction and optional Drive downloading."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=None, help='Local dir containing subject subdirs (ID_1/...) or MP4s')
    parser.add_argument('--subject-id', type=str, default=None, help='Explicit subject ID when --input-dir or --gdrive-url points to one subject')
    parser.add_argument('--gdrive-url', type=str, default=None, help='Google Drive file (.zip) or folder URL/ID for a single subject (requires gdown)')
    parser.add_argument(
        '--gdrive-urls-file',
        type=Path,
        default=None,
        help='Text file with "<subject_id> <gdrive_url_or_id>" per line for resumable stream-and-delete extraction',
    )
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination root (writes <output_dir>/<subject_id>/*.jpg)')
    parser.add_argument('--frames-per-video', type=int, default=50, help='Uniformly sampled frames to extract per video')
    parser.add_argument('--views', nargs='+', default=['C', 'L', 'R'], help='Camera view suffixes to include (e.g. C L R or C)')
    parser.add_argument('--include-tongue', action='store_true', help='Include tongue_em/tongue_rot videos (skipped by default for hockey_mask)')
    parser.add_argument('--jpeg-quality', type=int, default=95, help='Output JPEG quality (1-100)')
    parser.add_argument('--delete-raw', action='store_true', help='Delete downloaded raw archive/videos after extracting each subject')
    parser.add_argument('--overwrite', action='store_true', help='Re-extract subjects even if output frames already exist')
    return parser.parse_args()


def should_include_video(
    video_path: Path,
    allowed_views: Sequence[str],
    include_tongue: bool = False,
) -> bool:
    """Return True if a FEED video matches view and sequence filters."""
    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        return False
    stem = video_path.stem
    if not include_tongue and stem.lower().startswith('tongue'):
        return False
    if allowed_views:
        view_suffix = stem.rsplit('_', 1)[-1].upper()
        if view_suffix not in {v.upper() for v in allowed_views}:
            return False
    return True


def uniform_frame_indices(total_frames: int, target_count: int) -> List[int]:
    """Return ``min(total_frames, target_count)`` sorted, unique, uniformly spaced frame indices."""
    if total_frames <= 0 or target_count <= 0:
        return []
    if total_frames <= target_count:
        return list(range(total_frames))
    step = (total_frames - 1) / float(target_count - 1) if target_count > 1 else 0.0
    return sorted({int(round(i * step)) for i in range(target_count)})


def parse_gdrive_url(url: str) -> Tuple[str, str]:
    """Classify a Google Drive URL as ``('folder', url)`` or ``('file', file_id_or_url)``."""
    cleaned = url.strip()
    if '/folders/' in cleaned:
        return 'folder', cleaned
    match = re.search(r'/file/d/([A-Za-z0-9_-]+)', cleaned)
    if match:
        return 'file', match.group(1)
    match = re.search(r'[?&]id=([A-Za-z0-9_-]+)', cleaned)
    if match:
        return 'file', match.group(1)
    return 'file', cleaned


def parse_gdrive_urls_file(path: Path) -> List[Tuple[str, str]]:
    """Parse ``<subject_id> <gdrive_url_or_id>`` lines, ignoring comments and blanks."""
    entries: List[Tuple[str, str]] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f'{path}:{lineno}: expected "<subject_id> <url>", got {line!r}')
        entries.append((parts[0], parts[1]))
    return entries


def extract_subject_folder(
    subject_dir: Path,
    subject_id: str,
    output_dir: Path,
    frames_per_video: int,
    allowed_views: Sequence[str],
    include_tongue: bool,
    jpeg_quality: int,
    overwrite: bool,
) -> int:
    """Extract uniformly sampled JPEG frames from all matching videos in ``subject_dir``."""
    import cv2

    dest_dir = output_dir / subject_id
    if dest_dir.is_dir() and not overwrite:
        existing = list(dest_dir.glob('*.jpg'))
        if existing:
            print(f'Skipping {subject_id}: {len(existing)} frames already exist in {dest_dir}', flush=True)
            return len(existing)

    videos = sorted(
        path for path in subject_dir.rglob('*')
        if path.is_file() and should_include_video(path, allowed_views, include_tongue)
    )
    if not videos:
        print(f'Warning: no matching videos found under {subject_dir}', flush=True)
        return 0

    dest_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f'Warning: could not open video {video_path}, skipping', flush=True)
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = uniform_frame_indices(total_frames, frames_per_video)
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            out_file = dest_dir / f'{video_path.stem}_f{frame_idx:06d}.jpg'
            cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            saved += 1
        cap.release()

    print(
        f'Extracted {saved} frames from {len(videos)} videos for {subject_id} -> {dest_dir}',
        flush=True,
    )
    return saved


def unpack_matching_archives(
    staging_dir: Path,
    allowed_views: Sequence[str],
    include_tongue: bool,
) -> int:
    """Selectively unpack matching videos from downloaded zip/tar archives and remove the archive."""
    unpacked = 0
    for path in sorted(staging_dir.iterdir()):
        if not path.is_file():
            continue
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, 'r') as zf:
                for info in zf.infolist():
                    if info.is_dir() or '__MACOSX' in info.filename:
                        continue
                    member_path = Path(info.filename)
                    if not should_include_video(member_path, allowed_views, include_tongue):
                        continue
                    dest = staging_dir / member_path.name
                    with zf.open(info, 'r') as src, dest.open('wb') as dst:
                        shutil.copyfileobj(src, dst)
                    unpacked += 1
            path.unlink()
            print(f'Unpacked {unpacked} matching videos from {path.name} and removed archive', flush=True)
        elif tarfile.is_tarfile(path):
            with tarfile.open(path, 'r:*') as tf:
                for member in tf.getmembers():
                    if not member.isfile() or '__MACOSX' in member.name:
                        continue
                    member_path = Path(member.name)
                    if not should_include_video(member_path, allowed_views, include_tongue):
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    dest = staging_dir / member_path.name
                    with extracted, dest.open('wb') as dst:
                        shutil.copyfileobj(extracted, dst)
                    unpacked += 1
            path.unlink()
            print(f'Unpacked {unpacked} matching videos from {path.name} and removed archive', flush=True)
    return unpacked


def download_gdrive_source(
    url: str,
    staging_dir: Path,
    allowed_views: Sequence[str],
    include_tongue: bool,
) -> None:
    """Download a Google Drive file (e.g. ``ID_1.zip``) or folder via ``gdown``."""
    if shutil.which('gdown') is None:
        raise RuntimeError(
            'gdown is not installed. Install it with: pip install gdown '
            '(or use rclone for authenticated Drive transfers).'
        )
    staging_dir.mkdir(parents=True, exist_ok=True)
    kind, target = parse_gdrive_url(url)
    if kind == 'folder':
        cmd = ['gdown', '--folder', target, '-O', str(staging_dir)]
    else:
        cmd = ['gdown', '--continue', target, '-O', f'{staging_dir}/']
    print(f'Running: {" ".join(cmd)}', flush=True)
    subprocess.run(cmd, check=True)
    if kind == 'file':
        unpack_matching_archives(staging_dir, allowed_views, include_tongue)


def main() -> None:
    """Run FEED frame extraction from local directories or Google Drive files/folders."""
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0

    if args.gdrive_urls_file is not None or args.gdrive_url is not None:
        if args.gdrive_urls_file is not None:
            subjects = parse_gdrive_urls_file(args.gdrive_urls_file.resolve())
        else:
            subject_id = args.subject_id or 'ID_1'
            subjects = [(subject_id, str(args.gdrive_url))]

        staging_root = output_dir / '_tmp_download'
        for subject_id, url in subjects:
            dest_dir = output_dir / subject_id
            if dest_dir.is_dir() and not args.overwrite and list(dest_dir.glob('*.jpg')):
                count = len(list(dest_dir.glob('*.jpg')))
                print(f'Skipping {subject_id}: {count} frames already extracted.', flush=True)
                total_saved += count
                continue

            stage_dir = staging_root / subject_id
            try:
                download_gdrive_source(url, stage_dir, args.views, args.include_tongue)
                total_saved += extract_subject_folder(
                    stage_dir,
                    subject_id,
                    output_dir,
                    args.frames_per_video,
                    args.views,
                    args.include_tongue,
                    args.jpeg_quality,
                    args.overwrite,
                )
            finally:
                if args.delete_raw and stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    print(f'Cleaned up temporary raw videos in {stage_dir}', flush=True)

        if args.delete_raw and staging_root.exists() and not any(staging_root.iterdir()):
            staging_root.rmdir()
        print(f'Done. Total extracted frames across {len(subjects)} subjects: {total_saved}', flush=True)
        return

    if args.input_dir is None:
        raise SystemExit('Provide --input-dir, --gdrive-url, or --gdrive-urls-file.')

    input_dir = args.input_dir.resolve()
    direct_videos = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    if direct_videos:
        subject_id = args.subject_id or input_dir.name
        total_saved += extract_subject_folder(
            input_dir,
            subject_id,
            output_dir,
            args.frames_per_video,
            args.views,
            args.include_tongue,
            args.jpeg_quality,
            args.overwrite,
        )
    else:
        subject_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith('.'))
        if not subject_dirs:
            raise SystemExit(f'No videos or subject subdirectories found under {input_dir}')
        for sub_dir in subject_dirs:
            total_saved += extract_subject_folder(
                sub_dir,
                sub_dir.name,
                output_dir,
                args.frames_per_video,
                args.views,
                args.include_tongue,
                args.jpeg_quality,
                args.overwrite,
            )

    print(f'Done. Total extracted frames: {total_saved}', flush=True)


if __name__ == '__main__':
    main()
