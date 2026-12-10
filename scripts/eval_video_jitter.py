"""Temporal stability (jitter) benchmark and side-by-side clay video generator.

Evaluates baseline SMIRK-FLAME and one or more trained ``GNMEncoder`` checkpoints
frame-by-frame on an in-the-wild video (e.g. ``dafoe.mp4``), computing:
- Inter-ocular-normalized 2D landmark velocity ``||lm_t - lm_{t-1}|| / IOD``
- Inter-ocular-normalized 2D landmark acceleration (jitter)
  ``||lm_{t+1} - 2 lm_t + lm_{t-1}|| / IOD`` across inner face (17..67),
  brows (17..26), eyes (36..47), and mouth (48..67)
- Frame-to-frame clay render temporal L1 smoothness inside the face mask
- Pure GPU inference latency (ms/frame)

Also exports a labeled side-by-side MP4 video and a 4-frame keyframe contact sheet
PNG for direct visual inspection in reports and presentations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))

from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.env import git_metadata, resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    ensure_numpy2_flame_compat,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)

JITTER_REGIONS: Tuple[Tuple[str, slice], ...] = (
    ('inner', slice(17, 68)),
    ('brows', slice(17, 27)),
    ('eyes', slice(36, 48)),
    ('mouth', slice(48, 68)),
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for temporal video jitter evaluation."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True, help='Input video path (e.g. samples/dafoe.mp4)')
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoint paths (e.g. S1-Robust and S2-RobustSem best.pt)',
    )
    parser.add_argument(
        '--labels',
        type=str,
        nargs='*',
        default=None,
        help='Optional short display labels matching --checkpoints',
    )
    parser.add_argument('--max-frames', type=int, default=150, help='Maximum video frames to process (0 = all)')
    parser.add_argument('--out-video', type=Path, required=True, help='Output side-by-side labeled clay MP4 path')
    parser.add_argument('--out-json', type=Path, default=None, help='Optional JSON path for temporal jitter metrics')
    parser.add_argument(
        '--out-keyframes',
        type=Path,
        default=None,
        help='Optional PNG contact sheet path (defaults to <out-video stem>_keyframes.png)',
    )
    parser.add_argument('--num-keyframes', type=int, default=4, help='Number of evenly spaced frames in keyframe sheet')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    return parser.parse_args()


def resolve_flame_model_path(smirk_repo: Path, explicit: Optional[Path]) -> Path:
    """Prefer baseline SMIRK generic_model.pkl, falling back to generic_model_numpy.pkl."""
    if explicit is not None:
        return explicit.resolve()
    baseline = smirk_repo / 'assets/FLAME2020/generic_model.pkl'
    if baseline.is_file():
        return baseline
    fallback = smirk_repo / 'assets/FLAME2020/generic_model_numpy.pkl'
    return fallback if fallback.is_file() else baseline


def compute_temporal_jitter_metrics(
    landmarks_seq: np.ndarray,
    frame_indices: Sequence[int],
) -> Dict[str, Any]:
    """Compute IOD-normalized landmark velocity and second-order acceleration (jitter).

    Only consecutive frame pairs ``(f[i] - f[i-1] == 1)`` and consecutive triplets
    ``(f[i+1] - f[i] == 1 and f[i] - f[i-1] == 1)`` are included so dropped face
    detections never inject artificial jumps.
    """
    arr = np.asarray(landmarks_seq, dtype=np.float64)
    idx = np.asarray(frame_indices, dtype=np.int64)
    if arr.ndim != 3 or arr.shape[1] < 68 or arr.shape[2] != 2:
        raise ValueError(f'Expected landmarks shape (T, 68, 2), got {arr.shape}')
    if len(idx) != arr.shape[0]:
        raise ValueError(f'Length mismatch: {len(idx)} frame_indices vs {arr.shape[0]} frames')

    iod = np.linalg.norm(arr[:, 36, :] - arr[:, 45, :], axis=-1)
    iod = np.maximum(iod, 1e-4)

    vel_mask = (idx[1:] - idx[:-1]) == 1 if len(idx) >= 2 else np.zeros((0,), dtype=bool)
    acc_mask = (
        ((idx[2:] - idx[1:-1]) == 1) & ((idx[1:-1] - idx[:-2]) == 1)
        if len(idx) >= 3
        else np.zeros((0,), dtype=bool)
    )

    vel_out: Dict[str, float] = {}
    acc_out: Dict[str, float] = {}
    p95_acc_out: Dict[str, float] = {}

    if np.any(vel_mask):
        vel_diff = np.linalg.norm(arr[1:] - arr[:-1], axis=-1)[vel_mask]
        vel_iod = iod[1:][vel_mask, None]
        vel_norm = vel_diff / vel_iod
        for name, slc in JITTER_REGIONS:
            vel_out[name] = float(vel_norm[:, slc].mean())
    else:
        for name, _ in JITTER_REGIONS:
            vel_out[name] = 0.0

    if np.any(acc_mask):
        acc_diff = np.linalg.norm(arr[2:] - 2.0 * arr[1:-1] + arr[:-2], axis=-1)[acc_mask]
        acc_iod = iod[1:-1][acc_mask, None]
        acc_norm = acc_diff / acc_iod
        for name, slc in JITTER_REGIONS:
            per_frame = acc_norm[:, slc].mean(axis=-1)
            acc_out[name] = float(per_frame.mean())
            p95_acc_out[name] = float(np.percentile(per_frame, 95))
    else:
        for name, _ in JITTER_REGIONS:
            acc_out[name] = 0.0
            p95_acc_out[name] = 0.0

    return {
        'valid_frames': int(arr.shape[0]),
        'consecutive_pairs': int(vel_mask.sum()),
        'consecutive_triplets': int(acc_mask.sum()),
        'velocity_iod': vel_out,
        'jitter_accel_iod': acc_out,
        'jitter_p95_iod': p95_acc_out,
    }


def format_jitter_markdown_table(rows: List[Dict[str, Any]]) -> str:
    """Format temporal jitter benchmark results as a Markdown comparison table."""
    header = (
        '| Model | Inner Jitter (↓) | Brow Jitter (↓) | Mouth Jitter (↓) | '
        'Inner P95 Jitter (↓) | Inner Vel. | Render ΔL1 (↓) | GPU ms/frame |'
    )
    sep = '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'
    lines = [header, sep]
    for row in rows:
        acc = row['jitter_accel_iod']
        p95 = row['jitter_p95_iod']
        vel = row['velocity_iod']
        lines.append(
            f"| {row['label']} | {acc['inner']:.5f} | {acc['brows']:.5f} | {acc['mouth']:.5f} | "
            f"{p95['inner']:.5f} | {vel['inner']:.5f} | {row['render_temporal_l1']:.5f} | "
            f"{row['gpu_latency_ms']:.2f} |"
        )
    return '\n'.join(lines)


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to ``(H, W, 3)`` uint8 RGB array."""
    return (img.detach().cpu().permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)


def compose_labeled_strip(
    tiles: Sequence[np.ndarray],
    headers: Sequence[str],
    frame_idx: int,
    header_height: int = 28,
) -> np.ndarray:
    """Compose one labeled horizontal RGB video frame strip."""
    tile_h, tile_w = tiles[0].shape[:2]
    canvas = Image.new('RGB', (len(tiles) * tile_w, header_height + tile_h), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for col_idx, (tile, title) in enumerate(zip(tiles, headers)):
        x0 = col_idx * tile_w
        label = f'{title} (f={frame_idx})' if col_idx == 0 else title
        draw.text((x0 + 8, 7), label, fill=(240, 240, 245))
        canvas.paste(Image.fromarray(tile), (x0, header_height))
    return np.asarray(canvas)


def crop_video_frame_mediapipe(bgr: np.ndarray, run_mediapipe_fn: Any) -> Optional[np.ndarray]:
    """Crop a video frame to 224x224 float32 RGB using MediaPipe face landmarks."""
    import cv2
    from skimage.transform import estimate_transform, warp

    kpt = run_mediapipe_fn(bgr)
    if kpt is None:
        return None
    kpt_xy = kpt[:, :2]
    left, right = float(kpt_xy[:, 0].min()), float(kpt_xy[:, 0].max())
    top, bottom = float(kpt_xy[:, 1].min()), float(kpt_xy[:, 1].max())
    old_size = (right - left + bottom - top) / 2.0
    if old_size < 4.0:
        return None
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old_size * 1.4)
    src_pts = np.array([
        [center[0] - size / 2.0, center[1] - size / 2.0],
        [center[0] - size / 2.0, center[1] + size / 2.0],
        [center[0] + size / 2.0, center[1] - size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    tform = estimate_transform('similarity', src_pts, dst_pts)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cropped = warp(rgb, tform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE)).astype(np.float32)
    return cropped


def main() -> None:
    """Run temporal jitter benchmark and generate side-by-side clay comparison video."""
    args = parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but no GPU is available')
    device = torch.device(args.device)

    smirk_repo = args.smirk_repo.resolve()
    gnm_repo = args.gnm_repo.resolve()
    bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)
    ensure_numpy2_flame_compat()

    import cv2
    import timm
    from gnm.shape import gnm_pytorch
    import src.smirk_encoder as smirk_enc
    from src.FLAME.FLAME import FLAME
    from src.renderer.renderer import Renderer
    from src.renderer.util import batch_orth_proj
    from utils.mediapipe_utils import run_mediapipe
    from smirk_gnm.gnm_encoder import GNMEncoder
    from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

    def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
        model = timm.create_model(name, pretrained=False, features_only=True)
        return model, model.feature_info[-1]['num_chs']

    smirk_enc.create_backbone = offline_backbone

    video_path = args.video.resolve()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Could not open video: {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.0 or not np.isfinite(fps):
        fps = 25.0

    cropped_frames: List[np.ndarray] = []
    valid_indices: List[int] = []
    raw_idx = 0
    while True:
        if args.max_frames > 0 and raw_idx >= args.max_frames:
            break
        ok, bgr = cap.read()
        if not ok:
            break
        cropped = crop_video_frame_mediapipe(bgr, run_mediapipe)
        if cropped is not None:
            cropped_frames.append(cropped)
            valid_indices.append(raw_idx)
        raw_idx += 1
    cap.release()
    if len(cropped_frames) < 3:
        raise RuntimeError(f'Need at least 3 valid face frames in {video_path}, found {len(cropped_frames)}')
    print(f'Extracted {len(cropped_frames)}/{raw_idx} valid face crops from {video_path} ({fps:.1f} fps)', flush=True)

    smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
    teacher_encoder = smirk_enc.SmirkEncoder().to(device).eval()
    enc_weights = {
        key[len('smirk_encoder.'):]: val
        for key, val in smirk_ckpt.items()
        if key.startswith('smirk_encoder.')
    }
    teacher_encoder.load_state_dict(enc_weights, strict=True)
    flame = FLAME(flame_model_path=str(resolve_flame_model_path(smirk_repo, args.flame_model))).to(device).eval()
    flame_renderer = Renderer().to(device).eval()

    gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(device).eval()
    landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
    preload_gnm_landmarks_on_device(gnm, landmark_type, device)
    gnm_renderer = GNMRenderer(gnm).to(device).eval()
    default_camera = compute_neutral_camera(gnm, gnm_renderer.vertex_ids)

    labels: List[str] = []
    encoders: List[torch.nn.Module] = []
    for idx, ckpt_path in enumerate(args.checkpoints):
        resolved = ckpt_path.resolve()
        ckpt = load_torch_checkpoint(resolved)
        restrict = bool(ckpt.get('restrict_facial_dims', True))
        init_cam = ckpt.get('initial_camera', default_camera).to(device)
        enc = GNMEncoder(gnm, init_cam, restrict_facial_dims=restrict).to(device).eval()
        enc.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)
        encoders.append(enc)
        if args.labels and idx < len(args.labels):
            labels.append(args.labels[idx])
        else:
            labels.append(resolved.parent.name if resolved.name in {'best.pt', 'latest.pt'} else resolved.stem)

    model_names = ['SMIRK-FLAME (baseline)'] + labels
    headers = ['Input', 'SMIRK-FLAME'] + labels
    landmarks_by_model: Dict[str, List[np.ndarray]] = {name: [] for name in model_names}
    prev_render_by_model: Dict[str, Optional[torch.Tensor]] = {name: None for name in model_names}
    render_l1_sum: Dict[str, float] = {name: 0.0 for name in model_names}
    render_l1_count: Dict[str, int] = {name: 0 for name in model_names}
    gpu_time_by_model: Dict[str, float] = {name: 0.0 for name in model_names}
    timed_frames = 0

    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    rendered_strips: List[np.ndarray] = []
    ndc_xy = torch.tensor([1.0, -1.0], device=device)

    with torch.no_grad():
        for seq_pos, (cropped, orig_idx) in enumerate(zip(cropped_frames, valid_indices)):
            img = torch.from_numpy(cropped).permute(2, 0, 1).unsqueeze(0).to(device)
            is_consecutive = seq_pos > 0 and (valid_indices[seq_pos] - valid_indices[seq_pos - 1] == 1)
            row_tiles = [tensor_to_uint8(img[0])]

            # Baseline SMIRK-FLAME
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            flame_params = teacher_encoder(img)
            flame_out = flame(flame_params)
            flame_render = flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']
            flame_lm = batch_orth_proj(flame_out['landmarks_fan_3d'], flame_params['cam'])[..., :2] * ndc_xy
            if device.type == 'cuda':
                torch.cuda.synchronize()
            if seq_pos > 0:
                gpu_time_by_model[model_names[0]] += time.perf_counter() - t0
                timed_frames += 1

            landmarks_by_model[model_names[0]].append(flame_lm[0].cpu().numpy())
            if is_consecutive and prev_render_by_model[model_names[0]] is not None:
                prev_r = prev_render_by_model[model_names[0]]
                mask = ((flame_render.abs().sum(dim=1, keepdim=True) > 0) | (prev_r.abs().sum(dim=1, keepdim=True) > 0)).float()
                denom = (mask.sum() * 3.0).clamp_min(1.0)
                render_l1_sum[model_names[0]] += float(((flame_render - prev_r).abs() * mask).sum().item() / denom.item())
                render_l1_count[model_names[0]] += 1
            prev_render_by_model[model_names[0]] = flame_render.clone()
            row_tiles.append(tensor_to_uint8(flame_render[0]))

            # GNM checkpoints
            for label, enc in zip(labels, encoders):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                params = enc(img)
                gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
                verts, lm_3d = gnm.vertices_and_landmarks(landmark_type, **gnm_inputs)
                gnm_out = gnm_renderer(verts, params['camera'], landmarks=lm_3d)
                gnm_render = gnm_out['rendered_img']
                gnm_lm = gnm_out['landmarks']
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                if seq_pos > 0:
                    gpu_time_by_model[label] += time.perf_counter() - t0

                landmarks_by_model[label].append(gnm_lm[0].cpu().numpy())
                if is_consecutive and prev_render_by_model[label] is not None:
                    prev_r = prev_render_by_model[label]
                    mask = ((gnm_render.abs().sum(dim=1, keepdim=True) > 0) | (prev_r.abs().sum(dim=1, keepdim=True) > 0)).float()
                    denom = (mask.sum() * 3.0).clamp_min(1.0)
                    render_l1_sum[label] += float(((gnm_render - prev_r).abs() * mask).sum().item() / denom.item())
                    render_l1_count[label] += 1
                prev_render_by_model[label] = gnm_render.clone()
                row_tiles.append(tensor_to_uint8(gnm_render[0]))

            strip_rgb = compose_labeled_strip(row_tiles, headers, orig_idx)
            if writer is None:
                h, w = strip_rgb.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(str(args.out_video), fourcc, fps, (w, h))
            writer.write(cv2.cvtColor(strip_rgb, cv2.COLOR_RGB2BGR))
            rendered_strips.append(strip_rgb)

    if writer is not None:
        writer.release()

    # Save evenly spaced keyframe contact sheet for easy visual inspection
    keyframe_path = args.out_keyframes or args.out_video.with_name(f'{args.out_video.stem}_keyframes.png')
    k_count = min(max(1, args.num_keyframes), len(rendered_strips))
    k_indices = [int(round(v)) for v in np.linspace(0, len(rendered_strips) - 1, k_count)]
    sheet = np.concatenate([rendered_strips[i] for i in k_indices], axis=0)
    Image.fromarray(sheet).save(keyframe_path)

    rows: List[Dict[str, Any]] = []
    for name in model_names:
        seq_arr = np.stack(landmarks_by_model[name], axis=0)
        stats = compute_temporal_jitter_metrics(seq_arr, valid_indices)
        stats['label'] = name
        stats['render_temporal_l1'] = render_l1_sum[name] / max(1, render_l1_count[name])
        stats['gpu_latency_ms'] = (gpu_time_by_model[name] / max(1, timed_frames)) * 1000.0
        rows.append(stats)

    print('\n' + format_jitter_markdown_table(rows) + '\n', flush=True)
    print(f'Saved side-by-side clay video to {args.out_video}', flush=True)
    print(f'Saved {k_count}-frame keyframe contact sheet to {keyframe_path}', flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'git': git_metadata(REPO_ROOT),
            'video': str(video_path),
            'fps': fps,
            'frames_processed': len(cropped_frames),
            'results': rows,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + '\n')
        print(f'Saved temporal jitter JSON to {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
