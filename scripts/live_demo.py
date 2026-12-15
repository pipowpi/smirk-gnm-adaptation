"""Interactive live demo for SMIRK-GNM on arbitrary internet URLs or local photos.

Loads SMIRK-FLAME and any number of trained ``GNMEncoder`` checkpoints once onto
GPU, then serves either:
1. A zero-dependency local web UI (``--port 7860``, ideal via ``ssh -L 7860:localhost:7860``)
   accepting pasted image URLs, drag-and-drop file uploads, or pre-loaded fallback samples.
2. One-shot CLI mode (``--image <url_or_path> --out-path <png>``) or an interactive
   terminal loop (``--interactive``).

Every run crops the face via MediaPipe, runs all loaded models side-by-side (3D Clay +
RGB Recon), reports per-model GPU latency in ms, and saves the stitched comparison PNG.
"""
from __future__ import annotations

import argparse
import base64
import copy
import html
import io
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'src'))
sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from make_comparison_gallery import (
    annotate_clay_callout_boxes,
    annotate_row_badge,
    compose_labeled_gallery,
    resolve_flame_model_path,
    tensor_to_uint8,
)
from smirk_gnm.clay_adapter import ClayAdapter
from smirk_gnm.constants import SMIRK_IMAGE_SIZE
from smirk_gnm.dataset import build_gnm_masked_input, mediapipe_to_68
from smirk_gnm.env import resolve_project_paths
from smirk_gnm.runtime import (
    bootstrap_external_repos,
    create_face_hull_mask,
    ensure_numpy2_flame_compat,
    load_frozen_smirk_generator,
    load_torch_checkpoint,
    preload_gnm_landmarks_on_device,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the SMIRK-GNM live demo."""
    defaults = resolve_project_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoints',
        type=Path,
        nargs='+',
        required=True,
        help='One or more GNMEncoder checkpoints to compare against SMIRK-FLAME',
    )
    parser.add_argument(
        '--labels',
        type=str,
        nargs='*',
        default=None,
        help='Short display labels matching --checkpoints',
    )
    parser.add_argument(
        '--fallback-images',
        type=Path,
        nargs='*',
        default=None,
        help='Optional local fallback images shown as 1-click buttons in the web UI',
    )
    parser.add_argument(
        '--eval-dirs',
        type=Path,
        nargs='*',
        default=None,
        help=(
            'Eval dataset dirs (containing manifest.json or raw images) for the Random Eval Image button. '
            'If omitted, auto-discovers preprocessed datasets under DATA_ROOT.'
        ),
    )
    parser.add_argument(
        '--eval-split',
        type=str,
        default='val',
        help='Manifest split to sample from for --eval-dirs (default: val; falls back to all samples if empty)',
    )
    parser.add_argument('--image', type=str, default=None, help='One-shot mode: single URL or local image path')
    parser.add_argument('--out-path', type=Path, default=None, help='Output PNG path for one-shot --image mode')
    parser.add_argument('--interactive', action='store_true', help='Run interactive terminal loop instead of web UI')
    parser.add_argument('--out-dir', type=Path, default=defaults['output_root'] / 'live_demo_outputs')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Bind host for web UI (default 127.0.0.1)')
    parser.add_argument('--port', type=int, default=7860, help='Bind port for web UI (default 7860)')
    parser.add_argument('--callout-boxes', action='store_true', help='Draw brow/lip callout boxes on clay tiles')
    parser.add_argument('--smirk-repo', type=Path, default=defaults['smirk_repo'])
    parser.add_argument('--gnm-repo', type=Path, default=defaults['gnm_repo'])
    parser.add_argument('--gnm-model', type=Path, default=defaults['gnm_model'])
    parser.add_argument('--smirk-checkpoint', type=Path, default=defaults['smirk_checkpoint'])
    parser.add_argument('--flame-model', type=Path, default=defaults['flame_model'])
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def load_rgb_bytes(source: str, timeout: float = 15.0) -> Tuple[bytes, str]:
    """Fetch raw image bytes from an http(s) URL or local filesystem path."""
    cleaned = source.strip().strip('"').strip("'")
    if cleaned.startswith(('http://', 'https://')):
        req = urllib.request.Request(
            cleaned,
            headers={
                'User-Agent': (
                    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
                ),
                'Accept': 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8',
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        parsed = urllib.parse.urlparse(cleaned)
        label = Path(parsed.path).stem or 'web_image'
        return raw, label[:24]
    path = Path(cleaned).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Image not found: {path}')
    return path.read_bytes(), path.stem[:24]


def crop_image_bytes_for_smirk(raw_bytes: bytes, badge: str) -> Dict[str, Any]:
    """Decode arbitrary image bytes, run MediaPipe, and produce a 224x224 SMIRK crop."""
    import cv2
    from skimage.transform import estimate_transform, warp
    from utils.mediapipe_utils import run_mediapipe

    pil_img = Image.open(io.BytesIO(raw_bytes)).convert('RGB')
    rgb_u8 = np.asarray(pil_img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

    kpt = run_mediapipe(bgr)
    if kpt is None:
        raise RuntimeError('MediaPipe could not detect a face in this image. Try a clearer frontal/3/4 face photo.')
    kpt_xy = kpt[:, :2]
    left, right = float(kpt_xy[:, 0].min()), float(kpt_xy[:, 0].max())
    top, bottom = float(kpt_xy[:, 1].min()), float(kpt_xy[:, 1].max())
    old_size = (right - left + bottom - top) / 2.0
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = max(16, int(old_size * 1.4))
    src_pts = np.array([
        [center[0] - size / 2.0, center[1] - size / 2.0],
        [center[0] - size / 2.0, center[1] + size / 2.0],
        [center[0] + size / 2.0, center[1] - size / 2.0],
    ])
    dst_pts = np.array([[0, 0], [0, SMIRK_IMAGE_SIZE - 1], [SMIRK_IMAGE_SIZE - 1, 0]])
    tform = estimate_transform('similarity', src_pts, dst_pts)

    cropped = warp(rgb_u8, tform.inverse, output_shape=(SMIRK_IMAGE_SIZE, SMIRK_IMAGE_SIZE)).astype(np.float32)
    cropped_bgr = cv2.cvtColor((np.clip(cropped, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cropped_kpt = run_mediapipe(cropped_bgr)
    if cropped_kpt is None:
        raise RuntimeError('MediaPipe detected a face initially but failed on the 224x224 crop.')
    cropped_xy = cropped_kpt[:, :2].astype(np.float32)
    return {
        'image': torch.from_numpy(cropped).permute(2, 0, 1),
        'landmarks_px': torch.from_numpy(cropped_xy),
        'landmarks_68_px': torch.from_numpy(mediapipe_to_68(cropped_xy).astype(np.float32)),
        'badge': badge,
    }


_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def discover_eval_pools(
    explicit_dirs: Optional[Sequence[Path]],
    data_root: Path,
    split: str = 'val',
) -> Dict[str, List[Dict[str, Any]]]:
    """Index available eval datasets (manifest.json val splits or plain image folders)."""
    candidate_dirs: List[Path] = []
    if explicit_dirs:
        candidate_dirs = [p.expanduser().resolve() for p in explicit_dirs if p.expanduser().exists()]
    elif data_root.is_dir():
        if (data_root / 'manifest.json').is_file():
            candidate_dirs.append(data_root.resolve())
        else:
            for child in sorted(data_root.iterdir()):
                if child.is_dir() and (child / 'manifest.json').is_file():
                    candidate_dirs.append(child.resolve())

    pools: Dict[str, List[Dict[str, Any]]] = {}
    for d in candidate_dirs:
        manifest_path = d / 'manifest.json'
        items: List[Dict[str, Any]] = []
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text())
                all_samples = manifest.get('samples', [])
                records = [s for s in all_samples if s.get('split', 'train') == split] or all_samples
                for rec in records:
                    crop_path = d / rec['crop']
                    lm_path = d / rec['landmarks'] if rec.get('landmarks') else None
                    if crop_path.is_file():
                        items.append({
                            'kind': 'manifest',
                            'crop_path': crop_path,
                            'lm_path': lm_path if (lm_path and lm_path.is_file()) else None,
                            'name': str(rec.get('name') or crop_path.stem),
                            'dataset': d.name,
                        })
            except Exception as exc:
                print(f'Warning: failed to load manifest {manifest_path}: {exc}', flush=True)
        elif d.is_dir():
            for img_path in sorted(d.rglob('*')):
                if img_path.is_file() and img_path.suffix.lower() in _IMAGE_EXTS:
                    items.append({
                        'kind': 'raw',
                        'crop_path': img_path,
                        'lm_path': None,
                        'name': img_path.stem,
                        'dataset': d.name,
                    })
        if items:
            pools[d.name] = items
            print(f'  Indexed eval pool [{d.name}]: {len(items)} images (split={split})', flush=True)
    return pools


def load_eval_item_as_sample(item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[bytes], str]:
    """Load a pre-cropped manifest item directly, or return raw bytes for MediaPipe cropping."""
    badge = f"{item['dataset'][:10]}:{item['name'][:12]}"
    if item['kind'] == 'manifest' and item.get('lm_path') is not None:
        pixels = np.array(Image.open(item['crop_path']).convert('RGB'), dtype=np.float32) / 255.0
        lm_px = np.load(item['lm_path']).astype(np.float32)
        sample = {
            'image': torch.from_numpy(pixels).permute(2, 0, 1),
            'landmarks_px': torch.from_numpy(lm_px),
            'landmarks_68_px': torch.from_numpy(mediapipe_to_68(lm_px).astype(np.float32)),
            'badge': badge,
        }
        return sample, None, badge
    return None, item['crop_path'].read_bytes(), badge


class LiveDemoEngine:
    """Keeps SMIRK-FLAME and all GNMEncoder checkpoints resident on GPU for sub-second inference."""

    def __init__(self, args: argparse.Namespace) -> None:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested, but no GPU is available')
        self.device = torch.device(args.device)
        self.seed = int(args.seed)
        self.callout_boxes = bool(args.callout_boxes)

        smirk_repo = args.smirk_repo.resolve()
        gnm_repo = args.gnm_repo.resolve()
        bootstrap_external_repos(smirk_repo, gnm_repo, chdir_smirk=True)
        ensure_numpy2_flame_compat()

        import timm
        from gnm.shape import gnm_pytorch
        import src.smirk_encoder as smirk_enc
        import src.utils.masking as masking_module
        from src.FLAME.FLAME import FLAME
        from src.renderer.renderer import Renderer
        from smirk_gnm.gnm_encoder import GNMEncoder
        from smirk_gnm.gnm_renderer import GNMRenderer, compute_neutral_camera

        self.masking_module = masking_module

        def offline_backbone(name: str, pretrained: bool = True) -> Tuple[torch.nn.Module, int]:
            model = timm.create_model(name, pretrained=False, features_only=True)
            return model, model.feature_info[-1]['num_chs']

        smirk_enc.create_backbone = offline_backbone

        print('Loading SMIRK-FLAME baseline...', flush=True)
        smirk_ckpt = load_torch_checkpoint(args.smirk_checkpoint.resolve())
        self.base_generator = load_frozen_smirk_generator(smirk_ckpt, self.device)

        self.teacher_encoder = smirk_enc.SmirkEncoder().to(self.device).eval()
        enc_weights = {
            key[len('smirk_encoder.'):]: val
            for key, val in smirk_ckpt.items()
            if key.startswith('smirk_encoder.')
        }
        self.teacher_encoder.load_state_dict(enc_weights, strict=True)
        self.flame = FLAME(
            flame_model_path=str(resolve_flame_model_path(smirk_repo, args.flame_model))
        ).to(self.device).eval()
        self.flame_renderer = Renderer().to(self.device).eval()

        print('Loading Apache-2.0 GNM model & renderer...', flush=True)
        self.gnm = gnm_pytorch.GNM.from_custom_file(str(args.gnm_model.resolve())).to(self.device).eval()
        self.landmark_type = gnm_pytorch.GNMLandmarksType.HEAD_SPARSE_68
        preload_gnm_landmarks_on_device(self.gnm, self.landmark_type, self.device)
        self.gnm_renderer = GNMRenderer(self.gnm).to(self.device).eval()
        default_camera = compute_neutral_camera(self.gnm, self.gnm_renderer.vertex_ids)

        self.labels: List[str] = []
        self.candidates: List[Dict[str, Any]] = []
        for idx, ckpt_path in enumerate(args.checkpoints):
            resolved = ckpt_path.resolve()
            ckpt = load_torch_checkpoint(resolved)
            restrict = bool(ckpt.get('restrict_facial_dims', True))
            init_cam = ckpt.get('initial_camera', default_camera).to(self.device)
            enc = GNMEncoder(self.gnm, init_cam, restrict_facial_dims=restrict).to(self.device).eval()
            enc.load_state_dict(ckpt.get('encoder_state_dict', ckpt), strict=True)

            cand_gen = self.base_generator
            if 'generator_state_dict' in ckpt:
                cand_gen = copy.deepcopy(self.base_generator).to(self.device).eval()
                cand_gen.load_state_dict(ckpt['generator_state_dict'], strict=True)

            cand_adapter: Optional[ClayAdapter] = None
            if 'clay_adapter_state_dict' in ckpt:
                ch = int(ckpt.get('clay_adapter_channels', 32))
                cand_adapter = ClayAdapter(hidden_channels=ch).to(self.device).eval()
                cand_adapter.load_state_dict(ckpt['clay_adapter_state_dict'], strict=True)

            label = (
                args.labels[idx]
                if (args.labels and idx < len(args.labels))
                else (resolved.parent.name if resolved.name in {'best.pt', 'latest.pt'} else resolved.stem)
            )
            self.labels.append(label)
            self.candidates.append({
                'label': label,
                'encoder': enc,
                'generator': cand_gen,
                'clay_adapter': cand_adapter,
            })
            print(
                f'  Loaded [{label}] (adapter={"yes" if cand_adapter else "no"}, '
                f'custom_gen={"yes" if "generator_state_dict" in ckpt else "no"})',
                flush=True,
            )

        self.headers = ['Input', 'SMIRK-FLAME Clay', 'SMIRK-FLAME Recon']
        for label in self.labels:
            self.headers.extend([f'{label} Clay', f'{label} Recon'])

    def _sync(self) -> None:
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def predict_bytes(self, raw_bytes: bytes, badge: str = 'Live') -> Tuple[Image.Image, Dict[str, float]]:
        """Run SMIRK-FLAME and all loaded GNM checkpoints on raw image bytes."""
        sample = crop_image_bytes_for_smirk(raw_bytes, badge=badge)
        return self.predict_sample(sample)

    def predict_sample(self, sample: Dict[str, Any]) -> Tuple[Image.Image, Dict[str, float]]:
        """Run SMIRK-FLAME and all loaded GNM checkpoints on a pre-cropped 224x224 sample dict."""
        badge = str(sample.get('badge', 'Live'))
        img = sample['image'].unsqueeze(0).to(self.device)
        lm_px = sample['landmarks_px'].unsqueeze(0).to(self.device)
        lm68_np = sample['landmarks_68_px'].numpy()
        timings_ms: Dict[str, float] = {}

        with torch.no_grad():
            self._sync()
            t0 = time.perf_counter()
            flame_params = self.teacher_encoder(img)
            flame_out = self.flame(flame_params)
            flame_render = self.flame_renderer(flame_out['vertices'], flame_params['cam'])['rendered_img']
            flame_masked = build_gnm_masked_input(
                img, lm_px, flame_render, create_face_hull_mask, self.masking_module, deterministic_seed=self.seed
            )
            flame_recon = self.base_generator(torch.cat([flame_render, flame_masked], dim=1))
            self._sync()
            timings_ms['SMIRK-FLAME'] = (time.perf_counter() - t0) * 1000.0

            input_tile = annotate_row_badge(tensor_to_uint8(img[0]), badge)
            flame_clay_tile = tensor_to_uint8(flame_render[0])
            if self.callout_boxes:
                flame_clay_tile = annotate_clay_callout_boxes(flame_clay_tile, lm68_np)
            row_tiles = [input_tile, flame_clay_tile, tensor_to_uint8(flame_recon[0])]

            for cand in self.candidates:
                self._sync()
                t1 = time.perf_counter()
                params = cand['encoder'](img)
                gnm_inputs = {k: v for k, v in params.items() if k != 'camera'}
                verts, _ = self.gnm.vertices_and_landmarks(self.landmark_type, **gnm_inputs)
                gnm_render = self.gnm_renderer(verts, params['camera'])['rendered_img']
                gnm_masked = build_gnm_masked_input(
                    img, lm_px, gnm_render, create_face_hull_mask, self.masking_module, deterministic_seed=self.seed
                )
                gen_clay = cand['clay_adapter'](gnm_render) if cand['clay_adapter'] is not None else gnm_render
                gnm_recon = cand['generator'](torch.cat([gen_clay, gnm_masked], dim=1))
                self._sync()
                timings_ms[cand['label']] = (time.perf_counter() - t1) * 1000.0

                gnm_clay_tile = tensor_to_uint8(gnm_render[0])
                if self.callout_boxes:
                    gnm_clay_tile = annotate_clay_callout_boxes(gnm_clay_tile, lm68_np)
                row_tiles.extend([gnm_clay_tile, tensor_to_uint8(gnm_recon[0])])

        footer = 'legend' if self.callout_boxes else None
        gallery = compose_labeled_gallery([row_tiles], self.headers, footer_text=footer)
        return gallery, timings_ms


def build_web_html(
    fallback_names: Sequence[str],
    model_labels: Sequence[str],
    eval_pool_counts: Optional[Dict[str, int]] = None,
) -> str:
    """Return a clean self-contained HTML page for live classroom demos."""
    fallback_btns = ''.join(
        f'<button type="button" class="pill" onclick="runFallback({idx})">{html.escape(name)}</button>'
        for idx, name in enumerate(fallback_names)
    )
    eval_row = ''
    if eval_pool_counts:
        total_eval = sum(eval_pool_counts.values())
        options = [f'<option value="__all__">All eval datasets ({total_eval} images)</option>']
        for name, count in eval_pool_counts.items():
            options.append(f'<option value="{html.escape(name)}">{html.escape(name)} ({count} images)</option>')
        eval_row = (
            '<div class="row" style="margin-top:12px;">'
            '<span style="font-size:13px;color:#9aa4b2;">Eval dataset:</span>'
            f'<select id="evalSelect">{ "".join(options) }</select>'
            '<button type="button" class="accent" onclick="runRandomEval()">Random Eval Image</button>'
            '</div>'
        )
    models_str = ' &bull; '.join(html.escape(m) for m in (['SMIRK-FLAME'] + list(model_labels)))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>SMIRK-GNM Live Demo</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #111318; color: #eceff4; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1440px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .sub {{ color: #9aa4b2; margin-bottom: 18px; font-size: 14px; }}
    .card {{ background: #1a1e26; border: 1px solid #2b3240; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
    .row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    input[type=text], select {{ padding: 10px 12px; border-radius: 8px; border: 1px solid #394254; background: #0f1217; color: #fff; font-size: 14px; }}
    input[type=text] {{ flex: 1; min-width: 320px; }}
    button {{ padding: 10px 16px; border-radius: 8px; border: none; background: #3b82f6; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }}
    button:hover {{ background: #2563eb; }}
    .accent {{ background: #10b981; }}
    .accent:hover {{ background: #059669; }}
    .pill {{ background: #283040; font-weight: 500; }}
    .pill:hover {{ background: #39455c; }}
    .status {{ margin-top: 12px; font-size: 13px; color: #93c5fd; }}
    .error {{ color: #fca5a5; }}
    .timings {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }}
    .badge {{ background: #232936; border: 1px solid #343d50; padding: 6px 10px; border-radius: 8px; font-size: 13px; }}
    #resultImg {{ width: 100%; border-radius: 10px; border: 1px solid #2b3240; display: none; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>SMIRK-GNM Live Multi-Model Demo</h1>
    <div class="sub">Loaded on GPU: {models_str}</div>
    <div class="card">
      <div class="row">
        <input id="urlInput" type="text" placeholder="Paste any internet face image URL (https://...) or server file path" />
        <button type="button" onclick="runUrl()">Run URL</button>
        <input id="fileInput" type="file" accept="image/*" onchange="runFile()" />
      </div>
      {eval_row}
      {'<div class="row" style="margin-top:12px;"><span style="font-size:13px;color:#9aa4b2;">Instant fallbacks:</span>' + fallback_btns + '</div>' if fallback_btns else ''}
      <div id="status" class="status">Ready.</div>
    </div>
    <div id="timings" class="timings"></div>
    <img id="resultImg" alt="Live comparison result" />
  </div>
<script>
async function sendPayload(payload, label) {{
  const status = document.getElementById('status');
  const timings = document.getElementById('timings');
  status.className = 'status';
  status.textContent = 'Running all models on ' + label + '...';
  try {{
    const resp = await fetch('/predict', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(payload)
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Prediction failed');
    const img = document.getElementById('resultImg');
    img.src = 'data:image/png;base64,' + data.image_b64;
    img.style.display = 'block';
    timings.innerHTML = Object.entries(data.timings_ms)
      .map(([k, v]) => `<div class="badge"><b>${{k}}</b>: ${{v.toFixed(1)}} ms</div>`)
      .join('');
    const srcNote = data.source_label ? (' [' + data.source_label + ']') : '';
    status.textContent = 'Done' + srcNote + '. Saved to ' + data.saved_path;
  }} catch (err) {{
    status.className = 'status error';
    status.textContent = 'Error: ' + err.message;
  }}
}}
function runUrl() {{
  const url = document.getElementById('urlInput').value.trim();
  if (!url) return;
  sendPayload({{ url }}, url);
}}
function runFallback(idx) {{
  sendPayload({{ fallback_index: idx }}, 'fallback #' + (idx + 1));
}}
function runRandomEval() {{
  const sel = document.getElementById('evalSelect');
  const dataset = sel ? sel.value : '__all__';
  sendPayload({{ random_eval: dataset }}, 'random eval image (' + dataset + ')');
}}
function runFile() {{
  const file = document.getElementById('fileInput').files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    const b64 = reader.result.split(',')[1];
    sendPayload({{ image_b64: b64, name: file.name }}, file.name);
  }};
  reader.readAsDataURL(file);
}}
</script>
</body>
</html>"""


def serve_web_demo(
    engine: LiveDemoEngine,
    fallback_paths: Sequence[Path],
    eval_pools: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    host: str,
    port: int,
) -> None:
    """Start a lightweight local HTTP server for live browser demos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_fallbacks = [p.resolve() for p in fallback_paths if p.is_file()]
    pool_counts = {name: len(items) for name, items in eval_pools.items()}
    all_eval_items = [item for items in eval_pools.values() for item in items]
    index_html = build_web_html([p.name for p in valid_fallbacks], engine.labels, pool_counts).encode('utf-8')
    counter = {'n': 0}

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {'/', '/index.html'}:
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(index_html)))
                self.end_headers()
                self.wfile.write(index_html)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != '/predict':
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                req = json.loads(self.rfile.read(length).decode('utf-8'))
                source_label = ''
                if 'random_eval' in req:
                    ds_key = str(req['random_eval'])
                    pool = all_eval_items if ds_key in {'', '__all__'} else eval_pools.get(ds_key, [])
                    if not pool:
                        raise ValueError(f'No eval images available for dataset: {ds_key}')
                    chosen = random.choice(pool)
                    source_label = f"{chosen['dataset']} / {chosen['name']}"
                    sample, raw_bytes, badge = load_eval_item_as_sample(chosen)
                    if sample is not None:
                        gallery, timings_ms = engine.predict_sample(sample)
                    else:
                        assert raw_bytes is not None
                        gallery, timings_ms = engine.predict_bytes(raw_bytes, badge=badge)
                else:
                    if 'fallback_index' in req:
                        fb = valid_fallbacks[int(req['fallback_index'])]
                        raw_bytes, badge = fb.read_bytes(), fb.stem[:20]
                        source_label = fb.name
                    elif 'image_b64' in req:
                        raw_bytes = base64.b64decode(req['image_b64'])
                        badge = Path(str(req.get('name', 'upload'))).stem[:20]
                        source_label = str(req.get('name', 'upload'))
                    elif 'url' in req:
                        raw_bytes, badge = load_rgb_bytes(str(req['url']))
                        source_label = str(req['url'])[:60]
                    else:
                        raise ValueError('Provide url, image_b64, fallback_index, or random_eval')
                    gallery, timings_ms = engine.predict_bytes(raw_bytes, badge=badge)

                counter['n'] += 1
                safe_badge = ''.join(ch if (ch.isalnum() or ch in '-_') else '_' for ch in badge)
                save_path = out_dir / f'live_{counter["n"]:03d}_{safe_badge}.png'
                gallery.save(save_path)
                buf = io.BytesIO()
                gallery.save(buf, format='PNG')
                self._send_json(200, {
                    'image_b64': base64.b64encode(buf.getvalue()).decode('ascii'),
                    'timings_ms': timings_ms,
                    'saved_path': str(save_path),
                    'source_label': source_label,
                })
            except Exception as exc:
                self._send_json(400, {'error': str(exc)})

    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f'\nSMIRK-GNM Live Demo running at http://{host}:{port}', flush=True)
    print(f'If running on a remote GPU server, forward with: ssh -L {port}:localhost:{port} <user>@<host>', flush=True)
    print('Press Ctrl+C to stop.\n', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down live demo.', flush=True)
        server.server_close()


def main() -> None:
    """Entry point supporting one-shot CLI, interactive CLI, or browser web UI."""
    args = parse_args()
    defaults = resolve_project_paths()
    engine = LiveDemoEngine(args)
    eval_pools = discover_eval_pools(args.eval_dirs, defaults['data_root'], split=args.eval_split)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.image is not None:
        raw_bytes, badge = load_rgb_bytes(args.image)
        gallery, timings_ms = engine.predict_bytes(raw_bytes, badge=badge)
        out_path = args.out_path.resolve() if args.out_path else (args.out_dir / f'live_{badge}.png')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gallery.save(out_path)
        print(f'Saved comparison to {out_path}', flush=True)
        for name, ms in timings_ms.items():
            print(f'  {name:20s}: {ms:6.1f} ms', flush=True)
        return

    if args.interactive:
        idx = 0
        all_eval_items = [item for items in eval_pools.values() for item in items]
        print('Interactive mode ready. Paste an image URL/path, "random" for an eval sample, or "q" to quit:', flush=True)
        while True:
            try:
                src = input('\nImage URL, path, or "random"> ').strip()
            except EOFError:
                break
            if not src or src.lower() in {'q', 'quit', 'exit'}:
                break
            try:
                if src.lower() in {'r', 'random'}:
                    if not all_eval_items:
                        raise ValueError('No eval datasets found. Pass --eval-dirs <dir>.')
                    chosen = random.choice(all_eval_items)
                    print(f"Selected: {chosen['dataset']} / {chosen['name']}", flush=True)
                    sample, raw_bytes, badge = load_eval_item_as_sample(chosen)
                    if sample is not None:
                        gallery, timings_ms = engine.predict_sample(sample)
                    else:
                        assert raw_bytes is not None
                        gallery, timings_ms = engine.predict_bytes(raw_bytes, badge=badge)
                else:
                    raw_bytes, badge = load_rgb_bytes(src)
                    gallery, timings_ms = engine.predict_bytes(raw_bytes, badge=badge)
                idx += 1
                safe_badge = ''.join(ch if (ch.isalnum() or ch in '-_') else '_' for ch in badge)
                out_path = args.out_dir / f'live_{idx:03d}_{safe_badge}.png'
                gallery.save(out_path)
                print(f'Saved: {out_path}', flush=True)
                for name, ms in timings_ms.items():
                    print(f'  {name:20s}: {ms:6.1f} ms', flush=True)
            except Exception as exc:
                print(f'Error: {exc}', flush=True)
        return

    serve_web_demo(engine, args.fallback_images or [], eval_pools, args.out_dir, args.host, args.port)


if __name__ == '__main__':
    main()
