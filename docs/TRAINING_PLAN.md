# Phase 2 Training and Data Plan (`GNMEncoder`)

This document tracks the reproducible dataset acquisition, preprocessing, two-stage training protocol, and evaluation plan for replacing SMIRK's FLAME encoder with `GNMEncoder` while keeping `SmirkGenerator` frozen. Raw datasets and outputs are kept outside Git.

## 1. Dataset Strategy

Training uses two complementary datasets:

1. **CelebA (Stage 1 warm-start):** Provides broad identity, lighting, and head-pose diversity so `shape_encoder` and `pose_encoder` generalize across subjects before expression fine-tuning.
   - Reproducible download script: `scripts/download_celeba.py` (streams `flwrlabs/celeba` from Hugging Face into a local directory and writes `download_manifest.json`).
   - Recommended starting size: `5,000` to `10,000` images.
2. **FEED (Stage 2 expressive fine-tuning):** Provides richer facial expressions (mouth openings, brow/eye motion, emotions) to sharpen `expression_encoder` for expressive reconstruction.
   - Place extracted FEED frames under a local data directory (ideally organized by subject or video subfolder, e.g. `feed_raw/<subject_id>/*.png`).
   - Preprocess with `--split-by-folder` in `scripts/prepare_dataset.py` so train and validation splits have zero subject overlap.

## 2. Preprocessing (`scripts/prepare_dataset.py`)

Both datasets pass through the same deterministic preprocessing step once on disk:

- Runs SMIRK's MediaPipe detector (`utils.mediapipe_utils.run_mediapipe`) and similarity crop (`224x224`, `scale=1.4`).
- Writes `crops/<name>.png`, `landmarks/<name>.npy`, and `manifest.json` with explicit `train` / `val` assignments and skip counts.
- Supports random splitting (default, suitable for CelebA) or subject-grouped splitting (`--split-by-folder`, required for multi-frame datasets like FEED).

```bash
# Stage 1 dataset (CelebA 5k)
python scripts/download_celeba.py --output-dir "$DATA_ROOT/celeba_raw_5k" --max-images 5000
python scripts/prepare_dataset.py \
  --input-dir "$DATA_ROOT/celeba_raw_5k" \
  --output-dir "$DATA_ROOT/celeba_prepared_5k" \
  --max-images 5000

# Stage 2 dataset (FEED, subject-grouped split)
python scripts/prepare_dataset.py \
  --input-dir "$DATA_ROOT/feed_raw" \
  --output-dir "$DATA_ROOT/feed_prepared" \
  --split-by-folder
```

## 3. Two-Stage Training Protocol (`scripts/train_encoder.py`)

`SmirkGenerator` stays frozen (`eval()`, `requires_grad_(False)`) in both stages. `GNMEncoder` predicts the active facial subspace (`170` `head_*` identity + `350` eye/lower-face expression dims + `6` head pose/camera) and initializes its three MobileNetV3 backbones from `SMIRK_em1.pt`.

### Stage 1: FLAME Teacher Warm-Start (`--stage teacher`, CelebA)

- **Purpose:** Lock randomly initialized linear heads onto the exact shading, silhouette, and camera manifold expected by frozen `SmirkGenerator`.
- **Teacher (frozen, `torch.no_grad()`):** `SmirkEncoder -> FLAME -> Renderer`.
- **Student (trained):** `GNMEncoder -> GNM -> GNMRenderer (hockey_mask) -> Frozen SmirkGenerator`.
- **Schedule:** Freeze MobileNetV3 backbones for the first 2 epochs (`--freeze-backbone-epochs 2`, `head_lr=3e-4`), then unfreeze backbones at `backbone_lr=3e-5`.
- **Exit check:** Monotonic drop in validation `render_l1`, `lm_mse`, and `recon_l1` in `metrics.jsonl`, and visually aligned renders in `val_epoch_XXXX.png`.

```bash
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/train_encoder.py \
  --stage teacher \
  --data-dir "$DATA_ROOT/celeba_prepared_5k" \
  --flame-model "$FLAME_MODEL" \
  --output-dir "$OUT_ROOT/stage1_teacher_celeba" \
  --epochs 15 --batch-size 8 --device cuda
```

### Stage 2: Pure Self-Supervised Fine-Tuning (`--stage selfsup`, FEED)

- **Purpose:** Fine-tune `GNMEncoder` on expressive faces with **zero FLAME** in the training loop.
- **Pipeline:** `Input -> GNMEncoder -> GNM -> GNMRenderer (hockey_mask) -> Frozen SmirkGenerator -> Reconstruction`.
- **Losses:** Masked + full-image photometric L1, spatial gradient L1, and GNM parameter L2 prior.
- **Exit check:** Improved validation `recon_l1` and sharp expression fidelity on held-out FEED subjects in `val_epoch_XXXX.png`.

```bash
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/train_encoder.py \
  --stage selfsup \
  --data-dir "$DATA_ROOT/feed_prepared" \
  --resume "$OUT_ROOT/stage1_teacher_celeba/best.pt" \
  --output-dir "$OUT_ROOT/stage2_selfsup_feed" \
  --epochs 10 --batch-size 8 --freeze-backbone-epochs 0 \
  --head-lr 1e-4 --backbone-lr 1e-5 --device cuda
```

## 4. Standalone Evaluation (`scripts/demo_gnm.py`)

Inference uses **zero FLAME** and mirrors upstream SMIRK's `demo.py` interface:

```bash
CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/demo_gnm.py \
  --input_path "$SMIRK_REPO/samples/test_image1.png" \
  --encoder_checkpoint "$OUT_ROOT/stage2_selfsup_feed/best.pt" \
  --crop --use_smirk_generator --render_orig \
  --out_path "$OUT_ROOT/demo_gnm"
```

Compare `demo_gnm.py` outputs side-by-side against SMIRK-FLAME on held-out test images (both evaluated inside the same `smirk-gnm` environment for a controlled comparison).
