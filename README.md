# smirk-gnm

This repository adapts [SMIRK](https://github.com/georgeretsi/smirk) to use Google's [GNM](https://github.com/google/GNM) parametric head model as a replacement for [FLAME](https://flame.is.tue.mpg.de/), keeping SMIRK's neural image-to-image translator (`SmirkGenerator`) frozen in all primary runs (with optional `--unfreeze-generator` and `--adapt-generator-epochs` flags in `scripts/train_encoder.py` for causal ablation studies). See `configs/env_baseline_server.md` and `configs/env_modern_local.md` for pinned dependency profiles.

## Background

- **SMIRK** (Retsinas et al., CVPR 2024: [arXiv:2404.04104](https://arxiv.org/abs/2404.04104), [CVPR](https://cvpr.thecvf.com/virtual/2024/poster/31174), [code](https://github.com/georgeretsi/smirk)): Reconstructs 3D facial expressions by pairing a MobileNetV3 encoder with a neural translator (`SmirkGenerator`) conditioned on a monochrome rendered mesh and sparsely sampled input pixels, trained with expression-cycle consistency.
- **FLAME** (Li et al., SIGGRAPH Asia 2017: [paper](https://download.is.tue.mpg.de/flame/flame_paper.pdf), [project](https://flame.is.tue.mpg.de/)): SMIRK's default 3D head model (5,023 vertices, 4 joints, linear shape and expression blendshapes with linear blend skinning).
- **GNM Head** (Ploumpis et al., 2026: [code](https://github.com/google/GNM), [documentation](https://github.com/google/GNM/blob/main/gnm/shape/README.md)): Apache 2.0 statistical head model (17,821 vertices, 35,324 triangles, 253 identity and 383 expression components, 4 joints, including eyes, teeth, and tongue).

## Architecture

Because `SmirkGenerator` remains frozen, GNM must produce a `224x224` front-face shaded mesh render matching FLAME's expected silhouette and shading distribution. SMIRK does not clip the rendered mesh using the photo mask. Instead, the 3D mesh is truncated prior to rasterization, and its silhouette feeds into `masking.masking(...)`. `GNMRenderer` handles this natively via `model.vertex_group('hockey_mask')` (8,870 triangles, zero FLAME mask dependency).

### Pipeline Architecture

```mermaid
flowchart LR
    IMG["Input Image (224x224)"] --> ENC["GNMEncoder (MobileNetV3 + 170 id / 350 expr / 6 pose-cam)"]
    ENC --> GNM["GNM Head Model (17,821 verts)"]
    GNM --> REN["GNMRenderer (hockey_mask, 8,870 tris)"]
    IMG --> MSK["Standalone Masking (MediaPipe + GNM silhouette)"]
    REN --> MSK
    REN --> GEN["Frozen SmirkGenerator (SMIRK_em1.pt)"]
    MSK --> GEN
    GEN --> REC["Reconstructed Face (224x224)"]

    subgraph S1 ["Stage 1 Only: Frozen FLAME Teacher (Dropped in Stage 2 & Inference)"]
        direction LR
        T_ENC["Frozen SmirkEncoder"] --> T_FLAME["FLAME"] --> T_REN["SMIRK Renderer"]
    end
    IMG -.-> T_ENC
    T_REN -. "Render L1 + Grad L1 + 2D Landmark MSE" .-> REN
```

### Data and Training Flow

```mermaid
flowchart TD
    C_DL["CelebA (scripts/download_celeba.py)"] --> C_PREP["scripts/prepare_dataset.py (crops + landmarks)"]
    C_PREP --> ST1["Stage 1: train_encoder.py --stage teacher (FLAME warm-start, 2 ep frozen backbones)"]
    ST1 --> CKPT1["stage1_teacher/best.pt"]

    F_RAW["FEED Dataset (subject folders)"] --> F_PREP["scripts/prepare_dataset.py --split-by-folder"]
    CKPT1 --> ST2["Stage 2: train_encoder.py --stage selfsup (zero FLAME, photometric + grad L1)"]
    F_PREP --> ST2
    ST2 --> CKPT2["stage2_selfsup/best.pt"]
    CKPT2 --> DEMO["scripts/demo_gnm.py (standalone zero-FLAME inference)"]
```

The adaptation proceeds in two phases:

1. **Phase 1: Renderer and Geometry Compatibility (Verified)**
   Single-image overfitting (`scripts/fit_single.py --hockey-mask`) aligns GNM's 170 head-identity and 350 regional expression parameters to FLAME's rendered mesh via 3D point-to-plane and normal fitting, followed by differentiable image-space render refinement. Compatibility is validated via pixel error maps (`scripts/make_diff_heatmap.py`) and side-by-side frozen `SmirkGenerator` reconstructions.
2. **Phase 2: Direct `GNMEncoder` Training (Active)**
   Replaces SMIRK's FLAME encoder heads with `GNMEncoder` (`src/smirk_gnm/gnm_encoder.py`), initializes the three MobileNetV3 backbones from `SMIRK_em1.pt`, and retrains only the encoder on GPU in two stages: FLAME teacher render warm-start on CelebA (`--stage teacher`), followed by pure self-supervised fine-tuning on FEED (`--stage selfsup`, zero FLAME).

## Repository Layout

```text
smirk-gnm/
├── src/smirk_gnm/        # Core modules (env, geometry, gnm_encoder, gnm_renderer, losses, dataset, heatmap)
├── scripts/              # CLI entrypoints (fit_single, download_celeba, prepare_dataset, train_encoder, demo_gnm, checks)
├── tests/                # Unit tests (test_env, test_geometry, test_heatmap, test_losses)
├── configs/              # Path template and environment specs (baseline server + modern local)
├── patches/              # Upstream SMIRK patch for modern/Mac local runs only
├── docs/results/         # Curated milestone figures and summary.json files
├── pyproject.toml
└── .gitignore
```

## Environments and Dependencies

The same codebase runs on two supported environment profiles:

1. **Baseline SMIRK (Server GPU, primary):** Unmodified upstream SMIRK (`c7de404c4389`) with its baseline PyTorch/CUDA environment. Used for project training and inference. See `configs/env_baseline_server.md`.
2. **Modern / Local (Mac and latest infra, optional):** Python 3.14, PyTorch 2.12, and NumPy 2.5 for local development and sanity checks, using `patches/smirk_working_tree.patch`. See `configs/env_modern_local.md`.

Upstream repositories, model weights, and datasets are kept outside this repository. Verified base revisions:

| Component | Repository | Tested Commit | Notes |
| :--- | :--- | :--- | :--- |
| SMIRK | `https://github.com/georgeretsi/smirk.git` | `c7de404c4389` | Unmodified on server, or patched via `patches/smirk_working_tree.patch` for modern/Mac |
| GNM | `https://github.com/google/gnm.git` | `846ab76b95d1` | PyTorch backend (`gnm.shape.gnm_pytorch`) |
| PyTorch3D | `https://github.com/facebookresearch/pytorch3d.git` | `8698dfb41d95` | Baseline CUDA build on server, or source build on macOS |

Required local assets (untracked): `SMIRK_em1.pt`, FLAME 2020 model (`generic_model.pkl` on baseline, `generic_model_numpy.pkl` on modern/Mac), `assets/face_landmarker.task`, and `gnm_head.npz`.

## Usage

**Unit tests:**
```bash
python -m unittest discover -s tests -v
```

**Phase 1 standalone `hockey_mask` fit and error map:**
```bash
python scripts/fit_single.py --hockey-mask --out outputs/phase1_hockey_mask
python scripts/make_diff_heatmap.py --run-dir outputs/phase1_hockey_mask --gain 6.0
```
Common options: `--images <paths>`, `--params <file.npz>`, `--render-refine-steps <N>` (default `100`), `--head-dims <N>` (default `170`).

**Phase 2 dataset prep, two-stage `GNMEncoder` training, and standalone demo (GPU server):**
```bash
# 1. Download CelebA subset (or use FEED) and preprocess into 224x224 crops + landmarks
python scripts/download_celeba.py --output-dir outputs/celeba_raw --max-images 5000
python scripts/prepare_dataset.py --input-dir outputs/celeba_raw --output-dir outputs/dataset --max-images 5000

# 2. Stage 1: FLAME teacher render warm-start (freezes backbones for first 2 epochs)
python scripts/train_encoder.py --stage teacher --data-dir outputs/dataset --output-dir outputs/stage1_teacher --epochs 15

# 3. Stage 2: Pure self-supervised fine-tuning (zero FLAME)
python scripts/train_encoder.py --stage selfsup --data-dir outputs/dataset --resume outputs/stage1_teacher/best.pt --output-dir outputs/stage2_selfsup --epochs 10

# 4. Standalone zero-FLAME demo (mirrors upstream SMIRK demo.py CLI)
python scripts/demo_gnm.py --input_path "$SMIRK_REPO/samples/test_image1.png" --encoder_checkpoint outputs/stage2_selfsup/best.pt --crop --use_smirk_generator --out_path outputs/demo_gnm
```

## Phase 1 Benchmark (`docs/results/phase1_hockey_mask/`)

Evaluated with standalone `hockey_mask` rendering (no FLAME 2D silhouette clipping) and a frozen `SmirkGenerator`. RGB MAE is reported on `[0, 1]`.

| Sample | Silhouette IoU | `recon_vs_flame_face_mae` | FLAME Hull MAE | GNM Hull MAE |
| :--- | ---: | ---: | ---: | ---: |
| `01_test_image1` | `0.9616` | `0.01329` | `0.01912` | `0.01996` |
| `02_test_image2` | `0.9689` | `0.01240` | `0.01497` | `0.01521` |
| `03_skarsgard_frame74` | `0.9640` | `0.00919` | `0.00748` | `0.00792` |

These metrics are single-image overfit diagnostics verifying renderer and translator compatibility rather than a trained converter.

**Side-by-side renders and frozen `SmirkGenerator` reconstructions** (Input, FLAME render, GNM `hockey_mask` render, FLAME reconstruction, GNM reconstruction):

<img src="docs/results/phase1_hockey_mask/comparison.png" width="640" alt="Phase 1 standalone hockey_mask comparison" />

**Error heatmap (6x gain)** (FLAME render, GNM render, signed render diff with red = GNM brighter and blue = FLAME brighter, absolute reconstruction diff):

<img src="docs/results/phase1_hockey_mask/diff_heatmap.png" width="560" alt="Phase 1 FLAME vs GNM error heatmap" />

## Phase 2 Stage 1 Milestone (`docs/results/stage1_teacher_celeba_ffhq_20k/`)

Trained `GNMEncoder` (170 head identity, 350 facial expression, 6 pose/camera) for 15 epochs on RTX 2080 Ti with frozen `SmirkGenerator` and standalone `GNMRenderer` (`hockey_mask`), scaling from 5k CelebA to a 20k 50/50 mix of CelebA and FFHQ-256 (`19,938` valid crops: `train=17,944`, `val=1,994`, `skipped=62`).

| Run | Dataset | Best Epoch | `val_total` | `val_render_l1` | `val_lm_mse` | `val_lip_detail` | `val_overshoot` | `val_recon` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 v1 (`stage1_teacher_celeba_5k`) | CelebA 5k | Ep 10 | `0.07539` | `0.03711` | `0.00050` | — | — | `0.05802` (`0.05769` Ep 15) |
| Stage 1 v2 (`stage1_teacher_celeba_5k_v2`) | CelebA 5k | Ep 15 | `0.07624` | `0.03311` | `0.00050` | `0.00020` | `0.00299` | `0.05747` |
| **Stage 1 20k (`stage1_teacher_celeba_ffhq_20k`)** | **CelebA 10k + FFHQ 10k** | **Ep 15** | **`0.06941`** | **`0.02759`** | **`0.00042`** | **`0.00017`** | **`0.00232`** | `0.05781` |

Stage 1 v2 added outer-lip curvature/gap loss (`4.0`), a 3x mouth-ROI shading boost, silhouette overshoot penalty (`1.5`), stronger jaw contour weights (`0.75`), and relaxed identity/expression priors (`3e-5`). Scaling to 20k CelebA + FFHQ-256 with identical hyperparameters reduced every geometric validation metric by **15%–22%** (`val_total` `-9.0%`, `val_render_l1` `-16.7%`, `val_lm_mse` `-16.0%`, `val_lip_detail` `-15.0%`, `val_overshoot` `-22.4%`) and visibly sharpened both unseen validation faces and zero-FLAME extreme-frown inference (`test_image1`).

**Head-to-head quantitative benchmark vs. baseline SMIRK-FLAME** (`scripts/eval_encoder.py` on 300 held-out `celeba_ffhq_20k_v1` `val` images, deterministic sparse masking, local `11x11` SSIM, isolated GPU model+renderer latency, RTX 2080 Ti):

| Model | Sil. IoU | Render L1 | Inner NME | Face L1 | Mouth L1 | PSNR (dB) | SSIM (11x11) | GPU ms/img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMIRK-FLAME (baseline) | `1.0000` (ref) | `0.00000` (ref) | `0.0438` | `0.05022` | `0.05110` | `25.27` | `0.8391` | `3.70` |
| `stage1_teacher_celeba_5k_v2` | `0.9488` | `0.04234` | `0.0465` | `0.05036` | `0.05234` | `25.17` | `0.8353` | `2.94` |
| **`stage1_teacher_celeba_ffhq_20k`** | **`0.9632`** | **`0.02956`** | **`0.0445`** | **`0.04946`** | **`0.05133`** | **`25.32`** | **`0.8394`** | **`3.57`** |

On unseen in-the-wild faces, Stage 1 20k matches Phase 1's per-image silhouette ceiling (`0.9632` IoU) and reaches parity with baseline SMIRK-FLAME on local `11x11` SSIM (`0.8394` vs. `0.8391`), Mouth-ROI L1 (`0.05133` vs. `0.05110`), and Eyes NME (`0.0226` vs. `0.0249`), while running slightly faster on GPU (`3.57 ms` vs. `3.70 ms`/img) with zero FLAME at inference. Per-region MediaPipe NME auditing also exposed a systematic eyebrow offset (`0.0808` even on SMIRK-FLAME), so Stage 2 zeros brow landmark weights (`0..26`) and supervises eyes and lips cleanly.

**Unseen CelebA + FFHQ validation grid (Stage 1 20k, Epoch 15)** (Input, FLAME teacher render, GNM `hockey_mask` render, frozen `SmirkGenerator` reconstruction):

<img src="docs/results/stage1_teacher_celeba_ffhq_20k/val_epoch_0015.png" width="520" alt="Phase 2 Stage 1 20k unseen CelebA+FFHQ validation grid" />

**Standalone zero-FLAME `demo_gnm.py` output (Stage 1 20k `best.pt`)** (Input, GNM `hockey_mask` render, frozen `SmirkGenerator` reconstruction):

<img src="docs/results/stage1_teacher_celeba_ffhq_20k/demo_test_image1.png" width="540" alt="Phase 2 Stage 1 20k standalone GNM demo" />

## Phase 2 Stage 2 Milestone (`docs/results/stage2_selfsup_feed/`)

Fine-tuned `GNMEncoder` from `stage1_teacher_celeba_ffhq_20k/best.pt` for 10 epochs with **zero FLAME** (`--stage selfsup`) on 9 FEED subjects (`7` train / `2` unseen val subjects via `--split-by-folder --val-ratio 0.2`, 50 deterministic frames/video across 24 non-tongue sequences) mixed 1:1 with CelebA+FFHQ replay, using photometric L1 (`1.0`), spatial gradient L1 (`0.5`), frozen VGG16 perceptual (`0.08`), brow-excluded MediaPipe inner-face landmark MSE (`3.5`) + lip/eye detail (`6.0`), frozen `shape_encoder` (`--freeze-shape`), and a zero-FLAME Stage 1 identity/camera anchor (`0.25`).

Over 10 epochs, unseen FEED validation converged smoothly (`val_total` `0.08428 -> 0.08180`, `val_lm` `0.00169 -> 0.00139` [-17.8%], `val_lip` `0.00060 -> 0.00040` [-33.3%], `val_anc` `0.00064`) while CelebA+FFHQ replay improved (`replay_lm` `0.00049 -> 0.00039` [-20.4%], `replay_recon` `0.05610 -> 0.05589`).

**Unseen expressive FEED subjects (`feed_v1` `val`, 300 frames across 2 unseen subjects — Per-Region MediaPipe NME):**

| Model | Brows (17..26) | Nose (27..35) | Eyes (36..47) | Outer Lips (48..59) | Inner Lips (60..67) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SMIRK-FLAME (baseline) | `0.0947` | `0.0650` | `0.0402` | `0.0726` | `0.0715` |
| `stage1_teacher_celeba_ffhq_20k` | `0.0902` | `0.0820` | `0.0457` | `0.0803` | `0.0791` |
| **`stage2_selfsup_feed`** | **`0.0873`** | **`0.0567`** | **`0.0339`** | **`0.0410`** | **`0.0433`** |

**Held-out in-the-wild faces (`celeba_ffhq_20k_v1` `val`, 300 images — no-forgetting check):**

| Model | Sil. IoU | Render L1 | Inner NME | Face L1 | Mouth L1 | PSNR (dB) | SSIM (11x11) | GPU ms/img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMIRK-FLAME (baseline) | `1.0000` (ref) | `0.00000` (ref) | `0.0438` | `0.04986` | `0.05096` | `25.31` | `0.8395` | `3.43` |
| `stage1_teacher_celeba_ffhq_20k` | `0.9632` | `0.02956` | `0.0445` | `0.04951` | `0.05086` | `25.32` | `0.8399` | `3.08` |
| **`stage2_selfsup_feed`** | `0.9457` | `0.04871` | **`0.0351`** | **`0.04924`** | **`0.05077`** | **`25.35`** | **`0.8403`** | **`3.31`** |

Stage 2 cuts unseen FEED outer-lip NME by **48.9%** (`0.0803 -> 0.0410`) and inner-lip NME by **45.3%** (`0.0791 -> 0.0433`) relative to Stage 1 (beating SMIRK-FLAME by **43.5%** and **39.4%**), while simultaneously beating SMIRK-FLAME on held-out CelebA+FFHQ Face L1 (`0.04924`), Mouth L1 (`0.05077`), PSNR (`25.35 dB`), local `11x11` SSIM (`0.8403`), Inner NME (`0.0351`), and GPU latency (`3.31 ms/img`).

**Unseen FEED validation grid (Stage 2, Epoch 10)** (Input, GNM `hockey_mask` render, frozen `SmirkGenerator` reconstruction):

<img src="docs/results/stage2_selfsup_feed/val_epoch_0010.png" width="440" alt="Phase 2 Stage 2 unseen FEED validation grid" />

**Standalone zero-FLAME `demo_gnm.py` outputs (Stage 2 `best.pt`, `--render_orig`)** showing frown and asymmetric wink/smirk geometry:

<p>
  <img src="docs/results/stage2_selfsup_feed/test_image1.png" width="540" alt="Phase 2 Stage 2 standalone GNM demo test_image1" />
  <img src="docs/results/stage2_selfsup_feed/test_image2.png" width="540" alt="Phase 2 Stage 2 standalone GNM demo test_image2" />
</p>

## Final Frozen-Translator Model: `SMIRK-GNM (Full)` (`stage2_contact_w100_lap150_10ep`)

Scaling from `stage2_selfsup_feed`, we resolved three core 3D vision bottlenecks while keeping `SmirkGenerator` frozen and using **zero FLAME in Stage 2 and at inference** (`35.20M` total params vs. `35.04M` for `SMIRK-FLAME`):

1. **Robust Stage 1 (`S1-Robust`):** Mixed `FEED` + `8k CelebA+FFHQ` replay, frozen SMIRK expression backbone, exact $2\times 3$ affine jitter, encoder-input-only forehead occlusion/blur, and shift-invariant brow + nose-mouth scrunch supervision.
2. **Semantic & Geometric Stage 2 (`SMIRK-GNM (Full)`):** Added frozen Apache-2.0 DINOv2 ViT-S/14 semantic loss (train-only) and canonical 3D **cross-boundary lip/eyelid contact + light surface Laplacian** regularization (`contact_weight=100, laplacian_weight=150`), cutting closed-lip depth shear $|\Delta Z|/s$ by **`5.2×–9.5×`** and mesh Laplacian roughness by **`24%–26%`**.
3. **Comprehensive Rigor & Benchmarks** (full tables in [`docs/REPORT.md`](docs/REPORT.md) and [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)):
   - **Frozen-translator parity (`N=300`):** Beats `SMIRK-FLAME` on unseen FEED PSNR (`+0.123 ± 0.069 dB`, `27.17` vs `27.04`), Mouth L1 (`0.04749` vs `0.04873`), and DINOv2 (`0.9479`), and ties PSNR on held-out CelebA+FFHQ (`25.29 dB`, Face L1 `0.04939`) at `3.13 ms/img`.
   - **8-Subject Unseen FEED (`N=800`):** `+0.097 ± 0.046 dB` PSNR, `-0.00099` Face L1, `-0.00098` Mouth L1, `0.0630` Inner NME (`-19.8%` vs FLAME), `2.54 mm` Procrustes 3D parity.
   - **Exact SMIRK CVPR'24 Table 2 Fresh 5-Epoch UNet (`N=300`):** Eliminates FLAME-generator bias; beats `SMIRK-FLAME` on Face L1 (`0.04773` vs `0.04888` FEED; `0.06596` vs `0.06753` CelebA), Mouth L1 (`0.05655` / `0.06833`), and PSNR (`+0.085` / `+0.062 dB`).
   - **Systems & Disentanglement:** `2.5×–2.8×` more expression-invariant identity shape codes than FLAME; faster end-to-end GPU latency (`31.64` vs `33.32 ms` at `B=1`, `2.22×–3.70×` `hockey_mask` blendshape speedup); temporal parity on `dafoe.mp4` (`99 frames`, `Render ΔL1 0.03358` vs `0.03329`); clean `4×4` identity × expression transfer.

**Stage 1 → Stage 2 ablation progression** (compact 4-row preview; [full 8-row figure](docs/results/cv_upgrade/ablation_progression_clay_boxes.png)):

<img src="docs/results/cv_upgrade/ablation_progression_preview.png" width="780" alt="Stage 1 to Stage 2 ablation progression (4-row preview)" />

**Canonical 3D contact + Laplacian cleanup** (compact 4-row preview; [full 8-row figure](docs/results/research_exp/contact_stage2_clay_compare.png)):

<img src="docs/results/research_exp/contact_stage2_clay_preview.png" width="720" alt="Canonical 3D contact and Laplacian clay comparison (4-row preview)" />

**In-the-wild temporal stability (`dafoe.mp4`) and `4×4` expression transfer (`SMIRK-GNM (Full)`):**

<p>
  <img src="docs/results/research_exp/dafoe_final_compare_keyframes.png" width="540" alt="dafoe.mp4 temporal keyframe comparison" />
</p>
<p>
  <img src="docs/results/research_exp/transfer_final_4x4_clay.png" width="380" alt="4x4 3D clay expression transfer" />
  <img src="docs/results/research_exp/transfer_final_4x4_recon.png" width="380" alt="4x4 photorealistic neural expression transfer" />
</p>

## Post-Report Phase 2 Extensions (`exp/option2-adapter-gan-sapiens2`)

To close the remaining frozen-FLAME-translator domain gap without sacrificing 3D geometry, we ran a controlled 3-track study (Tracks A–C) followed by decoupled PatchGAN polish and a native MediaPipe-68 + spectral prior exploration:

1. **Tracks A–C (`ClayAdapter` vs. Joint PatchGAN vs. Meta Sapiens 2 `0.1b`):**
   - **Track A (`opt2_trackA_clay_adapter_10ep`, 10 ep):** Frozen `SmirkGenerator` + residual `ClayAdapter` (`ch=32`, `11,075` params) + DINOv2 (`val_recon=0.04366`, `val_lm=0.00133`, `val_cnt=7.64e-7`).
   - **Track B (`opt2_trackB_unfrozen_gen_gan_10ep`, 10 ep):** Joint unfrozen `SmirkGenerator` + PatchGAN (`gan=0.02`) sharpened 2D (`val_recon=0.04136`, `val_sem=0.0276`) but drifted 3D landmarks (`0.00145`) and contact (`3.71e-6`).
   - **Track C (`opt2_trackC_clay_sapiens2_resumed_9ep`, 9 ep):** Frozen `SmirkGenerator` + `ClayAdapter` + **Meta Sapiens 2 `0.1b` (`sap2=0.15`, offloaded to `cuda:1`)** achieved the best 3D brow (`0.00134`), lip (`0.00049`), scrunch (`0.00123`), and Laplacian (`1.75e-6`) geometry across Tracks A–C (`val_sap2=0.0390`, `val_roisap2=0.2648`).
2. **Decoupled `SMIRK-GNM (Sapiens 2 + PatchGAN)` (`opt2_trackC_plus_frozen_enc_gan_4ep`, Primary Live-Demo Model):** Resumed from Track C (`opt2_trackC_clay_sapiens2_resumed_9ep/best.pt`) with `--freeze-encoder --unfreeze-generator` and spectral-norm `PatchGANDiscriminator` (`662,977` train-only params, `gan=0.02`, 4 ep), locking Track C's Sapiens 2 3D geometry bit-for-bit (`val_lm=0.00135`, `val_brow=0.00134`) while dropping `val_recon` to `0.04015`:

| Split (`N=300`) | Model | Face L1 ↓ | Mouth L1 ↓ | PSNR (dB) ↑ | SSIM ↑ | Blind AlexNet ↓ | DINOv2 ↑ | GPU ms/img | 3D Parity (mm) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CelebA+FFHQ Val** | `SMIRK-FLAME` | `0.04994` | `0.05104` | `25.30` | `0.8396` | `0.4066` | `0.9354` | `3.31` | ref |
| **CelebA+FFHQ Val** | **`SMIRK-GNM (Sapiens 2 + PatchGAN)`** | **`0.04548`** | **`0.04594`** | **`25.60`** | **`0.8476`** | **`0.3552`** | **`0.9615`** | **`3.05`** | `2.37 / 5.37` |
| **FEED Val** | `SMIRK-FLAME` | `0.03999` | `0.04805` | `27.13` | `0.8632` | `0.3499` | `0.9471` | `3.25` | ref |
| **FEED Val** | **`SMIRK-GNM (Sapiens 2 + PatchGAN)`** | **`0.03533`** | **`0.04168`** | **`27.77`** | **`0.8770`** | **`0.2976`** | **`0.9754`** | **`3.06`** | `2.51 / 5.71` |

3. **Joint Unfrozen-Generator Negative Diagnostic (`stage2_clean_smirk_spectral_sap2_5ep`):** Unfreezing `SmirkGenerator` jointly with the encoder let `val_cyc` drop via a 2D shortcut while 3D `val_lm` worsened every epoch (`0.00209 → 0.00231`), confirming that 3D geometry and translator adaptation must stay decoupled.
4. **Graph-Fourier Spectral Prior (`power=0.75`) + Sapiens 2 `0.1b` (`sap2=0.12`) + Native Apache-2.0 MediaPipe-68 Barycentric Regressor:** `stage2_native_mp68_spectral_sap2_5ep` cut `val_brow` >4× (`0.01315 → 0.00318`, `val_sap2=0.0396`) across 5 epochs; decoupled GAN polish (`opt2_native_mp68_frozen_enc_gan_{4ep,sharp_4ep}`) improved brow/open-mouth range, while 100%-zoom OOD inspection caught a subtle closed-lip parting slit from single-pose neutral inner-lip baking—selecting **`SMIRK-GNM (Sapiens 2 + PatchGAN)`** as the primary live-demo model and deferring multi-pose `canonical_face_model.obj` registration to Phase 2.
5. **Live Multi-Model Demo & MLflow Tracking:** Added `scripts/live_demo.py` (zero-dependency web/CLI side-by-side demo) and `scripts/sync_mlflow.py` (full historical backfill, `experiment_runs.jsonl` ledger sync, and artifact tracking).

**Option 2 visual comparison (`SMIRK-FLAME` vs. `SMIRK-GNM + PatchGAN` vs. `Native MP-68 + PatchGAN-Sharp`) and native MediaPipe-68 barycentric hit verification:**

<p>
  <img src="docs/results/option2_gan/option2_gan_showcase.png" width="760" alt="Option 2 decoupled PatchGAN showcase comparison (4-row preview)" />
</p>
<p>
  <img src="docs/results/option2_gan/gnm_mediapipe_68_verify.png" width="320" alt="Native Apache-2.0 MediaPipe-68 barycentric landmark verification on neutral GNM" />
</p>

## Documentation & Tracking

- **Full Technical Report:** [`docs/REPORT.md`](docs/REPORT.md)
- **Complete Experiment, Table & Figure Registry:** [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)
- **Structured Engineering Ledger (ADRs, Milestones, Bugs):** [`docs/engineering_log.json`](docs/engineering_log.json)
- **MLflow Sync & Backfill:** `scripts/sync_mlflow.py` (`--backfill`, `--ledger`, `--eval-json`, `--extra-artifacts-dir`)

## Releases

- **`v0.8.0-option2-sapiens2-patchgan`**: Merged Option 2 extensions onto `main` — Tracks A–C (`ClayAdapter`, joint PatchGAN, Meta Sapiens 2 `0.1b`), decoupled `SMIRK-GNM (Sapiens 2 + PatchGAN)` (`25.60/27.77 dB` PSNR, `0.3552/0.2976` blind AlexNet, `3.05 ms/img`), Graph-Fourier spectral prior, native Apache-2.0 MediaPipe-68 barycentric regressor, zero-dependency live multi-model web/CLI demo (`scripts/live_demo.py`), standardized CV nomenclature, and full MLflow external artifact sync.
- **`v0.7.0-final-report-submission`**: Frozen CSE 527 final report submission snapshot (`docs/final-report-polish`) — publication-ready figures (`scripts/plot_report_figures.py`), full appendix galleries, polished `docs/REPORT.md` / `docs/EXPERIMENT_LOG.md`, and complete MLflow backfill (`scripts/sync_mlflow.py`).
- **`v0.6.0-contact-laplacian-final`**: Final frozen-translator model `SMIRK-GNM (Full)` (`stage2_contact_w100_lap150_10ep`), SMIRK CVPR'24 Table 2 fresh-UNet benchmark, 8-subject unseen FEED eval (`N=800`), direct 3D mesh quality & multi-view consistency, `dafoe.mp4` temporal evaluation, `4×4` expression transfer, and MLflow backfill.
- **`v0.5.1-causal-diagnostics`**: Causal architectural ablations (zero-FLAME from scratch, unfrozen generator without GAN, single-image GNM basis ceiling, video jitter, and expression transfer).
- **`v0.4.2-stage2-robust-semantic`**: Robust affine/occlusion/blur augmentation, nose-mouth scrunch loss, frozen DINOv2 semantic loss, and paired 95% CI evaluation with blind AlexNet.
- **`v0.4.0-stage2-selfsup-feed`**: First zero-FLAME Stage 2 self-supervised fine-tuning on FEED with CelebA+FFHQ replay.
- **`v0.3.0-stage1-encoder`**: Completed Phase 2 Stage 1 `GNMEncoder` training pipeline (`train_encoder.py`, `prepare_dataset.py`, `download_celeba.py`, `demo_gnm.py`), config-driven `Makefile` launcher, dataset registry (`configs/datasets.json`) with `manifest_sha256` provenance, centralized `runtime.py`, repo-scoped lightweight CI (`.github/workflows/ci.yml`), structured engineering ledger (`docs/engineering_log.json`), and verified Stage 1 v2 CelebA 5k zero-FLAME demo results.
- **`v0.2.2`**: Added dual environment specifications (`configs/env_baseline_server.md` for unmodified baseline SMIRK GPU training and inference, and `configs/env_modern_local.md` with `patches/smirk_working_tree.patch` for modern/Mac local development).
- **`v0.2.1`**: Aligned codebase with unmodified upstream baseline SMIRK for server GPU runs. Removed the Mac-only `patches/smirk_working_tree.patch`, switched defaults to baseline `trained_models/SMIRK_em1.pt`, `assets/FLAME2020/generic_model.pkl`, and `datasets.base_dataset.create_mask` (with local fallbacks), added `--device` GPU rendering support in `fit_single.py`, and made `torch.load` compatible across PyTorch 1.x and 2.x.
- **`v0.2.0`**: Behavior-preserving clean-code refactor across `src/smirk_gnm/` and `scripts/`. Added shared neutral-camera and skin-mask helpers in `gnm_renderer.py`, extracted pure-stdlib PNG and heatmap logic into `heatmap.py`, decomposed `fit_single.py` and diagnostic scripts into smaller typed helpers with explicit validation, and added `tests/test_heatmap.py` (byte-identical heatmap output verified).
- **`v0.1-phase1-hockey-mask`** (`9846b9c`): Initial repository release establishing standalone GNM `hockey_mask` fitting (`fit_single.py`), 6x error visualization (`make_diff_heatmap.py`), the `GNMEncoder` and `GNMRenderer` scaffold, and Phase 1 compatibility benchmarks (`0.962` to `0.969` silhouette IoU, `0.0092` to `0.0133` face MAE vs. FLAME).

## Git Workflow

- **Object format**: Uses `sha256` hashing (requires Git >= 2.42).
- **Branches and checks**: Keep `main` runnable. Develop on focused feature branches and run `python -m unittest discover -s tests -v` before merging.
- **Artifact policy**: Do not commit `outputs/`, checkpoints, meshes, `.npz` dumps, archives, or `.env`.
- **Release tracking**: Document every new tag's scope and changes under **Releases** above. Do not move pushed tags.
