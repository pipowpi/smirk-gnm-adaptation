# smirk-gnm

Adapting [SMIRK](https://github.com/georgeretsi/smirk) (CVPR 2024) to use Google's Apache-2.0 [GNM](https://github.com/google/GNM) head model instead of [FLAME](https://flame.is.tue.mpg.de/).

FLAME has 5,023 vertices, 50 expression components, and a non-commercial license. GNM provides 17,821 vertices and 383 regional expression components under Apache 2.0. This repo replaces FLAME with GNM inside SMIRK's pipeline while keeping the MobileNetV3-Large encoder structure and real-time GPU latency, with zero FLAME dependency in Stage 2 training or at inference.

## Summary Results

All models run at ~3.1 ms/img on an RTX 2080 Ti (35.20M params for SMIRK-GNM vs. 35.04M for SMIRK-FLAME).

| Split (N=300) | Model | Face L1 ↓ | Mouth L1 ↓ | PSNR (dB) ↑ | SSIM ↑ | Blind AlexNet ↓ | DINOv2 ↑ | 3D Parity (mm) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CelebA+FFHQ | SMIRK-FLAME (baseline) | 0.04994 | 0.05104 | 25.30 | 0.8396 | 0.4066 | 0.9354 | ref |
| CelebA+FFHQ | SMIRK-GNM (Full, frozen gen) | 0.04939 | 0.05077 | 25.29 | 0.8398 | 0.4124 | 0.9357 | 2.46 / 5.51 |
| CelebA+FFHQ | **SMIRK-GNM (Sapiens 2 + PatchGAN)** | **0.04548** | **0.04594** | **25.60** | **0.8476** | **0.3552** | **0.9615** | 2.37 / 5.37 |
| FEED Val | SMIRK-FLAME (baseline) | 0.03999 | 0.04805 | 27.13 | 0.8632 | 0.3499 | 0.9471 | ref |
| FEED Val | SMIRK-GNM (Full, frozen gen) | 0.04020 | 0.04749 | 27.17 | 0.8640 | 0.3554 | 0.9479 | 2.56 / 5.78 |
| FEED Val | **SMIRK-GNM (Sapiens 2 + PatchGAN)** | **0.03533** | **0.04168** | **27.77** | **0.8770** | **0.2976** | **0.9754** | 2.51 / 5.71 |

Notes:
- **SMIRK-GNM (Full)** (`stage2_contact_w100_lap150_10ep`) keeps SMIRK's pretrained FLAME `SmirkGenerator` completely frozen. On 8 unseen FEED subjects (N=800), it improves PSNR by +0.097 ± 0.046 dB and cuts inner-face NME by 19.8% (0.0630 vs. 0.0786). Under SMIRK's fresh 5-epoch UNet benchmark (Table 2), it beats SMIRK-FLAME on Face L1, Mouth L1, and PSNR on both splits.
- **SMIRK-GNM (Sapiens 2 + PatchGAN)** (`opt2_trackC_plus_frozen_enc_gan_4ep`) is our primary live-demo model. It trains the 3D encoder with a frozen generator, a 11k-param residual `ClayAdapter`, and Meta Sapiens 2 `0.1b` perceptual loss (Track C), then freezes the encoder and adapts `SmirkGenerator` for 4 epochs with a spectral-norm PatchGAN discriminator so 3D geometry stays bit-for-bit locked.

## Visual Comparisons

**Decoupled Sapiens 2 + PatchGAN vs. SMIRK-FLAME and Native MP-68** (4-row preview across OOD and unseen FEED faces):

<img src="docs/results/option2_gan/option2_gan_showcase.png" width="760" alt="Option 2 model comparison" />

**3D contact and Laplacian regularization** (4-row preview; [full 8-row figure](docs/results/research_exp/contact_stage2_clay_compare.png)):

<img src="docs/results/research_exp/contact_stage2_clay_preview.png" width="720" alt="3D contact and Laplacian clay comparison" />

**Stage 1 to Stage 2 ablation progression** (4-row preview; [full 8-row figure](docs/results/cv_upgrade/ablation_progression_clay_boxes.png)):

<img src="docs/results/cv_upgrade/ablation_progression_preview.png" width="760" alt="Stage 1 to Stage 2 ablation progression" />

**In-the-wild video (`dafoe.mp4`) and 4x4 expression transfer (`SMIRK-GNM (Full)`):**

<p>
  <img src="docs/results/research_exp/dafoe_final_compare_keyframes.png" width="540" alt="dafoe.mp4 keyframe comparison" />
</p>
<p>
  <img src="docs/results/research_exp/transfer_final_4x4_clay.png" width="370" alt="4x4 clay expression transfer" />
  <img src="docs/results/research_exp/transfer_final_4x4_recon.png" width="370" alt="4x4 neural expression transfer" />
</p>

<details>
<summary>Earlier Phase 1, Stage 1, Stage 2, and Native MP-68 verification figures</summary>

- **Phase 1 single-image `hockey_mask` fit** (0.962-0.969 silhouette IoU, 0.0092-0.0133 RGB MAE vs. FLAME): [comparison](docs/results/phase1_hockey_mask/comparison.png) | [6x error heatmap](docs/results/phase1_hockey_mask/diff_heatmap.png)
- **Stage 1 teacher warm-start (CelebA+FFHQ 20k)**: [val grid](docs/results/stage1_teacher_celeba_ffhq_20k/val_epoch_0015.png) | [demo test_image1](docs/results/stage1_teacher_celeba_ffhq_20k/demo_test_image1.png) | [demo test_image2](docs/results/stage1_teacher_celeba_ffhq_20k/demo_test_image2.png)
- **Initial Stage 2 zero-FLAME FEED run**: [val grid](docs/results/stage2_selfsup_feed/val_epoch_0010.png) | [demo test_image1](docs/results/stage2_selfsup_feed/test_image1.png) | [demo test_image2](docs/results/stage2_selfsup_feed/test_image2.png)
- **Native Apache-2.0 MediaPipe-68 barycentric regressor (68/68 surface hits)**: [neutral GNM verification](docs/results/option2_gan/gnm_mediapipe_68_verify.png)

</details>

## How It Works

```mermaid
flowchart LR
    IMG["Input Image (224x224)"] --> ENC["GNMEncoder (3x MobileNetV3-Large)"]
    ENC -->|"170 id + 350 expr + 6 pose/cam"| GNM["GNM Head (17,821 verts)"]
    GNM --> REN["GNMRenderer (hockey_mask, 8,870 tris)"]
    IMG --> MSK["Sparse Face Masking"]
    REN --> MSK
    REN --> GEN["SmirkGenerator (+ optional ClayAdapter)"]
    MSK --> GEN
    GEN --> REC["Reconstructed Face (224x224)"]
```

1. **Front-face rendering (`GNMRenderer`):** Uses GNM's native `hockey_mask` vertex group (8,870 triangles) directly inside PyTorch3D so GNM matches SMIRK's expected clay silhouette without FLAME. Slicing blendshapes to `hockey_mask` also speeds up 3DMM decoding by 2.22x (B=1) to 3.70x (B=8), making end-to-end GPU latency faster than FLAME (31.64 vs. 33.32 ms at B=1).
2. **Active facial subspace (`GNMEncoder`):** Predicts 170 facial identity dims, 350 regional expression dims, and 6 pose/camera dims, zeroing the 33 tongue/pupil dims and non-face neck/ear dims.
3. **Two-stage training:**
   - **Stage 1 (`--stage teacher`):** Warm-starts `GNMEncoder` from frozen SMIRK-FLAME clay renders and landmarks on FEED + 8k CelebA/FFHQ with affine, occlusion, and blur augmentations.
   - **Stage 2 (`--stage selfsup`):** Drops FLAME completely. Fine-tunes expression and pose through the frozen generator using photometric L1, VGG16, DINOv2 (or Sapiens 2 `0.1b`), MediaPipe inner-face landmarks, a Stage 1 anchor, and canonical 3D lip/eyelid contact + surface Laplacian regularization.
   - **Optional decoupled translator polish:** Freezes the encoder (`--freeze-encoder --unfreeze-generator`) and adapts `SmirkGenerator` + `ClayAdapter` for 4 epochs with a PatchGAN discriminator.

## Setup & Usage

Two dependency profiles are documented under `configs/`:
- `configs/env_baseline_server.md` for GPU training/eval on unmodified upstream SMIRK (`c7de404c4389`) and GNM (`846ab76b95d1`).
- `configs/env_modern_local.md` for local macOS development (with `patches/smirk_working_tree.patch`).

Upstream repos, datasets, and weights (`SMIRK_em1.pt`, `gnm_head.npz`, `face_landmarker.task`, and Stage 1 FLAME `generic_model.pkl`) stay outside this repo.

```bash
# Run unit tests (72 tests; stdlib subset runs without PyTorch)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Standalone zero-FLAME image demo
python scripts/demo_gnm.py \
  --input_path "$SMIRK_REPO/samples/test_image1.png" \
  --encoder_checkpoint outputs/opt2_trackC_plus_frozen_enc_gan_4ep/best.pt \
  --crop --use_smirk_generator --out_path outputs/demo_gnm

# Interactive multi-model web/CLI live demo
python scripts/live_demo.py --help

# Stage 1 teacher warm-start -> Stage 2 zero-FLAME fine-tuning
python scripts/train_encoder.py --stage teacher --data-dir outputs/dataset --output-dir outputs/stage1 --epochs 15
python scripts/train_encoder.py --stage selfsup --data-dir outputs/dataset --resume outputs/stage1/best.pt --output-dir outputs/stage2 --epochs 10

# Sync historical runs and experiment_runs.jsonl to local MLflow
export MLFLOW_HOME="$HOME/mlflow_store"
python scripts/sync_mlflow.py --backfill --ledger outputs/experiment_runs.jsonl
```

## Repository Layout

```text
smirk-gnm/
├── src/smirk_gnm/        # Core library (encoder, renderer, geometry, losses, datasets, tracking)
├── scripts/              # Training, eval, live demo, gallery/figure generation, MLflow sync
├── tests/                # 72 unit tests (geometry, losses, tracking, static/stdlib guards)
├── configs/              # Environment specs, dataset registry, experiment JSON configs
├── patches/              # Optional upstream SMIRK patch for modern local Python/PyTorch
└── docs/                 # REPORT.md, EXPERIMENT_LOG.md, engineering_log.json, curated results/
```

## Documentation

- [Final Report PDF (`docs/report/SMIRK_GNM_Final_Report.pdf`)](docs/report/SMIRK_GNM_Final_Report.pdf) & [Presentation Slides (`docs/report/SMIRK_GNM_Final_Presentation.pptx`)](docs/report/SMIRK_GNM_Final_Presentation.pptx)
- [Technical Report (`docs/REPORT.md`)](docs/REPORT.md): Concise GitHub summary of method, equations, results, and ablations.
- [Experiment & Figure Registry (`docs/EXPERIMENT_LOG.md`)](docs/EXPERIMENT_LOG.md): Full provenance table for every training run, eval script, and figure.
- [Engineering Ledger (`docs/engineering_log.json`)](docs/engineering_log.json): Machine-readable log of design decisions, runs, and bug fixes.

## Releases

- `v0.8.0-option2-sapiens2-patchgan`: Option 2 extensions on `main` (Tracks A-C with `ClayAdapter` and Sapiens 2 `0.1b`, decoupled PatchGAN polish, Graph-Fourier spectral prior, native MediaPipe-68 regressor, `scripts/live_demo.py`, and MLflow sync updates).
- `v0.7.0-final-report-submission`: Frozen CSE 527 final report submission snapshot (`docs/final-report-polish`, publication figures, appendix galleries, and MLflow backfill).
- `v0.6.0-contact-laplacian-final`: `SMIRK-GNM (Full)` with canonical 3D contact + Laplacian regularization, SMIRK Table 2 fresh-UNet eval, 8-subject FEED eval, video jitter, and 4x4 transfer.
- `v0.5.1-causal-diagnostics`: Scratch, unfrozen-generator, basis-ceiling, video jitter, and transfer ablations.
- `v0.4.2-stage2-robust-semantic`: Affine/occlusion/blur augmentation, scrunch loss, frozen DINOv2 loss, and paired 95% CI evaluation.
- `v0.4.0-stage2-selfsup-feed`: First zero-FLAME Stage 2 self-supervised fine-tuning on FEED with CelebA+FFHQ replay.
- `v0.3.0-stage1-encoder`: Stage 1 `GNMEncoder` training pipeline, dataset registry, CI workflow, and CelebA 5k zero-FLAME demo.
- `v0.2.0` - `v0.2.2`: Clean refactor, baseline server alignment, and dual environment profiles.
- `v0.1-phase1-hockey-mask`: Initial standalone `hockey_mask` fitting and compatibility benchmarks.

## Git Workflow

- Repo uses SHA-256 object hashing (requires Git >= 2.42).
- Keep `main` runnable and run `PYTHONPATH=src python3 -m unittest discover -s tests -v` before merging.
- Do not commit `outputs/`, `.pt` checkpoints, meshes, `.npz` dumps, archives, or `.env`.
- Document new tags under **Releases** and do not move pushed tags.
