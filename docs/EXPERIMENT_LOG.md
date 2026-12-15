# SMIRK-GNM Experiment & Figure Log

Provenance table mapping every training run, evaluation table, and tracked figure in `docs/results/` to its dataset, trainable modules, hyperparameters, targets, and script or config.

## 1. Model Components

| Component | Dimensions / Details | Stage 1 | Stage 2 | Inference |
| --- | --- | --- | --- | --- |
| GNM model | 17,821 verts; 253 id + 383 expr (`hockey_mask`: 8,870 tris) | Frozen | Frozen | Frozen |
| Active GNM subspace | 170 facial id + 350 regional expr + 6 pose/cam (33 tongue/pupil zeroed) | Active | Active | Active |
| `shape_encoder` | MobileNetV3-Large + linear head (170 dims) | Trainable (after warmup) | Frozen (`freeze_shape=true`) | Frozen |
| `expression_encoder` | MobileNetV3-Large + linear head (350 dims) | Head only in `S1-Expr`/`S1-Robust` | Trainable | Frozen |
| `pose_encoder` | MobileNetV3-Large + linear head (6 dims) | Trainable (after warmup) | Trainable (S1 anchor 0.25) | Frozen |
| `SmirkGenerator` | 6-ch to 3-ch UNet (`init_features=32`, 5 res blocks, 31.38M params) | Frozen | Frozen (unfrozen in decoupled GAN polish) | Frozen |
| `ClayAdapter` (Option 2) | Residual 2D conv adapter (`ch=32`, 11,075 params) | — | Trainable (Option 2 runs) | Active (Option 2) |
| FLAME teacher | 5,023 verts, 50 expr, 300 shape | Frozen teacher | Removed | Removed |

## 2. Training Runs

### 2.1 Phase 1 — Single-Image Validation (`scripts/fit_single.py`)

| Run ID | Input | Optimized Params | Setup | Target | Artifacts |
| --- | --- | --- | --- | --- | --- |
| `phase1_hockey_mask` | `test_image1.png`, `test_image2.png` | Per-image 170 id + 350 expr + 6 pose/cam | Adam, `--hockey-mask` | FLAME clay render + 68 LM + frozen-gen RGB | `docs/results/phase1_hockey_mask/` |
| `michael_basis_ceiling` | `test_image1.png` | Per-image 170 id + 350 expr + 6 pose/cam | Adam, `--hockey-mask` | FLAME render & hull MAE (0.01999 vs. 0.01913) | `docs/REPORT.md` Table 2.4 |

### 2.2 Stage 1 — FLAME Teacher Distillation (`scripts/train_encoder.py --stage teacher`)

Shared settings: `seed=42`, `batch_size=8`, `full_dims=false`, Adam, frozen SMIRK-FLAME teacher renders/landmarks/reconstructions.

| Run ID (Label) | Dataset(s) | Trainable Modules | Key Hyperparameters | Config |
| --- | --- | --- | --- | --- |
| `stage1_teacher_celeba_5k` (`S1-5k v1`) | `celeba_5k_v1` | All 3 heads + backbones after ep 2 | 15 ep, `head_lr=3e-4`, `bb_lr=3e-5` | `configs/experiments/stage1_teacher_celeba_5k.json` |
| `stage1_teacher_celeba_5k_v2` (`S1-5k`) | `celeba_5k_v1` | Same | + lip detail, 3x mouth ROI, jaw 0.75, overshoot | `configs/experiments/stage1_teacher_celeba_5k_v2.json` |
| `stage1_teacher_celeba_ffhq_20k` (`S1-20k`) | `celeba_ffhq_20k_v1` (19,938 crops) | Same | 15 ep, v2 losses | `configs/experiments/stage1_teacher_celeba_ffhq_20k.json` |
| `stage1_teacher_expressive` (`S1-Expr`) | `feed_v1` + 8k CelebA/FFHQ replay | `shape` + `pose` (unfrozen ep 4), `expr` head only | 15 ep, cosine, `augment=true`, `brow=3.0` | `configs/experiments/stage1_teacher_expressive.json` |
| **`stage1_teacher_robust_aug` (`S1-Robust`)** | `feed_v1` + 8k CelebA/FFHQ replay | Same (`freeze_expression_backbone=true`) | 15 ep, `robust_augment=true` (affine + occlusion/blur), `brow=3.0`, `scrunch=3.0` | `configs/experiments/stage1_teacher_robust_aug.json` |
| `stage1_teacher_midface_crease` (negative) | `feed_v1` + 8k CelebA/FFHQ replay | All 3 backbones unfrozen | + `render_grad_weight=1.5`, `midface_roi_boost=2.0` | `configs/experiments/stage1_teacher_midface_crease.json` |

### 2.3 Stage 2 — Zero-FLAME Self-Supervised Fine-Tuning (`scripts/train_encoder.py --stage selfsup`)

Shared settings: zero FLAME, `seed=42`, `batch_size=8`, `head_lr=1e-4`, `backbone_lr=1e-5`, cosine LR (`0.1`), `freeze_shape=true`, S1 anchor (`0.25`), real RGB + VGG16 + MediaPipe inner-face landmarks, unless noted.

| Run ID (Label) | Init | Dataset(s) | Key Settings | Notes / Config |
| --- | --- | --- | --- | --- |
| `stage2_selfsup_feed` | `S1-20k` | `feed_v1` + 1:1 replay | 10 ep, `perc=0.08`, `lm=3.5`, `lip=6.0` | `configs/experiments/stage2_selfsup_feed.json` |
| `stage2_selfsup_cycle` (negative) | `S1-20k` | `feed_v1` + 2.5k replay | 10 ep, `brow=4.0`, `cycle=0.05` | Uncalibrated self-rolled cycle (`stage2_selfsup_cycle.json`) |
| `stage2_selfsup_brow_only` | `S1-20k` | `feed_v1` + 1:1 replay | 10 ep, `brow=4.0`, `cycle=0.0` | Control ablation |
| `stage2_from_s1exp_brow_only` (`S2-Brow`) | `S1-Expr` | `feed_v1` + 8k replay | 10 ep, `brow=4.0` | Resumed from `S1-Expr` |
| `stage2_from_s1exp_smirk_cycle` | `S1-Expr` | `feed_v1` + 8k replay | 10 ep, 2k expr bank, `cycle=0.002`, `brow=4.0` | `configs/experiments/stage2_selfsup_smirk_cycle.json` |
| `stage2_from_s1exp_semantic` | `S1-Expr` | `feed_v1` + 8k replay | 10 ep, `robust_augment`, DINOv2 `sem=0.12`, `scrunch=3.0` | `configs/experiments/stage2_from_s1exp_semantic.json` |
| `stage2_from_s1robust_semantic` (`S2-RobustSem`) | `S1-Robust` | `feed_v1` + 8k replay | Same as above from `S1-Robust` | `configs/experiments/stage2_from_s1robust_semantic.json` |
| `stage2_zero_flame_scratch` | Random init | `feed_v1` + 8k replay | 5 ep, `--allow-scratch-selfsup`, all encoders unfrozen | Dome-forehead collapse diagnostic |
| `stage2_unfrozen_gen` | `S1-Robust` | `feed_v1` + 8k replay | 5 ep, `--unfreeze-generator`, `gen_lr=1e-5`, no GAN | L1 blur / OOD mask halo diagnostic |
| `stage2_smooth_prior` | `S1-Robust` | `feed_v1` + 8k replay | 5 ep, `expr_prior_weight=5e-3` | Over-damped macro expressions |
| `stage2_laplacian_w500` / `w2000_huber` | `S1-Robust` | `feed_v1` + 8k replay | 5 ep, `lap=500` / `2000` (Huber) | Blind across lip slit; softens brows at 2000 |
| `stage2_contact_w100` (`S2-Contact100`) | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `contact=100`, `lap=0` | Cuts lip depth shear 5x-9x |
| **`stage2_contact_w100_lap150_10ep` (`SMIRK-GNM (Full)`)** | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `contact=100`, `lap=150`, `perc=0.06`, `sem=0.12` | Primary frozen-translator model (`stage2_contact_w100_lap150_10ep.json`) |
| `stage2_dyn_gradbal_10ep` (negative) | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `DynamicGradBalancer` (`geom_ratio=0.25`) | Damped expressions |
| `stage2_gnm_gen_adapted_10ep` (negative) | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `DynamicGradBalancer` + unfrozen gen | -0.156 dB CelebA Table 2 |
| `stage2_gnm_gen_adapted_static_10ep` | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, static weights + unfrozen gen (no GAN) | Ties Table 2; +0.022-0.031 blind AlexNet blur |
| `stage2_hero_no_dinov2_10ep` (`w/o DINOv2`) | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `semantic_weight=0.0` | -0.053 dB PSNR / +0.0026 AlexNet on CelebA |
| `stage2_hero_seed2_10ep` (`Seed 123`) | `S1-Robust` | `feed_v1` + 8k replay | 10 ep, `seed=123` | 0.006-0.06 dB PSNR, 0.01-0.02 mm 3D spread |

### 2.4 Post-Report Option 2 Extensions (Dec 14, 2026)

| Run ID (Label) | Init | Setup | Key Metrics | Outcome |
| --- | --- | --- | --- | --- |
| `opt2_trackA_clay_adapter_10ep` (Track A) | Stage 2 | 10 ep, frozen gen, `ClayAdapter ch=32`, DINOv2 | `val_total=0.18628`, `recon=0.04366`, `lm=0.00133`, `cnt=7.64e-7`, `lap=1.82e-6` | Clean 3D with `ClayAdapter` |
| `opt2_trackB_unfrozen_gen_gan_10ep` (Track B) | Stage 2 | 10 ep, joint unfrozen gen + PatchGAN (`gan=0.02`) | `val_total=0.51377`, `recon=0.04136`, `lm=0.00145`, `cnt=3.71e-6`, `cyc=0.67757` | Sharper 2D, but drifted 3D landmarks and contact |
| **`opt2_trackC_clay_sapiens2_resumed_9ep` (Track C)** | Stage 2 | 9 ep, frozen gen, `ClayAdapter ch=32`, Sapiens 2 `0.1b` (`sap2=0.15`, `cuda:1`) | `val_total=0.19378`, `recon=0.04374`, `sap2=0.0390`, `lm=0.00135`, `lip=0.00049`, `brow=0.00134`, `scr=0.00123`, `lap=1.75e-6` | Best 3D geometry across Tracks A-C; locked as 3D backbone |
| **`opt2_trackC_plus_frozen_enc_gan_4ep` (`SMIRK-GNM (Sapiens 2 + PatchGAN)`)** | Track C `best.pt` | 4 ep, `--freeze-encoder --unfreeze-generator`, `ClayAdapter`, PatchGAN (`gan=0.02`) | `val_total=0.09985`, `recon=0.04015`, `lm=0.00135`, `brow=0.00134`. CelebA: L1 0.04548, PSNR 25.60, AlexNet 0.3552, 3.05 ms. FEED: L1 0.03533, PSNR 27.77, AlexNet 0.2976, 3.06 ms. | **Primary live-demo model.** Locks Track C 3D geometry; cleanest OOD faces at 100% zoom. |
| `stage2_clean_smirk_spectral_sap2_5ep` (stopped ep 3) | `S1-Robust` | Joint unfrozen gen + `ClayAdapter` + spectral + Sapiens 2 + cycle | Ep 1->3: `val_cyc 0.583 -> 0.469`, but `val_lm 0.00209 -> 0.00231` | Negative diagnostic: 2D shortcut hurt 3D landmarks |
| `stage2_native_mp68_spectral_sap2_5ep` (`Native MP-68`) | `S1-Robust` | 5 ep, frozen gen, `ClayAdapter`, native MP-68 (68/68), spectral (`0.75`), Sapiens 2 (`0.12`) | `val_total=0.11788`, `recon=0.04398`, `lm=0.00196`, `brow=0.00318` (>4x drop), `sap2=0.0396` | Strong brow/open-mouth range |
| `opt2_native_mp68_frozen_enc_gan_4ep` | `Native MP-68` | 4 ep, `--freeze-encoder --unfreeze-generator`, `gan=0.005`, `gen_lr=1e-5` | `val_total=0.16027`, `recon=0.04000`, `sem=0.0349`, `ganc=4.28e-6` | Stable polish, softer 2D than Track C + GAN |
| `opt2_native_mp68_frozen_enc_gan_sharp_4ep` | `Native MP-68` | 4 ep, `gan=0.01`, `gen_lr=3e-5`, `gen_anc=0.1`, `sem=0.15` | `val_total=0.16073`, `recon=0.04004`, `sem=0.0290`, `ganc=1.42e-5` | 100%-zoom audit found slight OOD closed-lip gap (neutral bake); deferred to multi-pose registration |

## 3. Evaluation Scripts & Tables

| Table / Check | Script | Dataset(s) | Protocol Summary |
| --- | --- | --- | --- |
| Table 2.1 (Parity Ladder) | `scripts/eval_encoder.py` | `feed_v1` val (300), `celeba_ffhq_20k_v1` val (300) | Frozen `SmirkGenerator`, deterministic sparse mask, paired 95% CIs vs. `SMIRK-FLAME`. |
| Table 2.2 (8-subj FEED & ablations) | `scripts/eval_encoder.py` | `feed_extra_8subj_v1` (800), `feed_v1` / `celeba` (300) | Unseen 8-subject generalization + `Seed 123` and `w/o DINOv2` checks. |
| Table 2.3 (Fresh 5-ep UNet) | `scripts/eval_smirk_table2_unet.py` | Train: 4k FEED + 4k CelebA; Eval: 300/split | Exact SMIRK CVPR'24 Table 2 protocol (`L1 + 0.15 VGG16`, 5 ep, seed 42). |
| Table 2.4-2.5 (Causal & 3D Quality) | `scripts/eval_encoder.py`, `scripts/fit_single.py` | `feed_v1` (300), `celeba` (300), `test_image1.png` | Procrustes 3D parity (mm) + canonical 3D contact, $|\Delta Z|/s$, penetration, Laplacian. |
| Table 2.6 (Video Jitter) | `scripts/eval_video_jitter.py` | `dafoe.mp4` (99 frames, 30 fps) | Frame-to-frame landmark jitter, render $\Delta$L1, and GPU ms/frame. |
| Shape Invariance, Latency & OOD Audit | `scripts/run_vision_lead_checks.py` | `ID_10` (138), `ID_8` (162), `test_image1/2.png` | Per-subject Rel-L2 dispersion, CUDA-synced B=1/B=8 timing, MediaPipe ceiling, OOD oracle fit. |

## 4. Tracked Figures (`docs/results/`)

| Figure Path | Models Shown | Content | Script |
| --- | --- | --- | --- |
| `docs/results/phase1_hockey_mask/comparison.png`, `diff_heatmap.png` | `phase1_hockey_mask` vs. `SMIRK-FLAME` | Clay + recon comparison and 6x error heatmap | `scripts/fit_single.py`, `scripts/make_diff_heatmap.py` |
| `docs/results/stage1_teacher_celeba_5k_v2/*.png` | `S1-5k` | Val grid + standalone demo | `scripts/train_encoder.py`, `scripts/demo_gnm.py` |
| `docs/results/stage1_teacher_celeba_ffhq_20k/*.png` | `S1-20k` | Val grid + `test_image1/2` demos | `scripts/train_encoder.py`, `scripts/demo_gnm.py` |
| `docs/results/stage2_selfsup_feed/*.png` | `stage2_selfsup_feed` | Val grid + `test_image1/2` demos | `scripts/train_encoder.py`, `scripts/demo_gnm.py` |
| `docs/results/cv_upgrade/ablation_progression_clay_boxes.png` (`_preview.png`) | `SMIRK-FLAME` through `S2-RobustSem` | 8-row (and 4-row preview) clay progression with brow/lip boxes | `scripts/make_comparison_gallery.py` |
| `docs/results/research_exp/contact_stage2_clay_compare.png` (`_preview.png`) | `SMIRK-FLAME`, `S1-Robust`, `S2-RobustSem`, `S2-Contact100`, `SMIRK-GNM (Full)` | 8-row (and 4-row preview) 3D contact + Laplacian cleanup | `scripts/make_comparison_gallery.py` |
| `docs/results/research_exp/dafoe_final_compare_keyframes.png` | `SMIRK-FLAME`, `S1-Robust`, `S2-RobustSem`, `SMIRK-GNM (Full)` | `dafoe.mp4` keyframes (including `f=65`) | `scripts/eval_video_jitter.py` |
| `docs/results/research_exp/transfer_final_4x4_{clay,recon}.png` | `SMIRK-GNM (Full)` | 4x4 identity x expression transfer (clay + neural) | `scripts/make_expression_transfer_grid.py` |
| `docs/results/option2_gan/option2_gan_showcase.png` | `SMIRK-FLAME`, `SMIRK-GNM (Sapiens 2 + PatchGAN)`, `Native MP-68 + PatchGAN-Sharp` | 4-row clay + recon showcase (1568x926) | `scripts/make_comparison_gallery.py` |
| `docs/results/option2_gan/gnm_mediapipe_68_verify.png` | Native MediaPipe-68 regressor | 68/68 surface hit verification on neutral GNM | `scripts/build_mediapipe_regressor.py` |
| External MLflow PNGs (`fig1..3`, `mediapipe_ceiling_audit.png`, `oracle_ood_fit_comparison.png`, full 8-row Option 2 galleries) | Tracks A-C, `SMIRK-GNM (Full)`, `SMIRK-GNM (Sapiens 2 + PatchGAN)`, `Native MP-68` | Attached via `scripts/sync_mlflow.py --extra-artifacts-dir` | `scripts/plot_report_figures.py`, `scripts/run_vision_lead_checks.py` |
