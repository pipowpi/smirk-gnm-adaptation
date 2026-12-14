# SMIRK-GNM Experiment, Benchmark & Figure Registry

Complete provenance log mapping every **training run**, **evaluation table** (`docs/REPORT.md`, `docs/report/smirk_gnm_report.tex`), and **tracked figure** (`docs/results/`) to its exact **dataset**, **parameter class**, **hyperparameters**, **target / ground truth**, and **script / config**.

---

## 1. Parameter Classes & Model Architecture

| Component | Parameter Class / Dimensions | Role | Stage 1 | Stage 2 | Inference |
| --- | --- | --- | --- | --- | --- |
| **GNM Morphable Model** | `17,821` vertices; full space `253` id + `383` expr (`hockey_mask` front face: `8,870` tris) | Differentiable 3D head basis | Frozen | Frozen | Frozen |
| **Active GNM Subspace (`DEC-003`)** | **`170` facial identity** (`head_*`) + **`350` regional expression** (eye/lower-face) + **`6` pose/camera** (`3` rot, `1` scale, `2` trans); `33` tongue/pupil & neck/ear dims zeroed | Predicted by `GNMEncoder` (`full_dims=false`) | Active | Active | Active |
| **`shape_encoder`** | MobileNetV3-Large backbone + linear head (`170` dims) | Identity shape | Trainable (unfrozen after `freeze_backbone_epochs`) | **Frozen** (`freeze_shape=true`) | Frozen |
| **`expression_encoder`** | MobileNetV3-Large backbone + linear head (`350` dims) | Facial expression | Head trainable; backbone frozen in `S1-Expr` / `S1-Robust` (`freeze_expression_backbone=true`) | Trainable (head + backbone) | Frozen |
| **`pose_encoder`** | MobileNetV3-Large backbone + linear head (`6` dims) | Head rotation & orthographic camera | Trainable (unfrozen after `freeze_backbone_epochs`) | Trainable (anchored to S1 via $\lambda_{\text{anc}}=0.25$) | Frozen |
| **`SmirkGenerator`** | 6-ch → 3-ch UNet (`init_features=32, res_blocks=5`) | Neural clay-to-RGB translator | Frozen | Frozen (except `stage2_unfrozen_gen` diagnostic) | Frozen |
| **FLAME Teacher (`SmirkEncoder` + FLAME)** | `5,023` verts, `50` expr dims, `300` shape dims | Stage 1 teacher & evaluation baseline | Frozen teacher | **Removed (zero FLAME)** | **Removed (zero FLAME)** |

---

## 2. Training & Optimization Experiments

### 2.1 Phase 1 — Single-Image Validation (`scripts/fit_single.py`)

| Run ID | Dataset / Input | Parameter Class Optimized | Hyperparameters | Target / Ground Truth | Output / Script |
| --- | --- | --- | --- | --- | --- |
| `phase1_hockey_mask` | Upstream SMIRK demo faces (`test_image1.png`, `test_image2.png`) | Direct per-image latent optimization (`170` id + `350` expr + `6` pose/cam) | Adam, `--hockey-mask` (`8,870` tris, `180/255` albedo) | Frozen SMIRK-FLAME clay render + 68 landmarks + frozen `SmirkGenerator` RGB | `docs/results/phase1_hockey_mask/` (`scripts/fit_single.py`) |
| `michael_basis_ceiling` | `test_image1.png` (OOD bandana frown) | Direct per-image latent optimization (`170` id + `350` expr + `6` pose/cam) | Adam, `--hockey-mask` | Frozen SMIRK-FLAME render & hull MAE (`0.01999` vs `0.01913`) | Table 2.3 (`scripts/fit_single.py`) |

### 2.2 Phase 2 Stage 1 — FLAME Teacher Distillation (`scripts/train_encoder.py --stage teacher`)

*Common Stage 1 target:* Frozen `SMIRK-FLAME` clay render (`render_l1`), FLAME 2D landmarks (`lm_mse`), frozen-translator RGB (`recon_l1`), and silhouette overshoot penalty. All runs use `seed=42`, `batch_size=8`, `full_dims=false` (`170 id + 350 expr + 6 pose/cam`), and Adam.

| Run ID (Short Label) | Dataset(s) & Split | Parameter Class (Trainable) | Key Hyperparameters | Target / Losses | Config |
| --- | --- | --- | --- | --- | --- |
| `stage1_teacher_celeba_5k` (`S1-5k v1`) | `celeba_5k_v1` (5k train/val) | All 3 heads + backbones after ep 2 | `15 ep`, `head_lr=3e-4`, `bb_lr=3e-5`, `freeze_bb=2` | FLAME render L1 + LM MSE + recon L1 | `configs/experiments/stage1_teacher_celeba_5k.json` |
| `stage1_teacher_celeba_5k_v2` (`S1-5k`) | `celeba_5k_v1` (5k train/val) | All 3 heads + backbones after ep 2 | Same + lip-detail loss, 3× mouth-ROI boost, jaw `0.75`, prior `3e-5`, overshoot penalty | FLAME render/LM/lip/silhouette + recon L1 | `configs/experiments/stage1_teacher_celeba_5k_v2.json` |
| `stage1_teacher_celeba_ffhq_20k` (`S1-20k`) | `celeba_ffhq_20k_v1` (`19,938` faces: 10k CelebA + 10k FFHQ) | All 3 heads + backbones after ep 2 | `15 ep`, `head_lr=3e-4`, `bb_lr=3e-5`, `freeze_bb=2` | Same v2 FLAME teacher targets | `configs/experiments/stage1_teacher_celeba_ffhq_20k.json` |
| `stage1_teacher_expressive` (`S1-Expr`) | `feed_v1` (7 train / 2 unseen val subjects) + `8,000` `celeba_ffhq_20k_v1` replay | `shape` + `pose` (backbones unfrozen ep 4), `expr` **head only** (`freeze_expression_backbone=true`) | `15 ep`, `head_lr=3e-4`, `bb_lr=2e-5`, cosine (`0.1`), `augment=true`, `brow_detail_weight=3.0` | FLAME teacher + shift-invariant brow detail | `configs/experiments/stage1_teacher_expressive.json` |
| **`stage1_teacher_robust_aug` (`S1-Robust`)** | `feed_v1` + `8,000` `celeba_ffhq_20k_v1` replay | Same (`freeze_expression_backbone=true`, `freeze_bb=4`) | `15 ep`, `head_lr=3e-4`, `bb_lr=2e-5`, cosine, **`robust_augment=true`** (2×3 affine + forehead occlusion/blur), `brow=3.0`, **`scrunch_weight=3.0`** | FLAME teacher + brow + nose-mouth scrunch | `configs/experiments/stage1_teacher_robust_aug.json` |
| `stage1_teacher_midface_crease` *(negative ablation)* | `feed_v1` + `8,000` `celeba_ffhq_20k_v1` replay | All 3 backbones unfrozen (`freeze_expression_backbone=false`) | Same + `render_grad_weight=1.5`, `midface_roi_boost=2.0` | FLAME teacher + render gradient L1 | `configs/experiments/stage1_teacher_midface_crease.json` |

### 2.3 Phase 2 Stage 2 — Zero-FLAME Self-Supervised Fine-Tuning (`scripts/train_encoder.py --stage selfsup`)

*Common Stage 2 target:* **Zero FLAME.** Self-supervised RGB photometric reconstruction (`recon_l1` + frozen VGG16 perceptual) against the real input image through frozen `SmirkGenerator`, MediaPipe 2D inner-face/lip/brow/scrunch landmarks, and Stage 1 identity/camera anchor ($\lambda_{\text{anc}}=0.25$). All runs use `seed=42`, `batch_size=8`, `head_lr=1e-4`, `backbone_lr=1e-5`, cosine LR (`min_lr_ratio=0.1`), `freeze_shape=true`, `full_dims=false` (`350 expr + 6 pose/cam` active; `170 id` frozen), unless noted.

| Run ID (Short Label) | Init Checkpoint | Dataset(s) | Key Hyperparameters & Unique Additions | Target / Losses | Config / Notes |
| --- | --- | --- | --- | --- | --- |
| `stage2_selfsup_feed` | `S1-20k` | `feed_v1` + 1:1 `celeba_ffhq_20k_v1` replay | `10 ep`, `perc=0.08`, `lm=3.5`, `lip=6.0`, `anc=0.25` | Real RGB + MediaPipe LM/lip + VGG16 + S1 anchor | `configs/experiments/stage2_selfsup_feed.json` |
| `stage2_selfsup_cycle` *(negative)* | `S1-20k` | `feed_v1` + `2.5k` replay | `10 ep`, `brow=4.0`, self-rolled `cycle_weight=0.05` | Same + uncalibrated self-rolled cycle (`BUG-016`) | `configs/experiments/stage2_selfsup_cycle.json` |
| `stage2_selfsup_brow_only` | `S1-20k` | `feed_v1` + 1:1 replay | `10 ep`, `brow=4.0`, `cycle=0.0` | Same + MediaPipe brow detail | Control ablation (`STEP-027`) |
| `stage2_from_s1exp_brow_only` (`S2-Brow`) | `S1-Expr` | `feed_v1` + `8k` replay | `10 ep`, `brow=4.0`, `cycle=0.0` | Same + MediaPipe brow detail | `STEP-029` |
| `stage2_from_s1exp_smirk_cycle` | `S1-Expr` | `feed_v1` + `8k` replay | `10 ep`, fixed 2k FEED expr bank, vertex pixel transfer, `cycle=0.002`, `brow=4.0` | Same + fixed-bank expression cycle | `configs/experiments/stage2_selfsup_smirk_cycle.json` |
| `stage2_from_s1exp_semantic` | `S1-Expr` | `feed_v1` + `8k` replay | `10 ep`, `robust_augment=true`, `perc=0.06`, **`semantic_weight=0.12`** (frozen DINOv2 ViT-S/14), `lm=2.5`, `lip=3.5`, `brow=2.5`, `scrunch=3.0` | Real RGB + MediaPipe + VGG16 + DINOv2 | `configs/experiments/stage2_from_s1exp_semantic.json` |
| `stage2_from_s1robust_semantic` (`S2-RobustSem`) | `S1-Robust` | `feed_v1` + `8k` replay | Same as above, resumed from `S1-Robust` | Real RGB + MediaPipe + VGG16 + DINOv2 | `configs/experiments/stage2_from_s1robust_semantic.json` |
| `stage2_zero_flame_scratch` *(causal diag)* | **Random init** (`--allow-scratch-selfsup`) | `feed_v1` + `8k` replay | `5 ep`, all 3 encoders unfrozen, no Stage 1 warm-start | Pure zero-FLAME self-supervision | Table 2.3 (`STEP-033`) |
| `stage2_unfrozen_gen` *(causal diag)* | `S1-Robust` | `feed_v1` + `8k` replay | `5 ep`, **`--unfreeze-generator`** (`generator_lr=1e-5`, no GAN) | Real RGB + MediaPipe + VGG16 + DINOv2 | Table 2.3 (`STEP-033`) |
| `stage2_smooth_prior` *(reg ablation)* | `S1-Robust` | `feed_v1` + `8k` replay | `5 ep`, isotropic L2 `expr_prior_weight=5e-3` | Same + L2 expression shrinkage | Table 2.4 (`STEP-034`) |
| `stage2_laplacian_w500` / `w2000_huber` | `S1-Robust` | `feed_v1` + `8k` replay | `5 ep`, canonical surface Laplacian `w=500` / `w=2000` (Huber) | Same + canonical mesh Laplacian $\mathcal{L}_{\text{lap}}$ | Table 2.4 (`STEP-034`) |
| `stage2_contact_w100` (`S2-Contact100`) | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, `contact_weight=100`, `laplacian_weight=0` | Same + canonical 3D cross-boundary lip/eye contact $\mathcal{L}_{\text{contact}}$ | Table 2.1 / 2.4 (`STEP-034`) |
| **`stage2_contact_w100_lap150_10ep` (`S2-Contact100-Lap150`)** | `S1-Robust` | `feed_v1` + `8k` replay | **`10 ep`**, **`contact_weight=100`**, **`laplacian_weight=150`**, `perc=0.06`, `sem=0.12`, `lm=2.5`, `lip=3.5`, `brow=2.5`, `scrunch=3.0` | Real RGB + MediaPipe + VGG16 + DINOv2 + canonical 3D $\mathcal{L}_{\text{contact}} + \mathcal{L}_{\text{lap}}$ | **Locked Hero Model** (`configs/experiments/stage2_contact_w100_lap150_10ep.json`) |
| `stage2_dyn_gradbal_10ep` *(negative ablation)* | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, Hero losses + `DynamicGradBalancer` (`geom_ratio=0.25`) | Same as Hero with dynamic gradient balancing | `configs/experiments/stage2_dyn_gradbal_10ep.json` (damped expressions) |
| `stage2_gnm_gen_adapted_10ep` *(negative ablation)* | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, `DynamicGradBalancer` + unfrozen `SmirkGenerator` adaptation | Same + adapted generator (no GAN) | `configs/experiments/stage2_gnm_gen_adapted_10ep.json` (`-0.156 dB` CelebA Table 2) |
| `stage2_gnm_gen_adapted_static_10ep` *(1-factor gen ablation)* | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, Hero static weights (no DynGradBal) + unfrozen `SmirkGenerator` | Same + adapted generator (no GAN) | `configs/experiments/stage2_gnm_gen_adapted_static_10ep.json` (Table 2 tie w/ Hero; `+0.022–0.031` blind AlexNet blur) |
| `stage2_hero_no_dinov2_10ep` *(Tier 2 ablation)* | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, identical to Hero except **`semantic_weight=0.0`** (no DINOv2) | Real RGB + MediaPipe + VGG16 + $\mathcal{L}_{\text{contact}} + \mathcal{L}_{\text{lap}}$ | `configs/experiments/stage2_hero_no_dinov2_10ep.json` (`-0.053 dB` / `+0.0026` blind AlexNet on CelebA) |
| `stage2_hero_seed2_10ep` *(Tier 2 multi-seed)* | `S1-Robust` | `feed_v1` + `8k` replay | `10 ep`, identical to Hero except **`seed=123`** | Identical to Locked Hero | `configs/experiments/stage2_hero_seed2_10ep.json` (`0.006–0.06 dB`, `0.01–0.02 mm` seed delta) |

---

## 3. Evaluation & Benchmark Tables Registry (`docs/REPORT.md` & `smirk_gnm_report.tex`)

| Report Table | Script | Eval Dataset(s) & Sample Count | Target / Ground Truth | Protocol & Hyperparameters |
| --- | --- | --- | --- | --- |
| **Table 2.1** (Main Parity Ladder — Frozen Translator) | `scripts/eval_encoder.py` | Unseen `feed_v1` val (`N=300`) + held-out `celeba_ffhq_20k_v1` val (`N=300`) | **Face/Mouth L1, PSNR, SSIM, AlexNet (blind), DINOv2:** real RGB input photo inside shared FLAME mask. **Inner NME:** MediaPipe 2D landmarks. **Sil. IoU:** FLAME rendered silhouette. | Frozen pretrained `SmirkGenerator`, `seed=42`, deterministic sparse mask, paired 95% CIs vs. `SMIRK-FLAME`. |
| **Table 2.1b** (8-Subject Unseen FEED Generalization) | `scripts/eval_encoder.py` | Brand-new unseen 8-subject FEED (`feed_extra_8subj_v1`, **`N=800`**) | Same `eval_encoder.py` real RGB, MediaPipe NME, blind AlexNet, and direct 3D mesh metrics (`eval_unseen_8subj_feed.json`). | `SMIRK-FLAME` vs. Locked Hero (`+0.097 ± 0.046 dB` PSNR, `-0.00099` Face L1, `-0.00098` Mouth L1, `2.54 mm` 3D) vs. Static GenAdapt (`+0.0216` blind AlexNet). |
| **Table 2.1c** (Tier 2 Multi-Seed & DINOv2 Ablations) | `scripts/eval_encoder.py` | `feed_v1` val (`N=300`) + `celeba_ffhq_20k_v1` val (`N=300`) | Same `eval_encoder.py` protocol (`eval_tier2_feed.json`, `eval_tier2_celeba.json`). | `Hero (Seed 42)` vs. `Hero (Seed 2)` (`0.006–0.06 dB`, `0.01–0.02 mm` spread) vs. `Hero (No DINOv2)` (`-0.053 dB` / `+0.0026` blind AlexNet on CelebA). |
| **Table 2.2** (Exact SMIRK CVPR'24 Table 2 Fresh-UNet Protocol) | `scripts/eval_smirk_table2_unet.py` | UNet train: `4,000` `feed_v1` + `4,000` `celeba_ffhq_20k_v1`. Eval: `N=300` val per split. | **All 6 metrics (Face L1, VGG Loss, Mouth L1, AlexNet blind, PSNR, SSIM):** original real RGB input photo (`images`). MediaPipe is used *only* to form face-hull / mouth-ROI masks, never as target. | Freeze each 3D encoder; train fresh `SmirkGenerator` UNet for `5 epochs`, `batch_size=16`, Adam cosine LR `1e-3 → 1e-4`, loss `L1 + 0.15·VGG16`, `seed=42`. **Probe variance note:** across `table2_genadapt_vs_hero.json` & `table2_genadapt_static_vs_hero.json`, unseeded `DataLoader(num_workers=4)` augmentations cause `~±0.001` Face L1 / `±0.13 dB` PSNR / `±0.005` AlexNet run-to-run variance; Hero and Static GenAdapt tie within probe noise and achieve honest parity with `SMIRK-FLAME`. |
| **Table 2.3** (Causal Diagnostics) | `scripts/eval_encoder.py`, `scripts/fit_single.py` | `feed_v1` val (`N=300`), `celeba_ffhq_20k_v1` val (`N=300`), `test_image1.png` | Real RGB input photo (for scratch/unfrozen-gen) + FLAME render/hull MAE (for basis ceiling) | Same `eval_encoder.py` protocol (`seed=42`). |
| **Table 2.4** (Direct 3D Mesh Quality & 4-Way Regularizer Bracket) | `scripts/eval_encoder.py` | `feed_v1` val (`N=300`) + `celeba_ffhq_20k_v1` val (`N=300`) | **Mesh→FLAME & 3D LM (mm):** Umeyama Procrustes-aligned frozen FLAME 3D mesh (baseline parity, not 3D scans). **Contact, Closed Lip `|ΔZ|/s`, Penetration, Mesh Lap.:** intrinsic canonical 3D GNM mesh geometry (no external target). | Exact Euclidean `torch.cdist(..., compute_mode='donot_use_mm_for_euclid_dist')` (`BUG-018`), zero-pose canonical vertices. |
| **Table 2.5** (Temporal Video Stability) | `scripts/eval_video_jitter.py` | In-the-wild `dafoe.mp4` (`99 frames`, 30 fps) | Frame-to-frame landmark velocity jitter & consecutive clay render `ΔL1` (intrinsic temporal smoothness, no external GT) | Per-frame MediaPipe crop + isolated GPU inference timing (`ms/frame`). |
| **Tier 1 Diagnostics** (Shape Invariance, Latency, MediaPipe Ceiling, OOD Oracle) | `scripts/run_vision_lead_checks.py` | `feed_v1` val (`ID_10` `N=138`, `ID_8` `N=162`), `test_image1.png`, `test_image2.png` | Per-subject shape Rel-L2 dispersion (`2.5×–2.8×` lower than FLAME), end-to-end GPU latency (`B=1`: `31.64 vs 33.32 ms`; `B=8`: `7.67 vs 7.88 ms/img`; `2.22×/3.70×` `hockey_mask` blendshape speedup), MediaPipe ceiling audit, and OOD oracle L2 (`21.44–22.21` vs. Hero `93.58–103.01`, `4.4×–4.6×` inflated). | CUDA-synchronized timing, per-subject code statistics, and direct single-image GNM oracle optimization. |

---

## 4. Tracked Image-to-Experiment Registry (`docs/results/`)

| Tracked Figure Path | Experiment / Models Shown | Input Data / Faces | Target / Visualization Type | Script & Report Reference |
| --- | --- | --- | --- | --- |
| `docs/results/phase1_hockey_mask/comparison.png` | `phase1_hockey_mask` vs. `SMIRK-FLAME` | `test_image1.png`, `test_image2.png` | Clay render + frozen-generator RGB reconstruction vs. FLAME | `scripts/fit_single.py` (`DEC-001`) |
| `docs/results/phase1_hockey_mask/diff_heatmap.png` | `phase1_hockey_mask` vs. `SMIRK-FLAME` | `test_image1.png`, `test_image2.png` | `6×` amplified RGB absolute error heatmap inside face mask | `scripts/fit_single.py` (`DEC-001`) |
| `docs/results/stage1_teacher_celeba_5k_v2/val_epoch_0015.png` | `S1-5k` (`stage1_teacher_celeba_5k_v2`, ep 15) | `celeba_5k_v1` val batch | Input / FLAME teacher / GNM clay / RGB recon grid | `scripts/train_encoder.py` (`STEP-013`) |
| `docs/results/stage1_teacher_celeba_5k_v2/demo_test_image1.png` | `S1-5k` (`stage1_teacher_celeba_5k_v2`) | `test_image1.png` | Standalone zero-FLAME demo output (`demo_gnm.py`) | `scripts/demo_gnm.py` (`STEP-013`) |
| `docs/results/stage1_teacher_celeba_ffhq_20k/val_epoch_0015.png` | `S1-20k` (`stage1_teacher_celeba_ffhq_20k`, ep 15) | `celeba_ffhq_20k_v1` val batch | Input / FLAME teacher / GNM clay / RGB recon grid | `scripts/train_encoder.py` (`STEP-015`) |
| `docs/results/stage1_teacher_celeba_ffhq_20k/demo_test_image1.png` | `S1-20k` (`stage1_teacher_celeba_ffhq_20k`) | `test_image1.png` | Standalone demo output | `scripts/demo_gnm.py` (`STEP-015`) |
| `docs/results/stage1_teacher_celeba_ffhq_20k/demo_test_image2.png` | `S1-20k` (`stage1_teacher_celeba_ffhq_20k`) | `test_image2.png` | Standalone demo output | `scripts/demo_gnm.py` (`STEP-015`) |
| `docs/results/stage2_selfsup_feed/val_epoch_0010.png` | `stage2_selfsup_feed` (ep 10) | `feed_v1` unseen val batch | Input / GNM clay / frozen-generator RGB recon grid | `scripts/train_encoder.py` (`STEP-022`) |
| `docs/results/stage2_selfsup_feed/test_image1.png` | `stage2_selfsup_feed` | `test_image1.png` | Standalone zero-FLAME demo output | `scripts/demo_gnm.py` (`STEP-022`) |
| `docs/results/stage2_selfsup_feed/test_image2.png` | `stage2_selfsup_feed` | `test_image2.png` | Standalone zero-FLAME demo output | `scripts/demo_gnm.py` (`STEP-022`) |
| **`docs/results/cv_upgrade/ablation_progression_clay_boxes.png`** | `SMIRK-FLAME → Head-Only → S1-5k → S1-20k → S1-Expr → S1-Robust → S2-Brow → S2-RobustSem` | 8 identical faces (`2 OOD + 3 unseen FEED val + 3 held-out CelebA+FFHQ val`) | Clay progression with cyan brow & orange lip highlight boxes *(stops at `S2-RobustSem`)* | `REPORT.md §3.1`, `smirk_gnm_report.tex`, Slide 10 |
| **`docs/results/research_exp/contact_stage2_clay_compare.png`** | `SMIRK-FLAME`, `S1-Robust`, `S2-RobustSem`, `S2-Contact100`, **`S2-Contact100-Lap150`** | Same 8 faces (`2 OOD + 3 FEED val + 3 CelebA+FFHQ val`) | Side-by-side 3D clay comparison showing contact + Laplacian lip/seam cleanup | `REPORT.md §3.2`, `smirk_gnm_report.tex`, Slide 11 |
| **`docs/results/research_exp/dafoe_final_compare_keyframes.png`** | `SMIRK-FLAME`, `S1-Robust`, `S2-RobustSem`, **`S2-Contact100-Lap150`** | `dafoe.mp4` keyframes (incl. `f=65` pursed-lip scowl) | In-the-wild temporal video clay comparison | `scripts/eval_video_jitter.py`; `REPORT.md §3.3`, `smirk_gnm_report.tex`, Slide 12 |
| **`docs/results/research_exp/transfer_final_4x4_clay.png`** | **`S2-Contact100-Lap150`** | 4 unseen faces (row = identity/pose/cam, col = expression donor) | `4×4` 3D clay identity × expression disentanglement grid | `scripts/make_expression_transfer_grid.py`; `REPORT.md §3.4`, Slide 13 |
| **`docs/results/research_exp/transfer_final_4x4_recon.png`** | **`S2-Contact100-Lap150`** + frozen `SmirkGenerator` | Same 4 unseen faces | `4×4` photorealistic neural expression transfer grid | `scripts/make_expression_transfer_grid.py`; `REPORT.md §3.4`, `smirk_gnm_report.tex`, Slide 13 |
| **`report_figures/fig1_pareto_2d_vs_3d.{png,pdf}`** *(generated)* | `S1-Robust`, `S2-RobustSem`, `S2-SmoothPrior`, `S2-Lap*`, `S2-Contact100`, **`Hero (Contact+Lap)`** | `feed_v1` val (`N=300`) | 2-panel Pareto plot: 2D NME vs. 3D Closed-Lip `|ΔZ|/s` (Laplacian-sized) & 2D NME vs. Clay Render L1 | `scripts/plot_report_figures.py`; `smirk_gnm_report.tex`, MLflow |
| **`report_figures/fig2_region_nme_and_paired_ci.{png,pdf}`** *(generated)* | `SMIRK-FLAME`, `S1-Robust`, `S2-RobustSem`, **`Hero (Contact+Lap)`** | `feed_v1` val (`N=300`) | 2-panel plot: per-region 2D MediaPipe NME + Hero paired Δ vs. FLAME (mean ± 95% CI) | `scripts/plot_report_figures.py`; `smirk_gnm_report.tex`, MLflow |
| **`report_figures/fig3_latency_and_shape_invariance.{png,pdf}`** *(generated)* | `SMIRK-FLAME` vs. **`SMIRK-GNM (Hero)`** | `feed_v1` val (`ID_10` `N=138`, `ID_8` `N=162`) + GPU timing | 2-panel plot: End-to-end GPU latency (`B=1`, `B=8`, `hockey_mask` speedup) + Identity shape Rel-L2 dispersion | `scripts/plot_report_figures.py`; `smirk_gnm_report.tex`, MLflow |
| `mediapipe_ceiling_audit.png` *(external diagnostic)* | MediaPipe 2D landmarks vs. `Hero` | `test_image1.png` + hardest `feed_v1` profile frames | Visual proof of MediaPipe frontal lip flattening and `80°–90°` profile mouth hallucination ceiling | `scripts/run_vision_lead_checks.py` (Check 2), MLflow |
| `oracle_ood_fit_comparison.png` *(external diagnostic)* | `Hero` vs. Single-Image GNM Oracle (`fit_single.py`) | `test_image1.png`, `test_image2.png` | Visual proof of OOD encoder code inflation (`4.4×–4.6×` L2) vs. oracle basis fit | `scripts/run_vision_lead_checks.py` (Check 4), MLflow |
