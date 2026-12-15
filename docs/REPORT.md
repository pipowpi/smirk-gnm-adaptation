# SMIRK-GNM: Replacing FLAME with Google's GNM for Real-Time 3D Facial Expression Reconstruction

**Author:** Gopi Krishna Kanugula (`pi.kanugula@gmail.com`)  
**Course:** CSE 527 — Computer Vision, Stony Brook University (Fall 2026)  
**Tags:** `v0.7.0-final-report-submission` (frozen report) · `v0.8.0-option2-sapiens2-patchgan` (post-report extensions)

## Overview

SMIRK reconstructs 3D facial expressions from monocular images by pairing a lightweight MobileNetV3 encoder with a neural clay-to-RGB translator (`SmirkGenerator`), but it depends on FLAME (5,023 vertices, 50 expression dims, non-commercial license). SMIRK-GNM swaps FLAME for Google's Apache-2.0 Global Neural Model (GNM: 17,821 vertices, 170 active facial identity dims, 350 regional expression dims) while keeping SMIRK's encoder architecture and real-time speed, with zero FLAME dependency in Stage 2 training or at inference.

Across our experiments, we address three practical bottlenecks: matching SMIRK's front-face silhouette with GNM's full-head mesh, preventing geometry collapse under pure self-supervision, and eliminating depth shear across GNM's 350-dim expression basis.

Key findings:
- **Frozen-translator parity (`SMIRK-GNM (Full)`):** On unseen FEED val (N=300), beats SMIRK-FLAME on PSNR (+0.123 ± 0.069 dB, 27.17 vs. 27.04), Mouth L1 (0.04749 vs. 0.04873), and DINOv2 similarity (0.9479). On held-out CelebA+FFHQ (N=300), beats FLAME on Face L1 (0.04939) and ties PSNR (25.29 vs. 25.31 dB).
- **8-subject unseen FEED (N=800) & fresh-UNet benchmark:** Generalizes cleanly across 8 new subjects (+0.097 ± 0.046 dB PSNR, 19.8% lower inner-face NME, 2.54 mm 3D parity). Under SMIRK's exact Table 2 fresh 5-epoch UNet protocol, beats SMIRK-FLAME on Face L1, Mouth L1, and PSNR on both splits.
- **Speed and disentanglement:** Faster end-to-end GPU latency than FLAME (31.64 vs. 33.32 ms at B=1; 7.67 vs. 7.88 ms/img at B=8) and 2.5x-2.8x more expression-invariant identity shape codes across unseen subjects.
- **Post-report decoupled polish (`SMIRK-GNM (Sapiens 2 + PatchGAN)`):** Training the 3D encoder with Meta Sapiens 2 `0.1b` and a 11k-param `ClayAdapter`, then freezing the encoder and fine-tuning `SmirkGenerator` for 4 epochs with PatchGAN, improves PSNR to 25.60 dB (CelebA+FFHQ) and 27.77 dB (FEED) and drops blind AlexNet from 0.4066 to 0.3552 (CelebA) and 0.3499 to 0.2976 (FEED) at 3.05 ms/img.

## 1. Architecture and Training Pipeline

```mermaid
flowchart LR
    I["Input Crop (224x224)"] --> E["GNMEncoder (3x MobileNetV3-Large)"]
    E -->|"170 id + 350 expr + 6 pose/cam"| G["GNM (17,821 verts)"]
    G --> R["GNMRenderer (hockey_mask, 8,870 tris)"]
    R -->|"Clay Render"| T["SmirkGenerator (+ optional ClayAdapter)"]
    I -->|"Sparse Masked Pixels"| T
    T --> O["Reconstructed RGB"]
    G -.->|"Stage 2 Only"| REG["3D Contact + Surface Laplacian"]
```

### Design Choices
1. **Front-face `hockey_mask` rendering:** Extracting GNM's native `hockey_mask` vertex group (8,870 triangles) into PyTorch3D with a neutral-template orthographic camera reaches 96.2%-96.9% silhouette IoU and ~1% RGB face MAE against FLAME, with zero FLAME mask dependency at inference.
2. **Active facial subspace:** `GNMEncoder` predicts 170 head-identity dims, 350 eye/lower-face expression dims, and 6 pose/camera dims, scattering them into GNM's full 253/383 parameter tensors so neck, ear, tongue, and pupil DOFs stay zeroed.
3. **Two-stage training:**
   - **Stage 1 (`stage1_teacher_robust_aug`, 15 ep):** Distills frozen SMIRK-FLAME clay renders, landmarks, and reconstructions onto GNM on FEED + 8k CelebA/FFHQ with a frozen expression backbone, 2x3 affine jitter, encoder-input forehead occlusion/blur, and shift-invariant brow + nose-mouth scrunch losses.
   - **Stage 2 (`stage2_contact_w100_lap150_10ep`, 10 ep):** Drops FLAME completely. Fine-tunes expression and pose through the frozen generator with a frozen `shape_encoder`, Stage 1 anchor ($\lambda_{\text{anc}}=0.25$), 1:1 CelebA+FFHQ replay, MediaPipe inner-face landmarks, VGG16, frozen DINOv2 ViT-S/14 (train-only), and canonical 3D regularization.

### Canonical 3D Contact and Displacement Laplacian Losses
Let $V_{\text{canon}}(\beta_{\perp}, \psi)$ be zero-pose GNM vertices with detached identity $\beta_{\perp}$ (so geometric gradients only update `expression_encoder`) and $s$ be the neutral `hockey_mask` XY span.

On displacement $\Delta V = V_{\text{canon}}(\beta_{\perp}, \psi) - V_{\text{canon}}(\beta_{\perp}, 0)$ over deduplicated mesh edges, the surface-graph Laplacian penalizes local mesh spikes:

$$\mathcal{L}_{\text{lap}} = \frac{1}{|V|}\sum_{i \in V} \left\| \frac{\Delta V_i}{s} - \frac{1}{|N(i)|}\sum_{j \in N(i)} \frac{\Delta V_j}{s} \right\|_2^2$$

Across opposing eyelid (`37,38,43,44` vs `41,40,47,46`) and inner-lip (`61,62,63` vs `67,66,65`) pairs $\mathcal{P}$, with $\Delta y_p = (y_{u_p} - y_{l_p})/s$, $\Delta z_p = (z_{u_p} - z_{l_p})/s$, and neutral offset $\Delta z_{p,0}$, the contact loss penalizes vertical interpenetration and closed-lip depth shear:

$$\mathcal{L}_{\text{contact}} = \frac{1}{|\mathcal{P}|}\sum_{p \in \mathcal{P}} \Big[ \mathrm{ReLU}(-\Delta y_p)^2 + \exp\!\Big(-\frac{\mathrm{ReLU}(\Delta y_p)_{\perp}}{0.03}\Big) (\Delta z_p - \Delta z_{p,0})^2 \Big]$$

Detaching $\mathrm{ReLU}(\Delta y_p)$ inside the gate stops the optimizer from parting closed lips to reduce depth shear, subtracting $\Delta z_{p,0}$ makes neutral exact zero, and wide-open expressions ($\Delta y_p \approx 0.15$) receive under 0.7% weight.

## 2. Quantitative Evaluation

### Protocol
Following SMIRK (Sec. 4.2), raw vertex error cannot directly compare different 3DMM topologies (5,023 vs. 17,821 vertices). We evaluate on N=300 held-out images per split inside the shared face mask with deterministic sparse masking and paired 95% confidence intervals against `SMIRK-FLAME`:
1. **Fresh 5-epoch UNet (SMIRK Table 2):** Freeze each 3D encoder and train a fresh `SmirkGenerator` from scratch (same seed, data, and `L1 + 0.15 VGG16` loss) to remove FLAME-generator bias.
2. **Frozen-translator parity:** Pass both FLAME and GNM clay renders through SMIRK's pretrained FLAME generator (a conservative test favoring FLAME).
3. **Direct 3D mesh checks:** Report intrinsic canonical 3D quality (contact loss, closed-lip depth shear $|\Delta Z|/s$, interpenetration, and mesh Laplacian) alongside Procrustes-aligned 3D surface parity to FLAME (mm).

Metrics marked with $^\star$ (MediaPipe Inner NME, DINOv2) are optimized during Stage 2 training; AlexNet perceptual distance is strictly blind.

### 2.1 Frozen-Translator Parity Ladder (N=300 per split)

| Model | FEED Sil. IoU | FEED Inner NME$^\star$ | FEED Mouth L1 | FEED $\Delta$PSNR (dB) | FEED AlexNet | CelebA Sil. IoU | CelebA Face L1 | CelebA $\Delta$PSNR (dB) | CelebA AlexNet | CelebA DINOv2$^\star$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` (ref) | 1.0000 | 0.0678 | 0.04873 | 0.000 (27.04) | 0.3513 | 1.0000 | 0.04970 | 0.000 (25.31) | 0.4063 | 0.9356 |
| `S1-5k` (v2) | 0.9334 | 0.0802 | 0.05012 | -0.500 | 0.3626 | 0.9488 | 0.05041 | -0.170 | 0.4151 | 0.9320 |
| `S1-20k` (CelebA+FFHQ) | 0.9513 | 0.0721 | 0.04922 | -0.220 | 0.3574 | 0.9632 | 0.04943 | -0.010 | **0.4029** | 0.9357 |
| `S1-Robust` (15 ep) | **0.9644** | 0.0678 | 0.04810 | +0.031 ± 0.060 | **0.3531** | **0.9686** | 0.05000 | -0.067 ± 0.062 | 0.4088 | 0.9322 |
| `S2-RobustSem` (10 ep) | 0.9416 | **0.0469** | 0.04776 | **+0.188 ± 0.070** | 0.3549 | 0.9516 | 0.04970 | -0.035 ± 0.067 | 0.4139 | 0.9353 |
| `S2-Contact100` (10 ep) | 0.9420 | 0.0480 | 0.04762 | +0.154 ± 0.069 | 0.3545 | 0.9527 | 0.04976 | -0.053 ± 0.066 | 0.4133 | 0.9349 |
| **`SMIRK-GNM (Full)`** | 0.9418 | 0.0491 | **0.04749** | +0.123 ± 0.069 | 0.3554 | 0.9533 | **0.04939** | **-0.021 ± 0.069** | **0.4124** | **0.9357** |

### 2.2 8-Subject Unseen FEED (N=800), Multi-Seed, Latency & Disentanglement
- **8-subject unseen FEED (N=800):** `SMIRK-GNM (Full)` reaches 0.9380 Sil. IoU, 0.0630 Inner NME vs. 0.0786 FLAME (-19.8%), +0.097 ± 0.046 dB PSNR, +0.0012 ± 0.0007 SSIM, -0.00099 ± 0.00028 Face L1, -0.00098 ± 0.00063 Mouth L1, 2.54 / 5.71 mm 3D parity, 0.63 lip $|\Delta Z|/s$, and 2.54 Laplacian.
- **Seed & DINOv2 ablations (N=300):** `Seed 123` stays within 0.006-0.06 dB PSNR and 0.01-0.02 mm 3D error of `Seed 42`. Removing DINOv2 (`w/o DINOv2`) hurts held-out CelebA+FFHQ by -0.053 dB PSNR and +0.0026 blind AlexNet.
- **Identity shape stability:** Across expressions on unseen FEED subjects, GNM's shape code has 2.8x lower Rel-L2 dispersion on `ID_10` (N=138: 0.1196 vs. 0.3348; cos 0.9937 vs. 0.9463) and 2.5x lower on `ID_8` (N=162: 0.0967 vs. 0.2386; cos 0.9961 vs. 0.9719).
- **End-to-end GPU latency:** 31.64 vs. 33.32 ms (B=1) and 7.67 vs. 7.88 ms/img (B=8), with `hockey_mask` blendshape slicing giving a 2.22x-3.70x decode speedup.
- **OOD error analysis:** Direct single-image oracle fitting (`fit_single.py`) fits extreme OOD faces cleanly (Oracle L2 21.44-22.21), whereas single-pass `SMIRK-GNM (Full)` inflates the expression vector 4.4x-4.6x (93.58-103.01) due to studio-to-wild domain shift and MediaPipe landmark flattening on extreme frontal frowns and 80-90° profiles.

### 2.3 Fresh 5-Epoch UNet Benchmark (SMIRK Table 2 Protocol)
Trained on 4,000 FEED + 4,000 CelebA+FFHQ samples (seed 42, cosine LR `1e-3 -> 1e-4`, `L1 + 0.15 VGG16`) and evaluated on N=300 val per split. Note that unseeded DataLoader worker augmentations add roughly ±0.001 Face L1 / ±0.13 dB PSNR probe variance across repeated UNet runs.

**FEED Val (N=300):**

| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG ↓ | Mouth L1 ↓ | AlexNet ↓ | PSNR (dB) ↑ | SSIM ↑ | $\Delta$Face L1 vs. FLAME | $\Delta$PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` | 0.04888 | **0.2940** | 0.05908 | **0.5348** | 24.65 | 0.7799 | ref | ref |
| `S1-Robust` | 0.04876 | 0.2952 | 0.05879 | 0.5367 | 24.76 | 0.7827 | -0.00011 ± 0.00024 | +0.106 ± 0.041 |
| `S2-RobustSem` | 0.04821 | 0.2966 | 0.05811 | 0.5446 | **24.81** | 0.7819 | -0.00066 ± 0.00024 | **+0.161 ± 0.047** |
| **`SMIRK-GNM (Full)`** | **0.04773** | 0.2956 | **0.05655** | 0.5454 | 24.73 | **0.7838** | **-0.00115 ± 0.00024** | +0.085 ± 0.049 |

**CelebA+FFHQ Val (N=300):**

| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG ↓ | Mouth L1 ↓ | AlexNet ↓ | PSNR (dB) ↑ | SSIM ↑ | $\Delta$Face L1 vs. FLAME | $\Delta$PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` | 0.06753 | **0.3475** | 0.06966 | **0.6664** | 22.22 | 0.7389 | ref | ref |
| `S1-Robust` | 0.06659 | 0.3478 | 0.06868 | **0.6664** | **22.33** | **0.7396** | -0.00094 ± 0.00034 | **+0.111 ± 0.041** |
| `S2-RobustSem` | 0.06689 | 0.3504 | 0.06907 | 0.6770 | 22.20 | 0.7365 | -0.00064 ± 0.00035 | -0.017 ± 0.046 |
| **`SMIRK-GNM (Full)`** | **0.06596** | 0.3484 | **0.06833** | 0.6729 | 22.28 | 0.7364 | **-0.00157 ± 0.00035** | +0.062 ± 0.041 |

### 2.4 Causal Diagnostics

| Experiment | FEED $\Delta$PSNR (dB) | FEED $\Delta$AlexNet | CelebA $\Delta$SSIM | FEED Sil. IoU | Finding |
| --- | ---: | ---: | ---: | ---: | --- |
| `stage2_zero_flame_scratch` (5 ep) | -0.456 ± 0.084 | +0.0214 | -0.0058 | 0.8963 | Dome-forehead collapse; confirms Stage 1 warm-start is required. |
| `stage2_unfrozen_gen` (5 ep, no GAN) | +0.517 ± 0.075 | +0.0042 | -0.0128 ± 0.0029 | 0.9431 | Raises in-domain PSNR but introduces L1 skin blur and mask halos OOD. |
| `michael_basis_ceiling` (`fit_single.py`) | — | — | — | 0.9613 | GNM hull MAE 0.01999 vs. FLAME 0.01913; GNM's basis is not the bottleneck. |

### 2.5 3D Regularization and Direct Mesh Quality (N=300)
Canonical 3D contact cuts closed-lip depth shear $|\Delta Z|/s$ by 5.2x on FEED (3.72 -> 0.71) and 9.5x on CelebA+FFHQ (4.64 -> 0.49), while light Laplacian (`w=150`) lowers mesh roughness by 24%-26%.

| Split / Model | Mesh→FLAME Mean / P95 (mm) | 3D LM vs. FLAME (mm) | Contact ($\times 10^{-6}$) ↓ | Lip $\|\Delta Z\|/s$ ($\times 10^{-3}$) ↓ | Pen. ($\times 10^{-3}$) ↓ | Lap. ($\times 10^{-6}$) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FEED `S1-Robust` | 2.17 / 5.34 | 1.54 | 78.33 | 3.95 | 2.41 | **2.52** |
| FEED `S2-RobustSem` | 2.57 / 5.82 | 3.25 | 41.59 | 3.72 | 0.66 | 3.34 |
| FEED `S2-Contact100` | 2.59 / 5.84 | 3.32 | **2.29** | **0.65** | **0.23** | 3.24 |
| FEED **`SMIRK-GNM (Full)`** | **2.56 / 5.78** | 3.31 | 2.54 | 0.71 | 0.24 | 2.53 |
| CelebA `S1-Robust` | 2.12 / 5.20 | 1.64 | 48.57 | 3.21 | 1.41 | 2.86 |
| CelebA `S2-RobustSem` | 2.46 / 5.56 | 3.22 | 44.08 | 4.64 | 0.19 | 3.49 |
| CelebA `S2-Contact100` | 2.48 / 5.56 | 3.27 | **0.98** | **0.48** | **0.04** | 3.37 |
| CelebA **`SMIRK-GNM (Full)`** | **2.46 / 5.51** | 3.27 | 0.99 | 0.49 | **0.04** | **2.60** |

Regularizer bracket summary (5-ep ablations vs. 10-ep finals): isotropic L2 (`5e-3`) over-damped macro expressions (-0.166 / -0.301 dB PSNR); heavy Laplacian (`w=500` / `2000`) could not see across the lip slit and softened brows; combining contact (`100`) with light Laplacian (`150`) gave the cleanest lip seam and strongest OOD generalization.

### 2.6 Temporal Video Stability (`dafoe.mp4`, 99 frames, 30 fps)

| Model | Inner Jitter ↓ | Brow Jitter ↓ | Mouth Jitter ↓ | Render $\Delta$L1 ↓ | GPU ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` | 0.04536 | 0.04104 | 0.05162 | 0.03329 | 22.68 |
| `S1-Robust` | **0.04425** | **0.04075** | **0.04974** | **0.03225** | 22.46 |
| `S2-RobustSem` | 0.04553 | 0.04116 | 0.05247 | 0.03348 | **21.86** |
| **`SMIRK-GNM (Full)`** | 0.04658 | 0.04180 | 0.05391 | 0.03358 | 22.20 |

### 2.7 Post-Report Extensions: Sapiens 2 + Decoupled PatchGAN (`v0.8.0`)
To close the remaining frozen-translator domain gap without drifting 3D geometry, we ran three controlled tracks (Tracks A-C) followed by decoupled PatchGAN polish:
- **Track A (`opt2_trackA_clay_adapter_10ep`):** Frozen generator + residual `ClayAdapter` (ch=32, 11,075 params) + DINOv2 (`val_recon=0.04366`, `val_lm=0.00133`).
- **Track B (`opt2_trackB_unfrozen_gen_gan_10ep`):** Joint unfrozen generator + PatchGAN (`gan=0.02`) sharpened 2D (`val_recon=0.04136`) but drifted 3D landmarks (`0.00145`) and contact (`3.71e-6`).
- **Track C (`opt2_trackC_clay_sapiens2_resumed_9ep`):** Frozen generator + `ClayAdapter` + Meta Sapiens 2 `0.1b` (`sap2=0.15`, offloaded to `cuda:1`) achieved the best 3D brow (`0.00134`), lip (`0.00049`), scrunch (`0.00123`), and Laplacian (`1.75e-6`) geometry across Tracks A-C.
- **Decoupled polish (`SMIRK-GNM (Sapiens 2 + PatchGAN)`, `opt2_trackC_plus_frozen_enc_gan_4ep`):** Resumed from Track C with `--freeze-encoder --unfreeze-generator` and spectral-norm PatchGAN (`gan=0.02`, 4 ep). Track C's 3D landmarks stayed bit-for-bit identical while CelebA+FFHQ PSNR rose to 25.60 dB (Face L1 0.04548, blind AlexNet 0.3552) and FEED PSNR rose to 27.77 dB (Face L1 0.03533, blind AlexNet 0.2976) at 3.05 ms/img.
- **Native MediaPipe-68 + spectral prior:** `stage2_native_mp68_spectral_sap2_5ep` cut `val_brow` over 4x (`0.01315 -> 0.00318`), but 100%-zoom OOD inspection showed a small closed-lip gap from single-pose neutral inner-lip baking. We therefore keep `SMIRK-GNM (Sapiens 2 + PatchGAN)` as the primary live-demo model and defer multi-pose `canonical_face_model.obj` registration to future work.

## 3. Qualitative Figures

### 3.1 Stage 1 to Stage 2 Ablation Progression (8 Identities)
Same 8 faces (2 OOD, 3 unseen FEED val, 3 CelebA+FFHQ val) from `SMIRK-FLAME` through `S2-RobustSem` (cyan = brow gains, orange = lip gains):

![Stage 1 to Stage 2 ablation progression](results/cv_upgrade/ablation_progression_clay_boxes.png)

### 3.2 Canonical 3D Contact and Laplacian Cleanup
Continuing on the same 8 faces, adding canonical 3D contact + light Laplacian removes closed-lip seam roughness while preserving Stage 2's brow and mouth range:

![3D contact and Laplacian comparison](results/research_exp/contact_stage2_clay_compare.png)

### 3.3 In-the-Wild Video (`dafoe.mp4`) and 4x4 Expression Transfer
At `f=65` (pursed-lip scowl), `SMIRK-GNM (Full)` smooths the vertical lip corrugation seen in `S2-RobustSem`. Below that, `4x4` identity (rows) x expression (columns) transfers stay clean in both clay and neural renders.

![dafoe.mp4 keyframes](results/research_exp/dafoe_final_compare_keyframes.png)

| 3D Clay Transfer | Photorealistic Neural Transfer |
| :---: | :---: |
| ![4x4 Clay Transfer](results/research_exp/transfer_final_4x4_clay.png) | ![4x4 Neural Transfer](results/research_exp/transfer_final_4x4_recon.png) |

## 4. Limitations and Future Work

- **Full GNM degrees of freedom:** Keeping strict FLAME parity required restricting rendering to `hockey_mask` and zeroing GNM's 33 tongue/pupil dims. Predicting eyeballs, ears, teeth, and tongue is a direct next step.
- **Neck vs. camera pose:** Like most single-frame 3DMM encoders, head rotation is absorbed into camera pose rather than a separate neck joint; separating the two (ideally with video tracking) is needed for chest-up avatars.
- **Multi-pose MediaPipe-68 registration:** Replacing single-pose neutral inner-lip baking with multi-pose `canonical_face_model.obj` registration will remove the closed-lip parting artifact seen on OOD faces.
- **Expressive data scale:** Scaling beyond 7 FEED training subjects and adding light temporal smoothing over MediaPipe crop boxes will further reduce OOD expression inflation and video jitter.

## 5. Reproducibility

All code, configs, and results are tracked on `main` with 72 unit tests (`PYTHONPATH=src python3 -m unittest discover -s tests -v`), `manifest_sha256` dataset provenance, and annotated tags from `v0.1-phase1-hockey-mask` through `v0.8.0-option2-sapiens2-patchgan`.
