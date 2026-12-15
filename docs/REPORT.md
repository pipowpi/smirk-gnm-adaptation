# SMIRK-GNM: Replacing FLAME with Google's GNM in SMIRK

**Gopi Krishna Kanugula** (`pi.kanugula@gmail.com`)  
CSE 527 — Computer Vision, Stony Brook University (Fall 2026)

## Motivation

SMIRK (CVPR 2024) reconstructs expressive 3D faces in real time by pairing three MobileNetV3-Large encoders with a neural translator (`SmirkGenerator`) that turns a shaded clay render and sparse input pixels back into an RGB face. However, SMIRK is built around FLAME (5,023 vertices, 50 expression components), which is non-commercial and relatively coarse around fine creases.

In this project, we replace FLAME with Google's Apache-2.0 Global Neural Model (GNM: 17,821 vertices, 383 regional expression components) while keeping SMIRK's encoder architecture and real-time speed. FLAME is used only as a warm-start teacher in Stage 1 and is removed completely during Stage 2 training and at inference.

## 1. Method

```mermaid
flowchart LR
    I["Input Crop (224x224)"] --> E["GNMEncoder (3x MobileNetV3-Large)"]
    E -->|"170 id + 350 expr + 6 pose/cam"| G["GNM (17,821 verts)"]
    G --> R["GNMRenderer (hockey_mask, 8,870 tris)"]
    R -->|"Clay Render"| T["SmirkGenerator (+ optional ClayAdapter)"]
    I -->|"Sparse Masked Pixels"| T
    T --> O["Reconstructed RGB"]
    G -.->|"Stage 2 Only"| REG["3D Contact + Laplacian Reg."]
```

### Front-Face Rendering and Active Subspace
`SmirkGenerator` expects a front-face clay silhouette matching FLAME's mask. Rather than clipping GNM with FLAME, `GNMRenderer` extracts GNM's native `hockey_mask` vertex group (8,870 triangles) directly in PyTorch3D. Slicing blendshapes to `hockey_mask` also speeds up 3DMM decoding by 2.2x–3.7x, keeping end-to-end GPU latency slightly faster than FLAME (31.6 ms vs. 33.3 ms at batch size 1).

To avoid wasting capacity on neck, ear, tongue, and pupil components not modeled in FLAME, `GNMEncoder` predicts only GNM's active facial subspace (170 facial identity dims, 350 regional expression dims, and 6 pose/camera dims) and leaves the remaining dims zeroed.

### Two-Stage Training
1. **Stage 1 (Teacher Warm-Start, 15 epochs):** Distills frozen SMIRK-FLAME clay renders, landmarks, and reconstructions onto GNM on FEED + 8k CelebA/FFHQ with affine, blur, and forehead-occlusion augmentations.
2. **Stage 2 (Zero-FLAME Self-Supervision, 10 epochs):** Drops FLAME completely. Fine-tunes expression and pose through the frozen `SmirkGenerator` using photometric L1, VGG16, frozen DINOv2 ViT-S/14 (or Meta Sapiens 2 `0.1b`), MediaPipe inner-face landmarks, a Stage 1 anchor, and 3D geometric regularization.
3. **Decoupled Translator Polish (Optional, 4 epochs):** Freezes the trained 3D encoder and fine-tunes `SmirkGenerator` alongside a small residual `ClayAdapter` (11k params) with a PatchGAN discriminator. Decoupling this step keeps 3D geometry locked while closing the FLAME-to-GNM clay shading gap.

### Canonical 3D Contact and Laplacian Regularization
With 350 regional expression dimensions, 2D photometric and landmark losses alone can cause closed lips to shear in depth (Z) or form local surface spikes. On canonical zero-pose vertices $V_{\text{canon}}(\beta_{\perp}, \psi)$ (with identity $\beta_{\perp}$ detached and $s$ the neutral mask span), we add two lightweight regularizers:

- **Displacement Laplacian** over deduplicated mesh edges on $\Delta V = V_{\text{canon}}(\beta_{\perp}, \psi) - V_{\text{canon}}(\beta_{\perp}, 0)$:

$$\mathcal{L}_{\text{lap}} = \frac{1}{|V|}\sum_{i \in V} \left\| \frac{\Delta V_i}{s} - \frac{1}{|N(i)|}\sum_{j \in N(i)} \frac{\Delta V_j}{s} \right\|_2^2$$

- **Cross-boundary contact loss** over opposing eyelid and inner-lip pairs $\mathcal{P}$, where $\Delta y_p$ and $\Delta z_p$ are normalized vertical and depth gaps and $\Delta z_{p,0}$ is the neutral offset:

$$\mathcal{L}_{\text{contact}} = \frac{1}{|\mathcal{P}|}\sum_{p \in \mathcal{P}} \Big[ \mathrm{ReLU}(-\Delta y_p)^2 + \exp\!\Big(-\frac{\mathrm{ReLU}(\Delta y_p)_{\perp}}{0.03}\Big) (\Delta z_p - \Delta z_{p,0})^2 \Big]$$

Detaching $\mathrm{ReLU}(\Delta y_p)$ inside the gate prevents the optimizer from forcing closed lips apart to reduce depth shear, while open mouths ($\Delta y_p \approx 0.15$) receive under 1% weight.

## 2. Results

Full ablation ladders, confidence intervals, and run configs are logged in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md). Below are the main comparisons on held-out FEED (unseen subjects, N=300) and CelebA+FFHQ (N=300). AlexNet perceptual distance is strictly blind (never optimized during training).

### Reconstruction and Speed

| Split | Model | Face L1 ↓ | Mouth L1 ↓ | PSNR (dB) ↑ | Blind AlexNet ↓ | GPU ms/img |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CelebA+FFHQ | SMIRK-FLAME (baseline) | 0.0499 | 0.0510 | 25.30 | 0.4066 | 3.31 |
| CelebA+FFHQ | SMIRK-GNM (Full, frozen gen) | 0.0494 | 0.0508 | 25.29 | 0.4124 | 3.13 |
| CelebA+FFHQ | **SMIRK-GNM (Sapiens 2 + PatchGAN)** | **0.0455** | **0.0459** | **25.60** | **0.3552** | **3.05** |
| FEED Val | SMIRK-FLAME (baseline) | 0.0400 | 0.0481 | 27.13 | 0.3499 | 3.25 |
| FEED Val | SMIRK-GNM (Full, frozen gen) | 0.0402 | 0.0475 | 27.17 | 0.3554 | 3.13 |
| FEED Val | **SMIRK-GNM (Sapiens 2 + PatchGAN)** | **0.0353** | **0.0417** | **27.77** | **0.2976** | **3.06** |

Two additional checks confirm this isn't an artifact of the frozen FLAME generator or the 2-subject FEED validation split:
- **Fresh 5-epoch UNet (SMIRK Table 2 protocol):** Training a fresh generator from scratch per frozen encoder gives `SMIRK-GNM (Full)` lower Face L1 and Mouth L1 and higher PSNR than `SMIRK-FLAME` on both FEED and CelebA+FFHQ.
- **8 unseen FEED subjects (N=800):** `SMIRK-GNM (Full)` holds +0.10 dB PSNR over FLAME with 19.8% lower inner-face landmark NME and 2.54 mm mean Procrustes 3D parity.

### 3D Surface Quality and Disentanglement

| Split / Model | Mesh→FLAME (mm) | Closed Lip $\|\Delta Z\|/s$ ($\times 10^{-3}$) ↓ | Mesh Lap. ($\times 10^{-6}$) ↓ |
| --- | ---: | ---: | ---: |
| FEED `S1-Robust` | 2.17 | 3.95 | 2.52 |
| FEED `S2-RobustSem` (no 3D reg) | 2.57 | 3.72 | 3.34 |
| FEED **`SMIRK-GNM (Full)`** | 2.56 | **0.71** | **2.53** |
| CelebA `S2-RobustSem` (no 3D reg) | 2.46 | 4.64 | 3.49 |
| CelebA **`SMIRK-GNM (Full)`** | 2.46 | **0.49** | **2.60** |

Adding canonical contact + light Laplacian cuts closed-lip depth shear by 5.2x on FEED and 9.5x on CelebA+FFHQ while reducing mesh roughness by ~25%. Across unseen FEED expressions, GNM's identity shape code is also 2.5x–2.8x more expression-invariant than FLAME (Rel-L2 dispersion 0.10–0.12 vs. 0.24–0.33), and temporal clay smoothness on `dafoe.mp4` matches FLAME (Render $\Delta$L1 0.0336 vs. 0.0333).

### What Didn't Work (Key Ablations)
- **Zero-FLAME from scratch:** Without Stage 1 warm-start, self-supervised training collapses into a flat forehead dome (-0.46 dB PSNR, 0.896 silhouette IoU).
- **Unfreezing the generator jointly with the encoder:** Whether with L1 alone or with PatchGAN (Track B), joint updates let the 2D generator take a shortcut while 3D landmarks and lip contact drift. Freezing the encoder first and adapting the generator separately solved this cleanly.
- **Isotropic L2 expression penalty:** Shrinking all 350 dims uniformly damped macro expressions (-0.17 to -0.30 dB PSNR) without fixing the lip seam.
- **Single-pose native MediaPipe-68 baking:** A barycentric MediaPipe-68 regressor cut brow error over 4x, but baking inner-lip vertices from a single closed neutral pose left a slight dark lip gap on OOD clay renders. We kept `SMIRK-GNM (Sapiens 2 + PatchGAN)` as our primary live-demo model and left multi-pose registration for future work.

## 3. Qualitative Results

**Stage 1 to Stage 2 ablation progression** (same 8 identities across OOD, FEED, and CelebA+FFHQ; cyan = brow gains, orange = lip gains):

![Stage 1 to Stage 2 ablation progression](results/cv_upgrade/ablation_progression_clay_boxes.png)

**Canonical 3D contact and Laplacian cleanup** (removes closed-lip seam roughness while preserving brow and mouth range):

![3D contact and Laplacian comparison](results/research_exp/contact_stage2_clay_compare.png)

**In-the-wild video (`dafoe.mp4`) and 4x4 expression transfer** (`SMIRK-GNM (Full)` smooths pursed-lip corrugation at `f=65` and transfers expressions cleanly across identities):

![dafoe.mp4 keyframes](results/research_exp/dafoe_final_compare_keyframes.png)

| 3D Clay Transfer | Photorealistic Neural Transfer |
| :---: | :---: |
| ![4x4 Clay Transfer](results/research_exp/transfer_final_4x4_clay.png) | ![4x4 Neural Transfer](results/research_exp/transfer_final_4x4_recon.png) |

## 4. Limitations and Next Steps

- **Full GNM degrees of freedom:** We restricted rendering to `hockey_mask` and zeroed the 33 tongue/pupil dims to match FLAME. Extending the encoder and renderer to eyeballs, ears, teeth, and tongue is a natural next step.
- **Neck vs. camera pose:** Head rotation is currently absorbed into camera pose rather than a separate neck joint, which matters for chest-up avatars.
- **OOD expression scaling and multi-pose landmarks:** Oracle single-image fitting shows GNM's basis can represent extreme OOD faces cleanly, so the remaining OOD gap comes from training data diversity (7 FEED subjects) and MediaPipe's landmark ceiling on extreme frowns and profiles. Scaling expressive data and using multi-pose MediaPipe-68 registration would address both.
