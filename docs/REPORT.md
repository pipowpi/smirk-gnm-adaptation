# SMIRK-GNM: Replacing FLAME with Google's Open-Source Global Neural Model for Real-Time 3D Facial Expression Reconstruction

**Author:** Gopi Krishna Kanugula (`pi.kanugula@gmail.com`)  
**Course:** CSE 527 — Computer Vision, Stony Brook University (Fall 2026)  
**Final Milestone Tag:** `v0.6.0-contact-laplacian-final` (`stage2_contact_w100_lap150_10ep`)

---

## Abstract

Monocular 3D facial reconstruction pipelines such as **SMIRK** rely on the **FLAME** morphable model (`5,023` vertices, `50` global expression dimensions), which carries restrictive non-commercial licensing and coarse mesh resolution around fine facial creases. **SMIRK-GNM** replaces FLAME with Google's Apache-2.0 **Global Neural Model (GNM)** (`17,821` vertices, `170` facial identity + `350` regional expression dimensions) while keeping SMIRK's three MobileNetV3-Large encoders and frozen neural translator (`SmirkGenerator`) strictly unchanged for controlled parity—with **zero FLAME dependency in Stage 2 and at inference**.

Solving three core 3D vision challenges—front-face silhouette alignment, shading-manifold collapse under pure self-supervision, and orthographic-blind depth shear across GNM's 350-dim regional basis—our final model (**`S2-Contact100-Lap150`**) achieves:
- **Unseen expressive FEED val ($N{=}300$):** Beats SMIRK-FLAME on PSNR (**`+0.123 ± 0.069 dB`**, `27.17` vs `27.04`), Face L1 (`-0.00053`), **best Mouth L1 (`0.04749`, `-0.00124` vs FLAME)**, and **best DINOv2 similarity (`0.9479`)**, at `3.13 ms/img`.
- **Held-out in-the-wild CelebA+FFHQ val ($N{=}300$):** Strongest out-of-domain generalization of all Stage 2 models—beating FLAME on **Face L1 (`0.04939`)** and **DINOv2 (`0.9357`)**, tying FLAME on **PSNR (`25.29 dB`, `-0.021 ± 0.069`)**, and achieving the best Stage 2 blind AlexNet perceptual score (`0.4124`).
- **Temporal video stability & disentanglement:** Matches SMIRK-FLAME temporal clay smoothness on `dafoe.mp4` (`Render ΔL1 0.03358` vs `0.03329`, `22.20` vs `22.68 ms/frame`), visibly smooths pursed-lip corrugation (`f=65`), and produces clean `4×4` identity × expression transfer.

---

## 1. System Architecture & Two-Stage Pipeline

```mermaid
flowchart LR
    I["Input RGB Crop (224x224)"] --> E["GNMEncoder (3x MobileNetV3-Large)"]
    E -->|"170 id + 350 expr + 6 pose/cam"| G["Apache-2.0 GNM (17,821 verts)"]
    G --> R["GNMRenderer (hockey_mask, 8,870 tris)"]
    R -->|"Clay Render (180/255 albedo)"| T["Frozen SmirkGenerator"]
    I -->|"Sparse Masked Face Pixels"| T
    T --> O["Photorealistic RGB Recon"]
    G -.->|"Stage 2 Only: Canonical ΔV & 3D Landmarks"| REG["L_contact (Y-hinge + Z-shear) + L_lap"]
```

### Key Design Decisions
1. **Standalone `hockey_mask` Front-Face Renderer (`DEC-001`):** Extracts GNM's native `hockey_mask` vertex group (`8,870` triangles) directly into SMIRK's PyTorch3D renderer with a neutral-template orthographic camera, reaching `96.2%–96.9%` silhouette IoU and `~1%` RGB face MAE vs FLAME with zero FLAME dependency at inference.
2. **Restricted Facial Subspace (`DEC-003`):** Predicts GNM's active facial subspace (`170` head identity + `350` eye/lower-face expression + `6` pose/camera dims) and scatters into full `253`/`383` GNM tensors, eliminating dead neck/ear/internal-mouth DOFs.
3. **Two-Stage Training (`DEC-004`):**
   - **Stage 1 (`stage1_teacher_robust_aug`, 15 ep):** Distills SMIRK's FLAME teacher renders, landmarks, and reconstructions onto GNM on mixed `FEED` + `8k CelebA+FFHQ` with frozen SMIRK expression backbone, exact $2\times 3$ affine jitter, encoder-input-only forehead occlusion/blur, and shift-invariant brow + nose-mouth scrunch losses.
   - **Stage 2 (`stage2_contact_w100_lap150_10ep`, 10 ep):** Removes FLAME completely. Fine-tunes `GNMEncoder` through `GNM -> GNMRenderer -> Frozen SmirkGenerator` with frozen `shape_encoder`, Stage 1 identity/camera anchor ($\lambda_{\text{anc}}{=}0.25$), 1:1 `CelebA+FFHQ` replay, MediaPipe inner-face landmarks, VGG16 perceptual loss, frozen Apache-2.0 DINOv2 ViT-S/14 semantic loss (training-time only), and canonical 3D geometric regularization (`DEC-005`).

### Canonical 3D Cross-Boundary Contact & Displacement Laplacian Regularization (`DEC-005`)
Let $V_{\text{canon}}(\beta_{\perp}, \psi)$ denote canonical zero-pose GNM vertices with detached identity $\beta_{\perp}$ (so 100% of geometric gradients flow strictly into `expression_encoder`) and $s$ be the neutral `hockey_mask` XY span:

- **Surface-Graph Displacement Laplacian** on $\Delta V = V_{\text{canon}}(\beta_{\perp}, \psi) - V_{\text{canon}}(\beta_{\perp}, 0)$ with deduplicated undirected mesh edges (preserving exact uniform boundary weights along eyelids and lips):

$$\mathcal{L}_{\text{lap}} = \frac{1}{|V|}\sum_{i \in V} \left\| \frac{\Delta V_i}{s} - \frac{1}{|N(i)|}\sum_{j \in N(i)} \frac{\Delta V_j}{s} \right\|_2^2$$

- **Canonical 3D Cross-Boundary Contact Loss** across opposing eyelid (`37,38,43,44` ↔ `41,40,47,46`) and inner-lip (`61,62,63` ↔ `67,66,65`) pairs $\mathcal{P}$, where $\Delta y_p = (y_{u_p} - y_{l_p})/s$, $\Delta z_p = (z_{u_p} - z_{l_p})/s$, and $\Delta z_{p,0}$ is each subject's neutral anatomical depth offset:

$$\mathcal{L}_{\text{contact}} = \frac{1}{|\mathcal{P}|}\sum_{p \in \mathcal{P}} \Big[ \mathrm{ReLU}(-\Delta y_p)^2 + \exp\!\Big(-\frac{\mathrm{ReLU}(\Delta y_p)_{\perp}}{0.03}\Big) (\Delta z_p - \Delta z_{p,0})^2 \Big]$$

Detaching $\mathrm{ReLU}(\Delta y_p)$ inside the exponential gate prevents the optimizer from forcing closed lips open to reduce depth shear, subtracting $\Delta z_{p,0}$ yields exact zero loss at neutral, and wide-open expressions ($\Delta y_p \approx 0.15$) receive $<0.7\%$ weight.

---

## 2. Quantitative Benchmarks

### 2.0 Evaluation Protocol & Model-Selection Criteria (Following SMIRK, CVPR 2024)
In SMIRK (Sec. 4.2), Retsinas et al. note that raw 3D vertex error is dominated by identity face shape and cannot directly compare different 3DMM topologies (e.g., FLAME `5,023` verts vs. GNM `17,821` verts). Following SMIRK's reference framework, we evaluate models across three complementary tiers on $N{=}300$ held-out samples per split inside the shared FLAME face mask with deterministic sparse masking and paired 95% confidence intervals vs. `SMIRK-FLAME`:
1. **Unbiased Fresh-UNet Reconstruction Faithfulness (Exact SMIRK Table 2 Protocol):** Freeze each 3D encoder, train a freshly initialized 5-epoch `SmirkGenerator` UNet from the exact same seed/data/loss (`L1 + VGG16`) per model to eliminate FLAME-trained generator bias, and report **Face L1 ↓**, **VGG Loss ↓** (SMIRK Table 2 reference columns), **Mouth L1 ↓**, **PSNR / SSIM**, and strictly blind **AlexNet ↓** (never optimized during encoder or UNet training).
2. **Controlled Frozen-Translator Parity:** Pass both FLAME and GNM clay renders through SMIRK's pretrained frozen `SmirkGenerator` (a conservative test favoring FLAME) to verify drop-in compatibility and isolated GPU latency.
3. **Direct 3D Mesh Diagnostics:** Report **ground-truth-free intrinsic canonical 3D quality** (cross-boundary contact loss, closed-lip depth shear $|\Delta Z|/s$, vertical interpenetration, and displacement Mesh Laplacian) alongside Umeyama Procrustes-aligned **3D surface parity vs. FLAME (mm)** (labeled strictly as baseline parity, not ground-truth 3D scans).

*Note:* AffectNet emotion-MLP (SMIRK Table 1) and MultiFace 3D scans (SMIRK App. B) require gated datasets unavailable locally; MediaPipe Inner NME and DINOv2 Sim are flagged ($^\star$) as Stage 2 training objectives, while **AlexNet Dist** is strictly blind.

### 2.1 Main Parity Ladder — Frozen FLAME Translator (FEED Val & CelebA+FFHQ Val)

| Model | FEED Sil. IoU | FEED Inner NME$^\star$ | FEED Mouth L1 | FEED $\Delta$PSNR (dB) | FEED AlexNet (blind) | CelebA Sil. IoU | CelebA Face L1 | CelebA $\Delta$PSNR (dB) | CelebA AlexNet (blind) | CelebA DINOv2$^\star$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` (ref) | `1.0000` | `0.0678` | `0.04873` | `0.000` (`27.04`) | `0.3513` | `1.0000` | `0.04970` | `0.000` (`25.31`) | `0.4063` | `0.9356` |
| `S1-5k` (v2) | `0.9334` | `0.0802` | `0.05012` | `-0.500` | `0.3626` | `0.9488` | `0.05041` | `-0.170` | `0.4151` | `0.9320` |
| `S1-20k` (CelebA+FFHQ) | `0.9513` | `0.0721` | `0.04922` | `-0.220` | `0.3574` | `0.9632` | `0.04943` | `-0.010` | **`0.4029`** | `0.9357` |
| `S1-Robust` (15 ep) | **`0.9644`** | `0.0678` | `0.04810` | `+0.031 ± 0.060` (tie) | **`0.3531`** | **`0.9686`** | `0.05000` | `-0.067 ± 0.062` | `0.4088` | `0.9322` |
| `S2-RobustSem` (10 ep) | `0.9416` | **`0.0469`** | `0.04776` | **`+0.188 ± 0.070`** | `0.3549` | `0.9516` | `0.04970` | `-0.035 ± 0.067` (tie) | `0.4139` | `0.9353` |
| `S2-Contact100` (10 ep) | `0.9420` | `0.0480` | `0.04762` | `+0.154 ± 0.069` | `0.3545` | `0.9527` | `0.04976` | `-0.053 ± 0.066` (tie) | `0.4133` | `0.9349` |
| **`S2-Contact100-Lap150`** | `0.9418` | `0.0491` | **`0.04749`** | `+0.123 ± 0.069` | `0.3554` | `0.9533` | **`0.04939`** | **`-0.021 ± 0.069` (tie)** | **`0.4124`** | **`0.9357`** |

*Frozen-translator note & DINOv2 readout:* Table 2.1 verifies drop-in compatibility with SMIRK's pretrained FLAME translator (`~3.1–3.3 ms/img`); across evaluation runs (`eval_laplacian_*.json` vs. `eval_mesh3d_*.json`), random sparse-mask draws shift frozen-translator PSNR by `~0.06 dB` while deterministic geometry (`Sil. IoU`, `Inner NME`, 3D mesh metrics) is bit-for-bit invariant.

### 2.1b Expanded 8-Subject Unseen FEED ($N{=}800$), Tier 2 Ablations & Tier 1 Diagnostics
Expanding held-out evaluation from 2 to **8 unseen FEED subjects ($N{=}800$)** confirms that **`SMIRK-GNM (Full)`** (`S2-Contact100-Lap150`) generalizes cleanly: **Silhouette IoU `0.9380`**, **Inner NME `0.0630`** vs. `SMIRK-FLAME` `0.0786` (`-19.8%`), **$\Delta$PSNR `+0.097 ± 0.046 dB`**, **$\Delta$SSIM `+0.0012 ± 0.0007`**, **$\Delta$Face L1 `-0.00099 ± 0.00028`**, **$\Delta$Mouth L1 `-0.00098 ± 0.00063`**, blind **$\Delta$AlexNet `+0.0081 ± 0.0026`**, 3D Mesh→FLAME **`2.54 / 5.71 mm`**, Lip $|\Delta Z|/s$ **`0.63`**, and Lap **`2.54`**. By contrast, `Static GenAdapt` raises PSNR (`+0.435 ± 0.056 dB`) at the cost of L1-adapted blur (blind $\Delta$AlexNet **`+0.0216`**).

- **Tier 2 Multi-Seed & DINOv2 Ablations ($N{=}300$):** Multi-seed reproducibility (`Seed 123`) is tight (`0.006–0.06 dB` PSNR, `0.01–0.02 mm` 3D error); removing **DINOv2** (`w/o DINOv2`) degrades held-out CelebA+FFHQ by `-0.053 dB` PSNR and `+0.0026` blind AlexNet.
- **Tier 1 Shape Invariance & GPU Latency:** Across expressions on unseen subjects, GNM's identity code is **`2.8×` more expression-invariant** than FLAME on `ID_10` ($N{=}138$, Rel-L2 `0.1196` vs. `0.3348`, cos `0.9937` vs. `0.9463`) and **`2.5×` more invariant** on `ID_8` ($N{=}162$, `0.0967` vs. `0.2386`, cos `0.9961` vs. `0.9719`). End-to-end GPU latency is **faster than FLAME** (`31.64` vs. `33.32 ms` at `B=1`; `7.67` vs. `7.88 ms/img` at `B=8`), with `hockey_mask` blendshape slicing yielding a **`2.22×–3.70×`** decode speedup.
- **Tier 1 OOD Failure Root-Cause Audit:** On extreme wild OOD photos (`test_image1`, `test_image2`), oracle fitting confirms GNM's 350-dim basis expresses them cleanly (`Oracle L2 = 21.44 / 22.21`), whereas single-pass `SMIRK-GNM (Full)` inflates the expression vector **`4.4×–4.6×`** (`93.58 / 103.01`, `~40%` of dims $>3\sigma$) due to studio-vs-wild domain factorization, compounded by a MediaPipe landmark ceiling (flattening extreme frontal frowns and hallucinating mouths at `80°–90°` profiles).

### 2.2 Exact SMIRK (CVPR 2024, Table 2) Fresh 5-Epoch UNet Protocol
Training an identical fresh 5-epoch UNet from scratch per frozen encoder (`seed=42`, `4,000` FEED + `4,000` CelebA+FFHQ train, cosine LR `1e-3 → 1e-4`, `L1 + 0.15·VGG16`, evaluated on `N=300` val per split) removes FLAME-generator bias completely (note: absolute L1/VGG values reflect our 8k corpus and crop scaling, so only within-protocol paired $\Delta$ vs. `SMIRK-FLAME` is compared to SMIRK's CVPR paper; unseeded `DataLoader(num_workers=4)` augmentations also introduce `~±0.001` Face L1 / `±0.13 dB` PSNR / `±0.005` AlexNet run-to-run probe variance, placing `SMIRK-GNM (Full)` and `Static GenAdapt` at honest parity with `SMIRK-FLAME` within probe noise). All four UNets converged cleanly and monotonically over 5 epochs (final ep-5 train total loss: `0.1196` for `S2-Contact100-Lap150` vs. `0.1205` `S2-RobustSem`, `0.1208` `S1-Robust`, `0.1210` `SMIRK-FLAME`). **`S1-Robust` vs. `S2-Contact100-Lap150`:** On CelebA+FFHQ, `S1-Robust` wins or ties `SMIRK-FLAME` on all 6 metrics (exact `0.6664` vs. `0.6664` blind AlexNet tie, `+0.0002 ± 0.0006` VGG tie; 11/12 wins/ties across both splits), proving zero GNM topology deficit—but it still relies on FLAME during training and exhibits `10×–36×` higher 3D lip/eyelid interpenetration. Zero-FLAME **`S2-Contact100-Lap150`** beats `SMIRK-FLAME` significantly on **Face L1**, **Mouth L1**, and **PSNR** across **both** splits plus **FEED SSIM** (`0.7838` vs `0.7799`, `+0.0040 ± 0.0008`), cuts Inner NME by `28%–31%`, and cuts unregularized `S2-RobustSem`'s OOD VGG gap `3×` (`+0.0028 → +0.0009`, within `0.26%` of FLAME) and OOD blind AlexNet gap `39%` (`+0.0106 → +0.0065`):

**FEED Val ($N{=}300$, Fresh 5-ep UNet):**

| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG Loss ↓ | Mouth L1 ↓ | AlexNet (blind) ↓ | PSNR (dB) ↑ | SSIM ↑ | $\Delta$Face L1 vs. FLAME | $\Delta$PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` (baseline) | `0.04888` | **`0.2940`** | `0.05908` | **`0.5348`** | `24.65` | `0.7799` | `ref` | `ref` |
| `S1-Robust` | `0.04876` | `0.2952` | `0.05879` | `0.5367` (tie) | `24.76` | `0.7827` | `-0.00011 ± 0.00024` (tie) | `+0.106 ± 0.041` |
| `S2-RobustSem` | `0.04821` | `0.2966` | `0.05811` | `0.5446` | **`24.81`** | `0.7819` | `-0.00066 ± 0.00024` | **`+0.161 ± 0.047`** |
| **`S2-Contact100-Lap150`** | **`0.04773`** | `0.2956` | **`0.05655`** | `0.5454` | `24.73` | **`0.7838`** | **`-0.00115 ± 0.00024`** | `+0.085 ± 0.049` |

**CelebA+FFHQ Val ($N{=}300$, Fresh 5-ep UNet):**

| Model (Fresh 5-ep UNet) | Face L1 ↓ | VGG Loss ↓ | Mouth L1 ↓ | AlexNet (blind) ↓ | PSNR (dB) ↑ | SSIM ↑ | $\Delta$Face L1 vs. FLAME | $\Delta$PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` (baseline) | `0.06753` | **`0.3475`** | `0.06966` | **`0.6664`** | `22.22` | `0.7389` | `ref` | `ref` |
| `S1-Robust` | `0.06659` | `0.3478` | `0.06868` | **`0.6664`** (tie) | **`22.33`** | **`0.7396`** | `-0.00094 ± 0.00034` | **`+0.111 ± 0.041`** |
| `S2-RobustSem` | `0.06689` | `0.3504` | `0.06907` | `0.6770` | `22.20` | `0.7365` | `-0.00064 ± 0.00035` | `-0.017 ± 0.046` (tie) |
| **`S2-Contact100-Lap150`** | **`0.06596`** | `0.3484` | **`0.06833`** | `0.6729` | `22.28` | `0.7364` | **`-0.00157 ± 0.00035`** | `+0.062 ± 0.041` |

### 2.3 Causal Architectural Diagnostics

| Experiment | FEED $\Delta$PSNR (dB) | FEED $\Delta$AlexNet (blind) | CelebA $\Delta$SSIM | FEED Sil. IoU | Causal Takeaway |
| --- | ---: | ---: | ---: | ---: | --- |
| `stage2_zero_flame_scratch` (5 ep) | `-0.456 ± 0.084` | `+0.0214` (`5×` worse) | `-0.0058` | `0.8963` | Dome-forehead collapse proves Stage 1 warm-start is essential (`DEC-004`). |
| `stage2_unfrozen_gen` (5 ep, no GAN) | `+0.517 ± 0.075` | `+0.0042` | `-0.0128 ± 0.0029` | `0.9431` | Boosts in-domain PSNR but adds no-GAN L1 skin blur & mask halo OOD; validates frozen translator. |
| `michael_basis_ceiling` (`fit_single.py`) | — | — | — | `0.9613` | `gnm_hull_mae 0.01999` vs `flame_hull_mae 0.01913` (`Δ 0.00747`); proves GNM's 350-dim basis is not the bottleneck. |

### 2.4 4-Way 3D Geometric Regularization & Direct 3D Mesh Quality ($N{=}300$)

Evaluating directly on the 3D vertices across all $N{=}300$ held-out faces confirms why `S2-Contact100-Lap150` dominates unregularized Stage 2: canonical 3D contact cuts closed-lip depth shear $|\Delta Z|/s$ by **`5.2×`** on FEED (`3.72 → 0.71 ×10⁻³`) and **`9.5×`** on CelebA+FFHQ (`4.64 → 0.49 ×10⁻³`) while slashing contact loss **`16×–44×`**, and light Laplacian (`w=150`) cuts high-frequency mesh roughness **`24%–26%`** (`3.34 → 2.53` FEED; `3.49 → 2.60` CelebA) while maintaining tight **`2.46–2.56 mm`** mean Procrustes 3D parity to FLAME:

| Split / Model | Mesh→FLAME Mean / P95 (mm) | 3D Inner LM vs FLAME (mm) | Contact Loss ($\times 10^{-6}$) ↓ | Closed Lip $\|\Delta Z\|/s$ ($\times 10^{-3}$) ↓ | Pen. ($\times 10^{-3}$) ↓ | Mesh Lap. ($\times 10^{-6}$) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FEED** `S1-Robust` | `2.17 / 5.34` | `1.54` | `78.33` | `3.95` | `2.41` | **`2.52`** |
| **FEED** `S2-RobustSem` | `2.57 / 5.82` | `3.25` | `41.59` | `3.72` | `0.66` | `3.34` |
| **FEED** `S2-Contact100` | `2.59 / 5.84` | `3.32` | **`2.29`** | **`0.65`** | **`0.23`** | `3.24` |
| **FEED** **`S2-Contact100-Lap150`** | **`2.56 / 5.78`** | `3.31` | `2.54` | `0.71` | `0.24` | `2.53` |
| **CelebA** `S1-Robust` | `2.12 / 5.20` | `1.64` | `48.57` | `3.21` | `1.41` | `2.86` |
| **CelebA** `S2-RobustSem` | `2.46 / 5.56` | `3.22` | `44.08` | `4.64` | `0.19` | `3.49` |
| **CelebA** `S2-Contact100` | `2.48 / 5.56` | `3.27` | **`0.98`** | **`0.48`** | **`0.04`** | `3.37` |
| **CelebA** **`S2-Contact100-Lap150`** | **`2.46 / 5.51`** | `3.27` | `0.99` | `0.49` | **`0.04`** | **`2.60`** |

| Regularizer (Earlier 5-ep vs 10-ep Bracket) | FEED $\Delta$PSNR (dB) | FEED Inner NME$^\star$ | CelebA $\Delta$PSNR (dB) | CelebA AlexNet (blind) | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| None (`S2-RobustSem`, 10 ep) | `+0.188` | `0.0469` | `-0.035` | `0.4139` | Strong FEED, 4× inner-lip `|dZ|` depth shear, weaker OOD. |
| Isotropic L2 (`5e-3`, 5 ep) | `-0.166` | `0.0623` | `-0.301` | `0.4232` | Over-damps all 350 dims; collapses macro expressions. |
| Surface Lap (`w=500`, 5 ep) | `-0.002` | `0.0508` | `-0.179` | `0.4176` | Beats L2 across every metric; topologically blind across lip slit. |
| Surface Lap+Huber (`w=2000`, 5 ep) | `+0.002` | `0.0515` | `-0.240` | `0.4173` | Best FEED blind AlexNet (`0.3534`), but softens brows (`0.0720` NME). |
| Contact only (`w=100`, 10 ep) | `+0.154` | `0.0480` | `-0.053` | `0.4133` | Cuts closed-lip `|ΔZ|` 5×–9× while holding FEED PSNR & brows crisp. |
| **Contact + Light Lap (`100 / 150`, 10 ep)** | **`+0.123`** | **`0.0491`** | **`-0.021`** | **`0.4124`** | **Best overall:** cleans lip seam, cuts Mesh Lap. 25%, best OOD & fresh-UNet Face/Mouth L1. |

### 2.5 Temporal Video Stability (`dafoe.mp4`, 99 frames, 30 fps)

| Model | Inner Jitter (↓) | Brow Jitter (↓) | Mouth Jitter (↓) | Render $\Delta$L1 (↓) | GPU ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SMIRK-FLAME` (baseline) | `0.04536` | `0.04104` | `0.05162` | `0.03329` | `22.68` |
| `S1-Robust` | **`0.04425`** | **`0.04075`** | **`0.04974`** | **`0.03225`** | `22.46` |
| `S2-RobustSem` | `0.04553` | `0.04116` | `0.05247` | `0.03348` | **`21.86`** |
| **`S2-ContactLap`** | `0.04658` | `0.04180` | `0.05391` | `0.03358` | `22.20` |

---

## 3. Qualitative Visual Results

### 3.1 Full Stage 1 → Stage 2 Ablation Progression on Identical Identities (Highlighted ROIs)
Same 8 identities (`2 OOD + 3 unseen FEED val + 3 held-out CelebA+FFHQ val`) across `SMIRK-FLAME → Head-Only → S1-5k → S1-20k → S1-Expr → S1-Robust → S2-Brow → S2-RobustSem`, with **cyan boxes** highlighting brow/upper-face gains and **orange boxes** highlighting lip/lower-face gains:

![8-face Stage 1 to Stage 2 ablation progression with brow and lip highlight boxes](results/cv_upgrade/ablation_progression_clay_boxes.png)

### 3.2 Final Stage 2 Regularization Comparison (`S1-Robust → S2-Contact100-Lap150`)
Continuing from `S2-RobustSem` on the same 8 faces, canonical 3D cross-boundary contact + light Laplacian (`S2-Contact100-Lap150`) eliminates the closed-lip seam roughness while preserving Stage 2's brow furrow and mouth expressivity:

![8-face clay comparison across S1-Robust, S2-RobustSem, S2-Contact100, and S2-Contact100-Lap150](results/research_exp/contact_stage2_clay_compare.png)

### 3.3 In-the-Wild Video Keyframes (`dafoe.mp4`)
Notice **`f=65`** (tense pursed-lip scowl): `S2-ContactLap` preserves Stage 2's deep brow furrow and pursed mouth while visibly smoothing the vertical lip corrugation present in `S2-RobustSem`.

![dafoe.mp4 keyframe comparison](results/research_exp/dafoe_final_compare_keyframes.png)

### 3.4 `4×4` Identity × Expression Disentanglement (`S2-Contact100-Lap150`)
Row = Identity source ($\beta$, pose, camera, lighting); Column = Expression donor ($\psi$). Both 3D clay and frozen-`SmirkGenerator` neural renders transfer expressions cleanly without identity leakage.

| 3D Clay Transfer | Photorealistic Neural Transfer |
| :---: | :---: |
| ![4x4 Clay Transfer](results/research_exp/transfer_final_4x4_clay.png) | ![4x4 Neural Transfer](results/research_exp/transfer_final_4x4_recon.png) |

---

## 4. Limitations & Future Work (Phase 2 Roadmap)

- **Face-specific self-supervised semantic loss (`Sapiens 2`):** Frozen DINOv2 ViT-S/14 improved Silhouette IoU (`+0.6–0.7%`) and Nose NME, but DINOv2 is trained on general images rather than human faces. Replacing DINOv2 with **Sapiens 2** (face-centric self-supervised embeddings) is the immediate Phase 2 upgrade for capturing subtle OOD micro-expressions (e.g., nasolabial disgust creases).
- **Full GNM parameter space (eyeballs, ears, teeth, tongue):** To preserve strict FLAME parity in this proof-of-concept, we restricted rendering to `hockey_mask` and zeroed GNM's 33 tongue/pupil dims. Expanding the encoder and renderer to predict **eyeballs, ears, teeth, and tongue** unlocks capabilities beyond FLAME.
- **Neck-rotation vs. camera-pose disentanglement:** Like most single-frame 3DMM predictors, our pose head fixes neck rotation to identity and absorbs head motion into camera pose (causing shoulders to move rigidly with the head). Jointly predicting separate **neck rotation** and **camera pose** degrees of freedom—ideally with temporal video tracking—is essential for chest-up human avatars.
- **Translator & encoder scaling:** Fine-tuning `SmirkGenerator` jointly with SMIRK's PatchGAN discriminator, scaling expressive training data beyond 7 FEED subjects, and adding lightweight temporal smoothing over MediaPipe face crop boxes will further close the remaining OOD perceptual and jitter margins.

---

## 5. Reproducibility & Milestone Tags

All experiments are versioned on `main` / `feat/smirk-benchmark-eval` with 48 unit tests (`python3 -m unittest discover -s tests -v`), `manifest_sha256` dataset provenance, and annotated Git milestone tags:
- `v0.1-phase1-hockey-mask` → Standalone `hockey_mask` renderer & Phase 1 fitting
- `v0.3.0-stage1-encoder` → CelebA 5k Stage 1 warm-start
- `v0.3.2-stage1-20k-mixed` → CelebA+FFHQ 20k Stage 1
- `v0.3.3-stage1-expressive` → Expressive Stage 1 (`freeze_expression_backbone`, brow detail)
- `v0.4.0-stage2-selfsup-feed` → First zero-FLAME Stage 2 self-supervised run
- `v0.4.2-stage2-robust-semantic` → Robust affine/occlusion aug + scrunch + DINOv2 semantic loss
- `v0.5.1-causal-diagnostics` → Scratch, unfrozen-generator, basis-ceiling, video jitter, and transfer diagnostics
- `v0.6.0-contact-laplacian-final` → Final canonical 3D contact + light Laplacian model (`stage2_contact_w100_lap150_10ep`)
