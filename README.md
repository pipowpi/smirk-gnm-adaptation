# smirk-gnm

Adaptation of the [SMIRK](https://github.com/georgeretsi/smirk) 3D face reconstruction pipeline to use Google's [GNM](https://github.com/google/GNM) parametric head model as a standalone replacement for [FLAME](https://flame.is.tue.mpg.de/) while keeping SMIRK's neural image-to-image translator (`SmirkGenerator`) frozen.

## Background & Upstream Models

- **SMIRK** (*3D Facial Expressions through Analysis-by-Neural-Synthesis*, Retsinas et al., CVPR 2024 — [arXiv:2404.04104](https://arxiv.org/abs/2404.04104), [CVPR Poster](https://cvpr.thecvf.com/virtual/2024/poster/31174), [Code](https://github.com/georgeretsi/smirk)): Replaces traditional differentiable RGB rendering supervision with a neural image-to-image translator (`SmirkGenerator`) that reconstructs a face from a monochrome rendered 3D mesh plus sparsely sampled input pixels, paired with an augmented expression-cycle consistency pass.
- **FLAME** (*Learning a model of facial shape and expression from 4D scans*, Li et al., SIGGRAPH Asia 2017 — [Paper PDF](https://download.is.tue.mpg.de/flame/flame_paper.pdf), [Project & Assets](https://flame.is.tue.mpg.de/)): SMIRK's default 3D head model (`5,023` vertices, `4` articulated joints) combining linear shape and expression blendshapes with linear blend skinning (LBS).
- **GNM Head** (*GNM Head: A Generative aNthropometric Model of the human head*, Ploumpis et al., 2026 — [Code](https://github.com/google/GNM), [Model Docs](https://github.com/google/GNM/blob/main/gnm/shape/README.md)): Apache 2.0 statistical 3D head model (`17,821` vertices, `35,324` triangles, `253` identity / `383` expression / `4` joints, including eyes, teeth, and tongue) with multi-framework backends (`PyTorch`, `JAX`, `NumPy`, `TensorFlow`).

## Problem Statement & Architecture

SMIRK's `SmirkGenerator` is a 6-channel U-Net/ResNet translator that consumes `concat(rendered_mesh, masked_photo)` at `224x224` and synthesizes the reconstructed face. Because `SmirkGenerator` remains frozen, replacing FLAME with GNM requires two distinct stages:

1. **Phase 1 — Renderer & Geometry Compatibility Verification (Complete)**
   Verify via single-image overfitting that a truncated GNM mesh rendered through SMIRK's PyTorch3D pipeline produces shaded geometry close enough to FLAME's distribution that the frozen `SmirkGenerator` outputs artifact-free reconstructions.
   - **Truncation contract**: SMIRK does not clip the rendered mesh using the photo mask; rather, the 3D mesh is truncated *before* rasterization, and its silhouette feeds into `masking.masking(...)`. `GNMRenderer` truncates GNM natively via `model.vertex_group('hockey_mask')` (8,870 triangles, zero FLAME mask dependency).
   - **Fitting pipeline (`scripts/fit_single.py`)**:
     - Stage 1 (Neutral identity): Coarse-to-fine optimization of `head_[:80]` followed by `head_[80:170]` (4x L2 prior on tail modes), point-to-plane + normal-gated (`dot >= 0.5`) surface loss, neutral lip-contact clamping (`contact_targets`), and learnable similarity alignment residuals (`so3_exp`, log-scale, translation).
     - Stage 2 (Expression): Optimizes 350 regional expression weights (`left_eye_region_*`, `right_eye_region_*`, `lower_face_region_*`) with perioral surface/normal supervision and outer-lip contour edges.
     - Stage 3 (Image-space render refinement): Backpropagates mouth-ROI boosted render `L1` and interior spatial shading-gradient `L1` through PyTorch3D into GNM parameters while enforcing nose/mouth landmark error ceilings.

2. **Phase 2 — Direct `GNMEncoder` Training (In Progress)**
   Replace SMIRK's FLAME encoder heads with `GNMEncoder` (`src/smirk_gnm/gnm_encoder.py`), initialize the three MobileNetV3 backbones from `SMIRK_em1.pt`, and retrain **only the encoder** on GPU through `GNM -> GNMRenderer (hockey_mask) -> Frozen SmirkGenerator`.

## Repository Structure

```text
smirk-gnm/
├── src/smirk_gnm/
│   ├── env.py               # .env / OS env path resolution and Git provenance logging (stdlib only)
│   ├── geometry.py          # Umeyama similarity, differentiable vertex normals, SO(3) exp, lip contact
│   ├── gnm_encoder.py       # MobileNetV3-based GNM identity/expression/head-pose/camera encoder
│   └── gnm_renderer.py      # Standalone GNM hockey_mask adapter for SMIRK's PyTorch3D Renderer
├── scripts/
│   ├── fit_single.py        # Phase 1 3-stage FLAME->GNM fitting + frozen-translator evaluation
│   ├── make_diff_heatmap.py # 4-column signed render diff & recon abs diff visualizer (stdlib only)
│   ├── check_gnm_render.py  # Standalone PyTorch3D + GNM gradient smoke test
│   ├── check_smirk_adapter.py # GNMRenderer -> SMIRK lighting/projection gradient check
│   ├── check_encoder_pipeline.py # End-to-end GNMEncoder -> GNM -> GNMRenderer backward pass check
│   ├── train_synthetic_smoke.py  # 1-pair CUDA optimizer wiring test (not real-image training)
│   └── server_probe.sh      # Read-only GPU/CUDA/storage inventory script for cluster nodes
├── tests/
│   ├── test_env.py          # Unit tests for path resolution & Git provenance
│   └── test_geometry.py     # Unit tests for geometry math & autograd
├── configs/
│   ├── mac_local.env.example
│   └── cluster_nfs.env.example
├── patches/
│   └── smirk_working_tree.patch
├── docs/results/phase1_hockey_mask/ # Curated Phase 1 benchmark figures & summary.json
├── pyproject.toml
└── .gitignore
```

## External Dependencies & Provenance

Upstream repositories, model weights, and datasets are intentionally kept **outside** this repository. Tested base revisions:

| Dependency | Upstream Repository | Verified Commit | Notes |
| :--- | :--- | :--- | :--- |
| SMIRK | `https://github.com/georgeretsi/smirk.git` | `c7de404c4389` | Optional local patch in `patches/smirk_working_tree.patch` |
| GNM | `https://github.com/google/gnm.git` | `846ab76b95d1` | PyTorch backend (`gnm.shape.gnm_pytorch`) |
| PyTorch3D | `https://github.com/facebookresearch/pytorch3d.git` | `8698dfb41d95` | On macOS builds, `import torch` must precede `pytorch3d._C` |

Required external model assets (not tracked in Git):
- `SMIRK_em1.pt` (SMIRK pretrained encoder + generator weights)
- `assets/FLAME2020/generic_model_numpy.pkl` (Chumpy-free NumPy conversion of FLAME 2020)
- `assets/face_landmarker.task` (MediaPipe face landmarker)
- `gnm_head.npz` (GNM v3.0 head model: 17,821 vertices, 35,324 triangles, 253 identity / 383 expression / 4 joints)

## Environment Setup

Install the local package in editable mode and configure paths via `.env` (gitignored). Path resolution precedence in `smirk_gnm.env.resolve_project_paths()` is: **active OS env vars > `.env` > local defaults**.

```bash
pip install -e .
cp configs/mac_local.env.example .env      # local macOS development
# or on the Linux GPU cluster:
cp configs/cluster_nfs.env.example .env
```

### Cluster Storage Rules (NFS)
- Do not write datasets, environments, or checkpoints to local `/data` if full or to home directories.
- Store all large artifacts under `/nfs/<server>/add_disk0/<user>/` (or `add_disk1`), staying within quota (~100 GB). Note that `/nfs/<server>` mounts lazily on first `cd` into the target path.

## Usage

### Unit Tests
Run before every commit (zero external datasets or GPU required):
```bash
python -m unittest discover -s tests -v
```

### Phase 1: Standalone `hockey_mask` Overfit & Error Map
Runs the 3-stage fit using GNM's native `hockey_mask` with **no FLAME 2D silhouette clipping**, then generates a 6x-amplified error heatmap:
```bash
MPLCONFIGDIR=/tmp/smirk-mpl-debug python scripts/fit_single.py \
  --hockey-mask \
  --out outputs/phase1_hockey_mask

python scripts/make_diff_heatmap.py --run-dir outputs/phase1_hockey_mask --gain 6.0
```
Key flags for `scripts/fit_single.py`:
- `--images <path ...>`: Run on custom images (defaults to SMIRK's `test_image1.png`, `test_image2.png`, and `skarsgard.mp4` frame 74).
- `--params <file.npz>`: Fit directly from saved FLAME parameters without invoking MediaPipe or `SmirkGenerator`.
- `--hockey-mask`: Standalone GNM truncation (required for Phase 1 compatibility verification).
- `--render-refine-steps <N>`: Stage 3 differentiable render steps (default `100`; set `0` to ablate geometric Stages 1-2 only).
- `--head-dims <N>`: Number of `head_*` identity coefficients to unlock (default `170`).

### Phase 2 Pre-flight Smoke Tests (GPU Server)
```bash
bash scripts/server_probe.sh
python scripts/check_encoder_pipeline.py \
  --gnm-repo "$GNM_REPO" --smirk-repo "$SMIRK_REPO" \
  --model "$GNM_MODEL" --checkpoint "$SMIRK_CHECKPOINT" \
  --image "$SMIRK_REPO/samples/test_image1.png" --output outputs/smoke_encoder --device cuda
```

## Phase 1 Verified Benchmark (`v0.1-phase1-hockey-mask`)

Results from `docs/results/phase1_hockey_mask/summary.json` (standalone `hockey_mask`, frozen `SmirkGenerator`, identical masked photo input across FLAME and GNM branches):

| Sample | Standalone Silhouette IoU | `recon_vs_flame_face_mae` | FLAME Hull MAE | GNM Hull MAE |
| :--- | ---: | ---: | ---: | ---: |
| `01_test_image1` | `0.9616` | `0.01329` | `0.01912` | `0.01996` |
| `02_test_image2` | `0.9689` | `0.01240` | `0.01497` | `0.01521` |
| `03_skarsgard_frame74` | `0.9640` | `0.00919` | `0.00748` | `0.00792` |

**Scope & limitations**: These are per-image overfit diagnostics confirming renderer/translator compatibility, not a learned parameter converter or held-out generalization benchmark. RGB MAE is reported on `[0, 1]`; `docs/results/phase1_hockey_mask/diff_heatmap.png` amplifies pixel differences by `6x` for visual inspection.

## Development & Git Conventions

- **Object format**: This repository uses `sha256` object hashing (requires Git >= 2.42 on both Mac and cluster nodes).
- **Branching**: Keep `main` always runnable. Develop on short-lived branches (`phase2/encoder-training`, `refactor/<topic>`, `exp/<topic>`) and merge only after `py_compile` and `unittest` pass.
- **Commits & tags**: Keep commits atomic and scoped to one logical change. Tag verified milestones (`v0.1-phase1-hockey-mask`, `v0.1.1`, `v0.2-phase2-encoder`); never move a pushed tag.
- **Artifact policy**: Never commit `outputs/`, checkpoints (`*.pt`, `*.pth`, `*.ckpt`), meshes (`*.ply`, `*.obj`), numpy dumps (`*.npz`, `*.npy`), archives, or `.env`. Only small curated milestone summaries belong under `docs/results/`.
- **Provenance**: Pipeline runners record `git_metadata()` (`commit`, `branch`, `dirty`) in their output `summary.json` so every experiment maps back to an exact revision.
