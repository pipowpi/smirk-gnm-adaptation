# smirk-gnm

Adapting [SMIRK](https://github.com/georgeretsi/smirk) to use Google's [GNM](https://github.com/google/GNM) head model instead of [FLAME](https://flame.is.tue.mpg.de/), while keeping SMIRK's neural translator (`SmirkGenerator`) frozen.

## Background

- **SMIRK** (Retsinas et al., CVPR 2024 — [arXiv:2404.04104](https://arxiv.org/abs/2404.04104), [CVPR](https://cvpr.thecvf.com/virtual/2024/poster/31174), [repo](https://github.com/georgeretsi/smirk)): Reconstructs expressive 3D faces by pairing a MobileNetV3 encoder with a neural translator (`SmirkGenerator`) that takes a monochrome rendered mesh + sparsely sampled input pixels, trained with an expression-cycle consistency loss.
- **FLAME** (Li et al., SIGGRAPH Asia 2017 — [paper](https://download.is.tue.mpg.de/flame/flame_paper.pdf), [project](https://flame.is.tue.mpg.de/)): SMIRK's default 3D head model (`5,023` vertices, `4` joints, linear shape/expression blendshapes + LBS).
- **GNM Head** (Ploumpis et al., 2026 — [repo](https://github.com/google/GNM), [shape docs](https://github.com/google/GNM/blob/main/gnm/shape/README.md)): Apache 2.0 statistical head model (`17,821` vertices, `35,324` triangles, `253` identity / `383` expression / `4` joints, including eyes, teeth, and tongue).

## How the Pipeline Works

Because `SmirkGenerator` stays frozen, it expects a `224x224` front-face shaded mesh render that looks like FLAME's. SMIRK does not clip the rendered mesh using the photo mask—the 3D mesh is truncated first, and its silhouette feeds into `masking.masking(...)`. Here we truncate GNM natively using `model.vertex_group('hockey_mask')` (8,870 triangles, no FLAME dependency at runtime).

The project runs in two phases:
1. **Phase 1 — Single-image compatibility check (done)**: Overfit GNM parameters to match FLAME's rendered mesh on single images (`scripts/fit_single.py --hockey-mask`), check the pixel error map (`scripts/make_diff_heatmap.py`), and pass both renders through the frozen `SmirkGenerator` to confirm GNM doesn't break the translator.
2. **Phase 2 — Encoder retraining (next)**: Replace SMIRK's FLAME encoder heads with `GNMEncoder` (`src/smirk_gnm/gnm_encoder.py`), load the pretrained MobileNetV3 backbones from `SMIRK_em1.pt`, and train **only the encoder** on GPU through `GNM -> GNMRenderer -> Frozen SmirkGenerator`.

## Layout

```text
smirk-gnm/
├── src/smirk_gnm/        # env.py, geometry.py, gnm_encoder.py, gnm_renderer.py
├── scripts/              # fit_single.py, make_diff_heatmap.py, smoke checks, server_probe.sh
├── tests/                # Fast unit tests (test_env.py, test_geometry.py)
├── configs/              # .env templates for Mac and NFS GPU cluster
├── patches/              # smirk_working_tree.patch
├── docs/results/         # Curated milestone figures & summary.json
├── pyproject.toml
└── .gitignore
```

## External Dependencies

Upstream repos, weights, and datasets stay **outside** this repo. Tested commits:
- `georgeretsi/smirk` @ `c7de404c4389` (optional patch in `patches/smirk_working_tree.patch`)
- `google/gnm` @ `846ab76b95d1`
- `facebookresearch/pytorch3d` @ `8698dfb41d95` *(macOS note: `import torch` before `pytorch3d._C`)*

Required local assets (not tracked in Git): `SMIRK_em1.pt`, `assets/FLAME2020/generic_model_numpy.pkl`, `assets/face_landmarker.task`, and `gnm_head.npz`.

## Setup

```bash
pip install -e .
cp configs/mac_local.env.example .env      # or configs/cluster_nfs.env.example on GPU cluster
python -m unittest discover -s tests -v
```

Path resolution order in `smirk_gnm.env`: active OS env vars > `.env` > local defaults. On the GPU cluster, keep data and outputs under `/nfs/<server>/add_disk0/<user>/` (or `add_disk1`), staying under ~100 GB; `cd` directly into the NFS path first to trigger automount.

## Running

**Phase 1 standalone `hockey_mask` fit + 6x error heatmap:**
```bash
MPLCONFIGDIR=/tmp/smirk-mpl-debug python scripts/fit_single.py \
  --hockey-mask \
  --out outputs/phase1_hockey_mask

python scripts/make_diff_heatmap.py --run-dir outputs/phase1_hockey_mask --gain 6.0
```
Useful flags: `--images <paths>`, `--params <file.npz>`, `--render-refine-steps <N>` (default `100`), `--head-dims <N>` (default `170`).

**Phase 2 GPU pre-flight check:**
```bash
bash scripts/server_probe.sh
python scripts/check_encoder_pipeline.py \
  --gnm-repo "$GNM_REPO" --smirk-repo "$SMIRK_REPO" \
  --model "$GNM_MODEL" --checkpoint "$SMIRK_CHECKPOINT" \
  --image "$SMIRK_REPO/samples/test_image1.png" --output outputs/smoke_encoder --device cuda
```

## Phase 1 Results (`docs/results/phase1_hockey_mask/`)

Standalone `hockey_mask` (zero FLAME 2D mask clipping), frozen `SmirkGenerator`, RGB MAE in `[0, 1]`:

| Sample | Silhouette IoU | `recon_vs_flame_face_mae` | FLAME Hull MAE | GNM Hull MAE |
| :--- | ---: | ---: | ---: | ---: |
| `01_test_image1` | `0.9616` | `0.01329` | `0.01912` | `0.01996` |
| `02_test_image2` | `0.9689` | `0.01240` | `0.01497` | `0.01521` |
| `03_skarsgard_frame74` | `0.9640` | `0.00919` | `0.00748` | `0.00792` |

These are single-image overfit diagnostics confirming translator compatibility—not a trained converter. `diff_heatmap.png` is amplified 6x so subtle shading differences are visible.

## Tags & Release Notes

- **`v0.1-phase1-hockey-mask`** (`9846b9c`): Initial repo setup with verified Phase 1 standalone GNM `hockey_mask` fitting (`fit_single.py`), 6x error heatmap (`make_diff_heatmap.py`), `GNMEncoder` / `GNMRenderer` scaffold, and curated Phase 1 proof (`96.2%–96.9%` silhouette IoU, `0.0092–0.0133` face MAE vs. FLAME).

## Git Rules

- Repo uses `sha256` hashing (needs Git >= 2.42 on Mac and cluster).
- Keep `main` runnable; develop on feature branches and run `unittest` before merging.
- Never commit `outputs/`, weights, meshes, `.npz`, archives, or `.env`.
- Document every new tag's specific changes under **Tags & Release Notes** above.
