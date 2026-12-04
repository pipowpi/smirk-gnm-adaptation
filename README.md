# SMIRK-GNM

Adapting the **SMIRK** 3D face reconstruction pipeline to support the **GNM** head model as a standalone alternative to **FLAME**, while keeping SMIRK's neural image-to-image translator (`SmirkGenerator`) frozen.

## Repository layout

```text
smirk-gnm/
├── src/smirk_gnm/        # Core modules (GNMEncoder, GNMRenderer, geometry, env)
├── scripts/              # Runnable entrypoints (Phase 1 fitting, smoke tests, error maps)
├── tests/                # Fast unit tests (no external datasets or GPU required)
├── configs/              # Environment path templates for Mac local & NFS GPU cluster
├── patches/              # Minimal patch against upstream SMIRK
├── docs/results/         # Curated milestone figures & small JSON summaries
└── outputs/              # Gitignored run outputs, meshes, checkpoints
```

External dependencies (`smirk`, `gnm`, `pytorch3d`, `SMIRK_em1.pt`, `gnm_head.npz`, datasets) stay **outside** this repository and are configured via `.env` (see `configs/`).

## Setup & tests

```bash
pip install -e .
cp configs/mac_local.env.example .env   # or configs/cluster_nfs.env.example on GPU cluster
python -m unittest discover -s tests -v
```

## Phase 1 — Standalone `hockey_mask` single-image verification (completed: `v0.1-phase1-hockey-mask`)

Verifies that GNM's native `hockey_mask` truncation produces FLAME-compatible shaded renders for the frozen `SmirkGenerator` (zero FLAME 2D silhouette clipping):

```bash
MPLCONFIGDIR=/tmp/smirk-mpl-debug python scripts/fit_single.py \
  --hockey-mask \
  --out outputs/phase1_hockey_mask

python scripts/make_diff_heatmap.py --run-dir outputs/phase1_hockey_mask
```

Curated Phase 1 results are saved in `docs/results/phase1_hockey_mask/`:
- Standalone silhouette IoU vs. FLAME `final_mask`: **96.2% – 96.9%**
- Frozen-translator face MAE vs. FLAME (`reconstruction_vs_flame_face_mae`): **0.0092 – 0.0133** (~1% RGB)

## Phase 2 — Direct `GNMEncoder` training (next)

Retrain only `GNMEncoder` (`src/smirk_gnm/gnm_encoder.py`) on GPU using `GNMRenderer` (`hockey_mask`) and the frozen `SmirkGenerator`. Run `scripts/server_probe.sh` and `scripts/train_synthetic_smoke.py` first on the cluster to validate CUDA + PyTorch3D.
