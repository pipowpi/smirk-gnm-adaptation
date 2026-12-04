# Baseline SMIRK Environment (Server GPU)

Primary environment for project training and inference. Runs against an unmodified upstream SMIRK checkout with its baseline dependency stack.

## Stack

- **Target role**: GPU training (`GNMEncoder`) and evaluation/inference
- **SMIRK**: `https://github.com/georgeretsi/smirk.git` @ `c7de404c4389` (unmodified, no patch)
- **GNM**: `gnm-shape @ git+https://github.com/google/GNM.git@846ab76b95d1b374fe1aa4685135f4996d27778b#subdirectory=gnm/shape`
- **Python / PyTorch / PyTorch3D**: Upstream SMIRK baseline `requirements.txt` and CUDA stack

## Expected Assets

- `trained_models/SMIRK_em1.pt`
- `assets/FLAME2020/generic_model.pkl`
- `assets/face_landmarker.task`
- `gnm_head.npz`

## Notes

- `scripts/fit_single.py` defaults to `--device cuda` when CUDA is available, loads `datasets.base_dataset.create_mask`, and resolves `trained_models/SMIRK_em1.pt` and `assets/FLAME2020/generic_model.pkl` automatically.
- `torch.load` automatically falls back when `weights_only=True` is not supported by older PyTorch versions.
