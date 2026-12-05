# Server GPU Environments (`smirk-gnm` and `smirk-baseline`)

The server keeps two isolated environments so the adapted GNM pipeline runs end-to-end in one environment while preserving an untouched SMIRK + FLAME reference.

## 1. `smirk-gnm` (Primary Training, Fitting, and Inference)

Runs the entire adapted SMIRK + GNM pipeline (plus chumpy-free FLAME for Stage 1 teacher supervision and side-by-side comparisons). GNM's source requires Python >= 3.12.

- **Python**: `3.12`
- **PyTorch / TorchVision**: `torch 2.7.1+cu128`, `torchvision 0.22.1+cu128`
- **PyTorch3D**: `0.7.9` (built from source with CUDA)
- **SMIRK**: `https://github.com/georgeretsi/smirk.git` @ `c7de404c4389` (unmodified)
- **GNM**: `https://github.com/google/GNM.git` @ `846ab76b95d1` (PyTorch backend)
- **Core packages**: `timm`, `opencv-python`, `scipy`, `trimesh`, `scikit-image`, `mediapipe`
- **Expected assets**: `SMIRK_em1.pt`, `generic_model_numpy.pkl` (chumpy-free FLAME pickle for Python 3.12), `assets/face_landmarker.task`, `gnm_head.npz`

## 2. `smirk-baseline` (Untouched FLAME Reference)

Preserved read-only as a known-good upstream SMIRK + FLAME baseline for side-by-side comparison. Not required at runtime by the adapted GNM pipeline.

- **Python**: `3.9.23`
- **PyTorch / TorchVision**: `torch 2.0.1+cu117`, `torchvision 0.15.2`
- **PyTorch3D**: `0.7.4`
- **FLAME**: Original `assets/FLAME2020/generic_model.pkl` with `chumpy`
