# Modern Local Environment (Mac / Latest Stack)

Optional environment for local development, sanity checks, and single-image diagnostics on macOS or newer Python/PyTorch/NumPy releases.

## Verified Stack

- **Platform**: macOS arm64 (CPU execution, `--device cpu`)
- **Python**: `3.14.7`
- **PyTorch / TorchVision**: `torch==2.12.0`, `torchvision==0.27.0`
- **PyTorch3D**: `git+https://github.com/facebookresearch/pytorch3d.git@8698dfb41d95aae8bba89445bb34cedc7c2538f6`
- **GNM**: `gnm-shape @ git+https://github.com/google/GNM.git@846ab76b95d1b374fe1aa4685135f4996d27778b#subdirectory=gnm/shape`
- **Core packages**:
  - `numpy==2.5.4`
  - `scipy==1.18.1`
  - `opencv-python==5.0.0.93`
  - `scikit-image==0.26.0`
  - `pillow==13.0.0`
  - `mediapipe==1.2.3`
  - `timm==1.0.31`
  - `trimesh==5.2.1`
  - `omegaconf==2.4.0`

## Upstream SMIRK Compatibility Patch

Apply `patches/smirk_working_tree.patch` to the local SMIRK checkout (`c7de404c4389`) when running on this stack. The patch:

- Removes deprecated NumPy 2 aliases (`np.bool`, `np.int`, `np.float`, etc.) in `src/FLAME/FLAME.py`.
- Replaces hardcoded `.cuda()` in `src/renderer/renderer.py` with `.to(vertices.device)` for CPU execution.
- Uses `assets/FLAME2020/generic_model_numpy.pkl` (chumpy-free pickle), `pretrained_models/SMIRK_em1.pt`, and `utils.image_utils.create_mask`.

## Notes

- On macOS PyTorch3D source builds, `import torch` must precede `pytorch3d._C`.
- `scripts/fit_single.py` and `src/smirk_gnm/env.py` automatically fall back to `pretrained_models/SMIRK_em1.pt`, `generic_model_numpy.pkl`, and `utils.image_utils.create_mask` when baseline paths are not present.
