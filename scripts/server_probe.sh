#!/usr/bin/env bash
# Read-only inventory: no installations and no GPU computations.
set -u
echo 'HOST AND STORAGE'
hostname
df -h /data/add_disk0/gkanugula
echo 'GPU ALLOCATION'
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
echo 'COMPILERS'
command -v nvcc || true
for compiler in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc /opt/cuda/bin/nvcc; do
  if [ -x "$compiler" ]; then "$compiler" --version; fi
done
gcc --version | head -n 1
echo 'MODULES'
if type module >/dev/null 2>&1; then module avail 2>&1; fi
echo 'ENVIRONMENTS'
MAMBA_ROOT_PREFIX=/data/add_disk0/gkanugula/smirk_project/micromamba \
 "$HOME/.local/smirk-tools/bin/micromamba" env list
echo 'BASELINE PACKAGES'
python -m pip show torch torchvision pytorch3d jax jaxlib 2>&1
