#!/bin/bash
# The `splat` conda env: what turns a scan's pictures into its 3D scan
# (Gaussian splatting, scan/splat_train.py). Needs an NVIDIA GPU.
#
#     bash setup/setup_splat.sh
#
# Python 3.10, PyTorch 2.4.1 for CUDA 12.4 (download.pytorch.org, ~2.5 GB),
# the prebuilt gsplat 1.5.3 wheel for that PyTorch (docs.gsplat.studio), and
# small helpers from PyPI. Nothing else is touched. About 5.5 GB.
set -euo pipefail

SIM="$(cd "$(dirname "$0")/.." && pwd)"
eval "$(python3 "${SIM}/scan/where.py")"          # CONDA
CONDA_BIN="${CONDA}/bin/conda"
[ -x "${CONDA_BIN}" ] || CONDA_BIN="$(command -v conda || true)"
if [ -z "${CONDA_BIN}" ]; then
    echo "conda not found. Install Miniconda first (README section 3)." >&2
    exit 1
fi
if [ -x "${CONDA}/envs/splat/bin/python" ]; then
    echo "The 'splat' env is there already. To rebuild it:" >&2
    echo "    conda env remove -n splat -y && bash $0" >&2
    exit 1
fi

LOG="${SIM}/outputs/logs/setup_splat.log"
mkdir -p "$(dirname "${LOG}")"
: > "${LOG}"
echo "==> Creating the 'splat' env (log: ${LOG})"
"${CONDA_BIN}" create -y -q -n splat python=3.10 >> "${LOG}" 2>&1
P="${CONDA}/envs/splat/bin/pip"
echo "==> PyTorch for CUDA 12.4 (~2.5 GB)"
"${P}" install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124 >> "${LOG}" 2>&1
echo "==> helpers"
"${P}" install -q "numpy<2" opencv-python-headless plyfile scipy imageio jaxtyping rich ninja typing_extensions >> "${LOG}" 2>&1
echo "==> gsplat"
"${P}" install -q --no-deps gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 >> "${LOG}" 2>&1
"${CONDA}/envs/splat/bin/python" -c "import torch, gsplat; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| gsplat', gsplat.__version__)"
