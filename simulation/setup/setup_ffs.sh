#!/bin/bash
# Fast-FoundationStereo (NVIDIA) for sharper scans: the `ffs` conda env, the
# code, and its c-ffs weights. Optional: without it a scan's depth comes from
# OpenCV stereo (scan/render_views.py) and the 3D scan is rougher. Needs an
# NVIDIA GPU. About 7 GB.
#
#     bash setup/setup_ffs.sh
#
# The same versions as the env the project's scans were made with: Python
# 3.12, PyTorch 2.6.0 for CUDA 12.4, xformers 0.0.29.post3, the code at
# commit 476f424, and the c-ffs weights from huggingface.co/nvidia/
# c-fast-foundationstereo (checked by their SHA-256). The weights come under
# NVIDIA's Open Model Agreement -- read it before using them:
# https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/
#
# The code goes in ~/third_party/Fast-FoundationStereo, or wherever FFS_REPO
# says (then set FFS_REPO for the DELTA server too).
set -euo pipefail

SIM="$(cd "$(dirname "$0")/.." && pwd)"
eval "$(python3 "${SIM}/scan/where.py")"          # CONDA
REPO="${FFS_REPO:-${HOME}/third_party/Fast-FoundationStereo}"
COMMIT="476f424"
WEIGHTS_URL="https://huggingface.co/nvidia/c-fast-foundationstereo/resolve/main"
SHA="7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214"

CONDA_BIN="${CONDA}/bin/conda"
[ -x "${CONDA_BIN}" ] || CONDA_BIN="$(command -v conda || true)"
if [ -z "${CONDA_BIN}" ]; then
    echo "conda not found. Install Miniconda first (README section 3)." >&2
    exit 1
fi
if ! command -v nvidia-smi > /dev/null; then
    echo "No NVIDIA GPU found (nvidia-smi): FFS needs one. Scans work without it (OpenCV stereo)." >&2
    exit 1
fi

LOG="${SIM}/outputs/logs/setup_ffs.log"
mkdir -p "$(dirname "${LOG}")"
: > "${LOG}"
echo "log: ${LOG}"

echo "==> 1/4 the code (${REPO})"
if [ ! -d "${REPO}/.git" ]; then
    mkdir -p "$(dirname "${REPO}")"
    git clone -q https://github.com/NVlabs/Fast-FoundationStereo.git "${REPO}" >> "${LOG}" 2>&1
fi
git -C "${REPO}" fetch -q origin >> "${LOG}" 2>&1 || true
git -C "${REPO}" checkout -q "${COMMIT}" >> "${LOG}" 2>&1

echo "==> 2/4 the 'ffs' env (Python 3.12, PyTorch 2.6.0 for CUDA 12.4: ~3 GB to download)"
if [ ! -x "${CONDA}/envs/ffs/bin/python" ]; then
    "${CONDA_BIN}" create -y -q -n ffs python=3.12 >> "${LOG}" 2>&1
fi
P="${CONDA}/envs/ffs/bin/pip"
"${P}" install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 >> "${LOG}" 2>&1
"${P}" install -q xformers==0.0.29.post3 --index-url https://download.pytorch.org/whl/cu124 >> "${LOG}" 2>&1
"${P}" install -q -r "${REPO}/requirements.txt" >> "${LOG}" 2>&1

echo "==> 3/4 the c-ffs weights (70 MB, NVIDIA Open Model Agreement)"
mkdir -p "${REPO}/weights/c-ffs"
for f in cfg.yaml model_best_bp2_serialize.pth; do
    [ -s "${REPO}/weights/c-ffs/${f}" ] || curl -fsSL -o "${REPO}/weights/c-ffs/${f}" "${WEIGHTS_URL}/${f}"
done
echo "${SHA}  ${REPO}/weights/c-ffs/model_best_bp2_serialize.pth" | sha256sum -c --quiet - \
    || { echo "the weights file is not the expected one: delete ${REPO}/weights/c-ffs and run again" >&2; exit 1; }

echo "==> 4/4 a test: the model loads on the GPU"
cd "${SIM}/scan"
FFS_REPO="${REPO}" "${CONDA}/envs/ffs/bin/python" - << 'EOF'
import os, sys
from pathlib import Path
import torch
repo = Path(os.environ["FFS_REPO"])
sys.path.insert(0, str(repo))
from core.utils.utils import InputPadder  # noqa: F401  (the code imports)
model = torch.load(str(repo / "weights/c-ffs/model_best_bp2_serialize.pth"), map_location="cpu", weights_only=False)
model.cuda().eval()
print(f"FFS ready on {torch.cuda.get_device_name(0)}: new scans will use it")
EOF
