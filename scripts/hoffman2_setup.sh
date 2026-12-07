#!/usr/bin/env bash
# One-time setup on UCLA Hoffman2 (login node, which has internet). Safe to rerun.
#
#   cd ~/Non-additive-LoRA-analysis-polynomial && bash scripts/hoffman2_setup.sh
#
# Hoffman2's OS is CentOS 7 (glibc 2.17, gcc 4.8.5): the team's pinned stack (torch 2.11,
# numpy 2.4, transformers 5.6) has no wheels for it and cannot be built there. So the whole
# Python side runs in the stock PyTorch image (torch 2.11.0, CUDA 12.6, Ubuntu 22.04,
# Python 3.12) through Apptainer, with a venv on top holding the rest of requirements.lock.txt.
# Same torch version as the team's runs. No conda or python module is needed.
#
# Steps: pull the image (~4 GB, once), make the venv, install the lock minus torch and its CUDA
# packages (the image has them), pin the upstream ComposeCL code, download the model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"
IMAGE="${IMAGE:-docker://pytorch/pytorch:2.11.0-cuda12.6-cudnn9-runtime}"
SIF="${SIF:-$HOME/containers/pytorch-2.11.0-cuda12.6.sif}"
[[ -e "$SIF" ]] || [[ ! -d "${SIF%.sif}" ]] || SIF="${SIF%.sif}"   # an earlier sandbox build
export VENV="${VENV:-$HOME/venvs/composecl-h2}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
mkdir -p logs "$(dirname "$SIF")" "$(dirname "$VENV")" "$HF_HOME"

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh 2>/dev/null || true
command -v apptainer >/dev/null || module load apptainer 2>/dev/null || true
# a module that "is loaded" but whose PATH entry was dropped (e.g. by a venv deactivate): reload it
command -v apptainer >/dev/null || { module unload apptainer 2>/dev/null; module load apptainer 2>/dev/null; } || true
APPTAINER="$(command -v apptainer || command -v singularity || true)"
[[ -n "$APPTAINER" ]] || { echo "apptainer not found: run 'module avail apptainer' and load it" >&2; exit 1; }

if [[ ! -e "$SIF" ]]; then
  # build in scratch: the layer cache is large and temporary
  export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SCRATCH:-$HOME}/.apptainer-cache}"
  export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SCRATCH:-/tmp}}"
  mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
  if command -v mksquashfs >/dev/null; then
    echo "pulling $IMAGE -> $SIF (several minutes)"
    "$APPTAINER" pull "$SIF" "$IMAGE"
  else
    # No mksquashfs here (Hoffman2's login node): unpack the image as a plain directory
    # ("sandbox") instead of a .sif file. Same contents, ~10 GB of files instead of 4 GB.
    SIF="${SIF%.sif}"
    echo "mksquashfs not found: unpacking $IMAGE into the directory $SIF (10-20 min)"
    "$APPTAINER" build --fix-perms --sandbox "$SIF" "$IMAGE"
  fi
fi
export SIF
grep -viE '^(cuda-|nvidia-|torch==|triton==)' requirements.lock.txt > logs/requirements.h2.txt
"$APPTAINER" exec "$SIF" bash -c '
  set -e
  [[ -x "$VENV/bin/python" ]] || python -m venv --system-site-packages "$VENV"
  source "$VENV/bin/activate"
  export TMPDIR=/tmp PIP_CACHE_DIR="$HOME/.cache/pip-h2"
  python -m pip install --quiet --upgrade pip
  # torch comes from the image; the constraint keeps pip from replacing it
  echo "torch==2.11.0" > /tmp/torch-constraint.txt
  python -m pip install --quiet -r logs/requirements.h2.txt -c /tmp/torch-constraint.txt
'
bash scripts/bootstrap_upstream.sh
bash scripts/h2.sh python - <<PY
import os, sys, torch, transformers, peft, numpy
from huggingface_hub import snapshot_download
print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__,
      '| peft', peft.__version__, '| numpy', numpy.__version__)
print('model cached at', snapshot_download("${MODEL}"))
PY
du -sh "$SIF" "$VENV" "$HF_HOME" 2>/dev/null | sed 's/^/size: /'
echo "setup done. Check: bash scripts/h2.sh python -m pytest tests -q"
