#!/usr/bin/env bash
# One-time setup on UCLA Hoffman2. Run it on the Slurm cluster's login node
# (ssh <user>@hoffman2.oarc.ucla.edu), which has internet. Safe to rerun: finished steps are skipped.
#
#   cd ~/Non-additive-LoRA-analysis-polynomial && bash scripts/hoffman2_setup.sh
#
# Makes the Python environment that scripts/h2.sh and slurm/run_hoffman2.sbatch use, of one of two
# kinds (H2_MODE=container|native forces one; default auto):
#   container: the stock PyTorch image (torch 2.11.0, CUDA 12.6, Ubuntu 22.04, Python 3.12) via
#              Apptainer with a venv on top. Works on any OS, needs user namespaces enabled.
#   native:    a venv from a Python >= 3.11 (e.g. a conda env) with torch 2.11.0 for CUDA 12.6
#              from PyTorch's index. Needs glibc >= 2.28 (the old CentOS 7 cluster has 2.17).
# auto: use the container if Apptainer can run it here, else native.
# Both: the lock minus torch and its CUDA packages (cuda-*, nvidia-*, triton), torch pinned to
# 2.11.0 (the team's version); then the upstream ComposeCL pin and the model download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"
IMAGE="${IMAGE:-docker://pytorch/pytorch:2.11.0-cuda12.6-cudnn9-runtime}"
SIF="${SIF:-$HOME/containers/pytorch-2.11.0-cuda12.6.sif}"
[[ -e "$SIF" ]] || [[ ! -d "${SIF%.sif}" ]] || SIF="${SIF%.sif}"   # an earlier sandbox build
export VENV="${VENV:-$HOME/venvs/composecl-h2}"
VENV_NATIVE="${VENV_NATIVE:-$HOME/venvs/composecl-native}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODE="${H2_MODE:-auto}"
# Login nodes cap memory and threads per user; OpenBLAS sizes its buffers by core count and
# fails there ("Memory allocation still failed"). One thread outside Slurm jobs.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
         MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
fi
mkdir -p logs "$(dirname "$SIF")" "$(dirname "$VENV")" "$HF_HOME"
grep -viE '^(cuda-|nvidia-|torch==|triton==)' requirements.lock.txt > logs/requirements.h2.txt
echo "torch==2.11.0" > logs/torch-constraint.txt

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh 2>/dev/null || true
command -v apptainer >/dev/null || module load apptainer 2>/dev/null || true
command -v apptainer >/dev/null || { module unload apptainer 2>/dev/null; module load apptainer 2>/dev/null; } || true
APPTAINER="$(command -v apptainer || command -v singularity || true)"

if [[ "$MODE" != native && -n "$APPTAINER" ]]; then
  if [[ -e "$SIF" ]]; then
    echo "container image already there: $SIF (not rebuilt)"
  else
    export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SCRATCH:-$HOME}/.apptainer-cache}"
    export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${SCRATCH:-/tmp}}"
    mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
    if command -v mksquashfs >/dev/null; then
      echo "pulling $IMAGE -> $SIF (several minutes)"
      "$APPTAINER" pull "$SIF" "$IMAGE"
    else
      # no mksquashfs: unpack the image as a plain directory ("sandbox"), ~10 GB of files
      SIF="${SIF%.sif}"
      echo "mksquashfs not found: unpacking $IMAGE into the directory $SIF (10-20 min)"
      "$APPTAINER" build --fix-perms --sandbox "$SIF" "$IMAGE"
    fi
  fi
  if "$APPTAINER" exec "$SIF" true 2>/dev/null; then
    MODE=container
  elif [[ "$MODE" == container ]]; then
    "$APPTAINER" exec "$SIF" true; exit 1          # show Apptainer's own error
  else
    echo "Apptainer cannot run containers on this node (user namespaces are off); trying native."
  fi
fi

if [[ "$MODE" == container ]]; then
  export SIF
  "$APPTAINER" exec "$SIF" bash -c '
    set -e
    # The image has no ensurepip, so the venv is made without pip; it uses the image'"'"'s pip
    # (system site-packages), or get-pip.py if that is missing. Safe over a half-made venv.
    [[ -f "$VENV/bin/activate" ]] || python -m venv --clear --without-pip --system-site-packages "$VENV"
    source "$VENV/bin/activate"
    export TMPDIR=/tmp PIP_CACHE_DIR="$HOME/.cache/pip-h2"
    if ! python -m pip --version >/dev/null 2>&1; then
      python -c "import urllib.request; urllib.request.urlretrieve(\"https://bootstrap.pypa.io/get-pip.py\", \"/tmp/get-pip.py\")"
      python /tmp/get-pip.py --quiet
    fi
    python -m pip install --quiet -r logs/requirements.h2.txt -c logs/torch-constraint.txt
  '
else
  glibc=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || true)
  if [[ "$(printf '%s\n2.28\n' "${glibc:-0.0}" | sort -V | head -1)" != "2.28" ]]; then
    echo "glibc ${glibc:-unknown} is too old for torch 2.11 and the container cannot run here." >&2
    echo "Run this on the Slurm cluster: ssh <user>@hoffman2.oarc.ucla.edu" >&2
    exit 1
  fi
  PY=""
  for c in "${PYTHON:-}" "$HOME/.conda/envs/poly/bin/python" python3.12 python3.11 python3; do
    if [[ -n "$c" ]] && command -v "$c" >/dev/null 2>&1 \
       && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY="$(command -v "$c")"; break
    fi
  done
  [[ -n "$PY" ]] || { echo "Need Python 3.11+: module load anaconda3; conda create -y -n poly python=3.11; then rerun." >&2; exit 1; }
  echo "native setup with $PY ($("$PY" --version 2>&1)), glibc $glibc"
  [[ -x "$VENV_NATIVE/bin/python" ]] || "$PY" -m venv "$VENV_NATIVE"
  source "$VENV_NATIVE/bin/activate"
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet "torch==2.11.0" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
  python -m pip install --quiet -r logs/requirements.h2.txt -c logs/torch-constraint.txt
  deactivate
  MODE=native
fi
echo "$MODE" > "$HOME/.composecl_h2_mode"

bash scripts/bootstrap_upstream.sh
H2_MODE="$MODE" bash scripts/h2.sh python - <<PY
import sys, torch, transformers, peft, numpy
from huggingface_hub import snapshot_download
print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__,
      '| peft', peft.__version__, '| numpy', numpy.__version__)
print('model cached at', snapshot_download("${MODEL}"))
PY
echo "setup done ($MODE environment). Check: bash scripts/h2.sh python -m pytest tests -q"
