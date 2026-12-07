#!/usr/bin/env bash
# One-time setup on UCLA Hoffman2's LOGIN node (it has internet). Safe to rerun.
#
#   cd ~/Non-additive-LoRA-analysis-polynomial && bash scripts/hoffman2_setup.sh
#
# Builds a Python 3.11 venv from requirements.lock.txt (the exact packages the team's runs
# use), pins the upstream ComposeCL checkout, and prefetches the model into HF_HOME so jobs
# fail fast instead of downloading. Writes $VENV/activate_h2, which slurm/run_hoffman2.sbatch
# sources (module + venv). Override the module with PY_MODULE=... if the default is missing
# (`module spider python` lists them).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"
VENV="${VENV:-$HOME/venvs/composecl}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || true
py_ok() { python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; }
# Hoffman2's python modules stop at 3.9, so the usual source is a conda env (activate it first):
#   module load anaconda3 && conda create -y -n py311 python=3.11 && conda activate py311
# A python3 already on PATH that is 3.11+ is used as is, with no module.
loaded=""
if ! py_ok; then
  for m in ${PY_MODULE:-} python/3.11.9 python/3.11; do
    if module load "$m" 2>/dev/null && py_ok; then loaded="$m"; break; fi
  done
fi
if ! py_ok; then
  cat >&2 <<'MSG'
Need Python 3.11+ (python3 here is too old and no 3.11 module was found). Make one with conda:
  module load anaconda3
  conda create -y -n py311 python=3.11
  conda activate py311
then rerun: bash scripts/hoffman2_setup.sh
MSG
  exit 1
fi
echo "using $(command -v python3) ($(python3 --version 2>&1))${loaded:+ from module $loaded}"
mkdir -p logs "$(dirname "$VENV")" "$HF_HOME"
[[ -d "$VENV" ]] || python3 -m venv "$VENV"
{
  echo "type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || true"
  [[ -n "$loaded" ]] && echo "module load $loaded"
  echo "source '$VENV/bin/activate'"
  echo "export HF_HOME='$HF_HOME'"
} > "$VENV/activate_h2"
source "$VENV/activate_h2"
python -m pip install --quiet --upgrade pip
# The lock pins torch 2.11's CUDA 13 wheels, which pip cannot install here. torch 2.6 and later
# need glibc 2.28; Hoffman2's nodes have glibc 2.17 (CentOS 7), where the newest torch is 2.5.1
# (transformers 5 is tested on torch 2.4+). So: torch 2.11.0 for CUDA 12.6 where glibc allows it,
# else torch 2.5.1 for CUDA 12.4 (both run on drivers >= 525). Then the rest of the lock without
# its CUDA/torch pins. Override with TORCH_VERSION=... TORCH_INDEX=...
glibc=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo 0.0)
if [[ "$(printf '%s\n2.28\n' "$glibc" | sort -V | head -1)" == "2.28" ]]; then
  TORCH_VERSION="${TORCH_VERSION:-2.11.0}"; TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
else
  TORCH_VERSION="${TORCH_VERSION:-2.5.1}"; TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
fi
echo "glibc $glibc: installing torch $TORCH_VERSION from $TORCH_INDEX"
python -m pip install --quiet "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"
grep -viE '^(cuda-|nvidia-|torch==|triton==)' requirements.lock.txt > "$VENV/requirements.h2.txt"
python -m pip install --quiet -r "$VENV/requirements.h2.txt" "torch==${TORCH_VERSION}"
bash scripts/bootstrap_upstream.sh
python - <<PY
import os, torch, transformers, peft
from huggingface_hub import snapshot_download
print('python', os.sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
path = snapshot_download("${MODEL}")
print('model cached at', path)
PY
du -sh "$HF_HOME" "$VENV" | sed 's/^/size: /'
echo "setup done (module: ${loaded:-none}). Next: python scripts/make_grid.py --tier poly_diag --scale tiny --platform hoffman2 --model qwen3-1.7b --submit"
