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
python -m pip install --quiet -r requirements.lock.txt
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
