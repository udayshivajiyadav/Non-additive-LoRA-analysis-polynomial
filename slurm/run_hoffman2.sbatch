#!/bin/bash
# One ComposeCL run (train + evaluate) on UCLA's Hoffman2 cluster (Slurm).
#
# From the Hoffman2 docs ("Computing on the Slurm cluster", Dec 2026): log in to
# hoffman2.oarc.ucla.edu; request GPUs with --gres=gpu:N and pick the card with -C <type>
# (`h2 gpus` lists the types); jobs are routed to campus / pi_shared automatically; campus
# jobs run up to 24 h. If you belong to more than one account, set it with
# `export SBATCH_ACCOUNT=pi_<PI user name>` before submitting.
#
# One-time setup on the login node: bash scripts/hoffman2_setup.sh
#
# Submit through the planner (it sets --time from its estimate):
#   python scripts/make_grid.py --tier poly_diag --scale tiny --platform hoffman2 --model qwen3-1.7b --submit
#
# A100 by default, so runs pool with the team's full-A100 lane once scripts/parity_check.py
# passes on one run. Another card: sbatch -C <type> ..., and keep its results apart.
#
#SBATCH --job-name=composecl
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Activate the environment: ENV_ACTIVATE is a full command; otherwise the setup script's venv.
set +u
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || true
if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  eval "${ENV_ACTIVATE}"
else
  # hoffman2_setup.sh writes this: the python module the venv was built with, then the venv
  source "${VENV:-$HOME/venvs/composecl}/activate_h2"
fi
set -u

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"
export MODEL

echo "== job ${SLURM_JOB_ID} on $(hostname) =="
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python - <<'EOF'
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f'GPU memory: {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free')
else:
    # A node with a broken GPU stack lets torch fall back to CPU silently: the run would
    # "succeed" about 15x slower and with different numerics. Refuse (exit 75 = no CUDA).
    import sys
    print('CUDA is not available; refusing to train on CPU.', file=sys.stderr)
    sys.exit(75)
EOF

# Fail fast (instead of hanging on a download) if the model was not prefetched.
python - <<'EOF'
import os, sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(os.environ["MODEL"], local_files_only=True)
except Exception as err:
    sys.exit(f"{os.environ['MODEL']} is not in HF_HOME={os.environ['HF_HOME']}: prefetch it first. ({err})")
EOF

OPERATOR="${OPERATOR:-additive}"
args=(--dataset "${DATASET:-symbol_qa}" --method "${METHOD:-vanilla}"
      --operator "${OPERATOR}" --rank "${RANK:-8}" --n-tasks "${N_TASKS:-10}"
      --placement "${PLACEMENT:-all}" --seed "${SEED:-41}" --lr "${LR:-5e-4}"
      --model "${MODEL}" --output-root "${OUTPUT_ROOT:-runs}")
if [[ "${OPERATOR}" == "sparse" ]]; then
  args+=(--group-size "${GROUP_SIZE:-2}" --top-k "${TOP_K:-1}")
  if [[ -n "${ROUTE_BALANCE:-}" ]]; then args+=(--route-balance "${ROUTE_BALANCE}"); fi
fi
if [[ "${OPERATOR:-}" == "polynomial" ]]; then
  if [[ -n "${POLY_LAMBDA:-}" ]]; then args+=(--poly-lambda "${POLY_LAMBDA}"); fi
  if [[ -n "${POLY_MODE:-}" ]]; then args+=(--poly-mode "${POLY_MODE}"); fi
fi
if [[ "${FINAL_ONLY:-0}" == "1" ]]; then
  args+=(--final-only)
fi
if [[ -n "${ITEMS_PER_TASK:-}" ]]; then
  args+=(--items-per-task "${ITEMS_PER_TASK}")
fi
if [[ -n "${TASK_OFFSET:-}" ]]; then
  args+=(--task-offset "${TASK_OFFSET}")
fi
if [[ "${PRUNE_CHECKPOINTS:-0}" == "1" ]]; then
  args+=(--prune-checkpoints)
fi
# Skipjack's home quota (94 GB) filled up with merged-LoRA models (3.3 GB each even pruned):
# drop them once a merged run is scored. Set DROP_MERGED_MODELS=0 to keep them.
if [[ "${DROP_MERGED_MODELS:-1}" == "1" ]]; then
  args+=(--drop-merged-models)
fi

echo "== python scripts/run_experiment.py ${args[*]} =="
python scripts/run_experiment.py "${args[@]}"

# Upstream logs peak GPU memory per task; show whether this run fit a 20 GB slice.
python scripts/peak_memory.py "${OUTPUT_ROOT:-runs}" --limit-mb 20000 --newest 2 || true
