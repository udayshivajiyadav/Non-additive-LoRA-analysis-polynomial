#!/bin/bash
# One ComposeCL run (train + evaluate) on the JHU CLSP Slurm grid.
#
# Verified on the grid (login2): Slurm (sbatch/squeue), partition gpu-a100,
# account a100acct (30-job limit). GPU model/VRAM are not visible to Slurm;
# this script prints them at job start.
#
# One-time setup (login node):
#   bash scripts/bootstrap_upstream.sh
#   conda create -n composecl -c conda-forge --override-channels python=3.11
#   conda activate composecl
#   pip install -r third_party/compose-cl/requirements.txt -r requirements-dev.txt
#   # Compute-node internet is unverified: pre-download the model on the login node.
#   export HF_HOME=$HOME/hf_cache
#   python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-4B-Base')"
#
# Submit (settings come from the environment; defaults shown below):
#   mkdir -p logs        # --output below needs this directory to exist at submit time
#   DATASET=symbol_qa METHOD=si_sd_replay OPERATOR=sparse RANK=8 GROUP_SIZE=2 TOP_K=1 \
#     N_TASKS=2 sbatch slurm/run_operator.sbatch
#   sbatch --time=08:00:00 slurm/run_operator.sbatch    # override limits at submit time
#
#SBATCH --job-name=composecl
#SBATCH --partition=gpu-a100
#SBATCH --account=a100acct
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# conda's activate scripts reference unset variables, so relax -u around them.
set +u
source "${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-composecl}"
set -u

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"
export MODEL

echo "== job ${SLURM_JOB_ID} on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

# Refuse to train on CPU. On a node with a broken GPU stack (e.g. CUDA error 802 on one
# CLSP node) torch silently falls back to CPU: the job "succeeds" about 15x slower and
# with different numerics than the GPU runs it is compared against.
if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "CUDA is not available on $(hostname); refusing to train on CPU." >&2
  echo "Resubmit with --exclude=$(hostname) and report the node to the cluster admins." >&2
  exit 75
fi

# Fail fast (instead of hanging on a download) if the model was not prefetched.
python - <<'EOF'
import os, sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(os.environ["MODEL"], local_files_only=True)
except Exception as err:
    sys.exit(f"{os.environ['MODEL']} is not in HF_HOME={os.environ['HF_HOME']}: "
             f"prefetch it on the login node first. ({err})")
EOF

# GPU memory/utilisation every 30 s (peak memory is a reported metric).
mkdir -p logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 \
  > "logs/gpu_${SLURM_JOB_ID}.csv" &
SAMPLER=$!
trap 'kill "${SAMPLER}" 2>/dev/null || true' EXIT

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

echo "== python scripts/run_experiment.py ${args[*]} =="
python scripts/run_experiment.py "${args[@]}"
