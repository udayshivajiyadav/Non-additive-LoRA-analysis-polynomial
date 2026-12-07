#!/bin/bash
# One ComposeCL run (train + evaluate) on JHU's Skipjack class partition.
#
# From the course page "Using a GPU on Skipjack" (Oct 2026): Slurm, partition
# interactive_gpu, one A100 MIG 2g.20gb slice per job (~20 GB GPU memory and a
# share of the card's compute), jobs capped at 4 h (default 2 h). The page does
# NOT state: quotas, disk limits, internet from compute nodes, driver/CUDA, or
# how many slices a team may hold. Check those on the login node first.
#
# Login: ssh <JHED>@login.arch.jhu.edu (browser MFA; do heavy work only in a job).
#
# One-time setup (login node; paths and the env recipe are yours to fill):
#   git clone / copy this repo; bash scripts/bootstrap_upstream.sh
#   create a Python 3.11 env and install third_party/compose-cl/requirements.txt and
#   requirements-dev.txt (torch is a CUDA 13 wheel: check the driver, see the log below)
#   export HF_HOME=<a path with ~10 GB free>; prefetch Qwen/Qwen3-4B-Base with
#   huggingface_hub.snapshot_download, since compute-node internet is unstated
#
# Submit through the planner, which sets --time from its estimate (capped at 4 h):
#   python scripts/make_grid.py --tier smoke --platform skipjack --submit
#   ENV_ACTIVATE='source ~/venvs/composecl/bin/activate' python scripts/make_grid.py ...
# Host resources follow the cluster's defaults: 3 CPUs per GPU slice and at most 2000 MB per
# CPU (MaxMemPerCPU), so 3 CPUs = 6 GB. The cluster bills per CPU and per GB as well as per
# GPU slice, so do not over-request. Raise them (sbatch --cpus-per-task=.. --mem=..) only if
# a run is killed for host memory.
#
#SBATCH --job-name=composecl
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Activate the environment: ENV_ACTIVATE is a full command; otherwise a conda env.
set +u
if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  eval "${ENV_ACTIVATE}"
else
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-composecl}"
fi
set -u

export TOKENIZERS_PARALLELISM=false
# Fragmentation matters at 20 GB: let the allocator grow segments instead of fixed blocks.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"
export MODEL

echo "== job ${SLURM_JOB_ID} on $(hostname) =="
nvidia-smi -L   # expect a 'MIG 2g.20gb' device; do not override CUDA_VISIBLE_DEVICES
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
