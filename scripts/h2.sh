#!/usr/bin/env bash
# Run a command in the Hoffman2 Python environment that scripts/hoffman2_setup.sh made.
#
#   bash scripts/h2.sh python -m pytest tests -q
#   bash scripts/h2.sh python scripts/poly_report.py runs/...
#
# Two kinds, recorded by setup in ~/.composecl_h2_mode:
#   container: the stock PyTorch 2.11 / CUDA 12.6 image (Ubuntu 22.04, Python 3.12) through
#              Apptainer, with a venv on top; the GPU is passed through (--nv).
#   native:    a plain venv (torch 2.11 for CUDA 12.6 from PyTorch's index), for nodes with a
#              new enough OS (glibc >= 2.28) where Apptainer cannot run (user namespaces off).
set -euo pipefail
# Login nodes cap memory and threads per user; OpenBLAS sizes its buffers by core count and
# fails there ("Memory allocation still failed"). One thread outside Slurm jobs.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
         MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
fi
if [[ -n "${H2_ACTIVE:-}" ]]; then exec "$@"; fi      # already in the environment
export H2_ACTIVE=1
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODE="${H2_MODE:-$(cat "$HOME/.composecl_h2_mode" 2>/dev/null || echo container)}"
if [[ "$MODE" == native ]]; then
  source "${VENV_NATIVE:-$HOME/venvs/composecl-native}/bin/activate"
  exec "$@"
fi
SIF="${SIF:-$HOME/containers/pytorch-2.11.0-cuda12.6.sif}"
[[ -e "$SIF" ]] || [[ ! -d "${SIF%.sif}" ]] || SIF="${SIF%.sif}"   # sandbox directory (no mksquashfs)
VENV="${VENV:-$HOME/venvs/composecl-h2}"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh 2>/dev/null || true
command -v apptainer >/dev/null || module load apptainer 2>/dev/null || true
# a module that "is loaded" but whose PATH entry was dropped (e.g. by a venv deactivate): reload it
command -v apptainer >/dev/null || { module unload apptainer 2>/dev/null; module load apptainer 2>/dev/null; } || true
APPTAINER="$(command -v apptainer || command -v singularity || true)"
[[ -n "$APPTAINER" ]] || { echo "apptainer not found: try 'module avail apptainer'" >&2; exit 1; }
[[ -e "$SIF" ]] || { echo "$SIF missing: run bash scripts/hoffman2_setup.sh first" >&2; exit 1; }
binds=()
for d in /u/scratch /work "${SCRATCH:-}"; do [[ -n "$d" && -d "$d" ]] && binds+=(--bind "$d"); done
nv=()
command -v nvidia-smi >/dev/null 2>&1 && nv=(--nv)   # GPU nodes only; the login node has none
export TMPDIR=/tmp PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip-h2}"
exec "$APPTAINER" exec "${nv[@]}" "${binds[@]}" "$SIF" \
  bash -c 'source "$0/bin/activate" && exec "$@"' "$VENV" "$@"
