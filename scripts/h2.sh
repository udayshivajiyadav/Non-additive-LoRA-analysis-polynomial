#!/usr/bin/env bash
# Run a command inside the Hoffman2 container with the project venv active.
#
#   bash scripts/h2.sh python -m pytest tests -q
#   bash scripts/h2.sh python scripts/poly_report.py runs/...
#
# Hoffman2's OS (CentOS 7: glibc 2.17, gcc 4.8) cannot install the team's pinned stack, so
# everything Python runs in the stock PyTorch 2.11 / CUDA 12.6 image (Ubuntu 22.04, Python 3.12)
# that scripts/hoffman2_setup.sh pulled, with a venv on top. The GPU is passed through (--nv).
set -euo pipefail
SIF="${SIF:-$HOME/containers/pytorch-2.11.0-cuda12.6.sif}"
[[ -e "$SIF" ]] || [[ ! -d "${SIF%.sif}" ]] || SIF="${SIF%.sif}"   # sandbox directory (no mksquashfs)
VENV="${VENV:-$HOME/venvs/composecl-h2}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
if [[ -n "${APPTAINER_CONTAINER:-}${SINGULARITY_CONTAINER:-}" ]]; then  # already inside
  source "$VENV/bin/activate"
  exec "$@"
fi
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
