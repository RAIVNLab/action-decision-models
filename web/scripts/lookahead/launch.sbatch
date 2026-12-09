#!/usr/bin/env bash
# One lookahead collection job: one job master per allocation, 1 H200, 8 CPUs, 240 GiB (the original jobs' shape;
# fast1k ran 23 h, recollect 12 h). Add your account/partition at submission. The collector stops admitting new
# states 40 minutes before the allocation ends, so a short --time collects little.
# Usage (from web/): FAST1K_JOB=jobwg200 LOOKAHEAD_CAMPAIGN_ROOT=$OPENWEBRL_RUNTIME_ROOT/<campaign> \
#   sbatch --export=ALL scripts/lookahead/launch.sbatch
# The job master is $LOOKAHEAD_CAMPAIGN_ROOT/jobs/$FAST1K_JOB/master.json (written by a build_*.py script).
#SBATCH --job-name=adm-lookahead
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@240
set -euo pipefail
REPO=${OPENWEBRL_REPO:-$SLURM_SUBMIT_DIR}
cd "$REPO"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Compute-node http(s)_proxy without 127.0.0.1 in no_proxy broke the local actor server calls; use direct egress.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
: "${FAST1K_JOB:?set FAST1K_JOB}" "${LOOKAHEAD_CAMPAIGN_ROOT:?set LOOKAHEAD_CAMPAIGN_ROOT}"
export FAST1K_JOB LOOKAHEAD_CAMPAIGN_ROOT
source "$REPO/scripts/h200_env.sh"
F="$REPO/scripts/lookahead"
JOB_ROOT="$LOOKAHEAD_CAMPAIGN_ROOT/jobs/$FAST1K_JOB"
C="$JOB_ROOT/cache"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export TMPDIR="/tmp/owrl-fast1k-${SLURM_JOB_ID}"
export SGLANG_DG_CACHE_DIR="$C/deep_gemm" FLASHINFER_WORKSPACE_BASE="$C/flashinfer" CUDA_CACHE_PATH="$C/cuda"
export OPENWEBRL_CACHE_ROOT="$C" XDG_CONFIG_HOME="$C/config" XDG_CACHE_HOME="$C/xdg" XDG_STATE_HOME="$C/state" XDG_DATA_HOME="$C/data"
export HF_HOME="$C/huggingface" HF_HUB_CACHE="$OPENWEBRL_RUNTIME_ROOT/hf-cache/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE" TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$C/torch" PIP_CACHE_DIR="$C/pip" UV_CACHE_DIR="$C/uv" MPLCONFIGDIR="$C/matplotlib" NUMBA_CACHE_DIR="$C/numba"
export TORCHINDUCTOR_CACHE_DIR="$C/torchinductor" TRITON_CACHE_DIR="$C/triton" PYTHONPYCACHEPREFIX="$C/pycache"
mkdir -p "$TMPDIR" "$C" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$SGLANG_DG_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"
nvidia-smi --query-gpu=driver_version,name --format=csv,noheader || true
PY="$OPENWEBRL_RUNTIME_ROOT/venv/bin/python"
exec "$PY" -B "$F/no_home_exec.py" -- "$PY" -B "$F/collect.py" --job-root "$JOB_ROOT"
