#!/bin/bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../shared" && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
export ADM_STORAGE="$ADM_ARTIFACTS/alfworld-gigpo"   # = RUN in alf_common.py
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=${SLURM_CPUS_PER_TASK:-1} -Xmx4g"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
# Disposable caches only; durable tokenized data/checkpoints live in RUN/runtime.
JOB_CACHE=$(mktemp -d /tmp/gigalf-${SLURM_JOB_ID:?}-XXXXXX)
trap 'rm -rf -- "$JOB_CACHE"' EXIT
export TMPDIR="$JOB_CACHE/tmp"
export HF_HOME="$JOB_CACHE/hf"
export HF_DATASETS_CACHE="$JOB_CACHE/datasets"
export XDG_CACHE_HOME="$JOB_CACHE/cache"
export TRITON_CACHE_DIR="$JOB_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOB_CACHE/inductor"
export TORCH_EXTENSIONS_DIR="$JOB_CACHE/extensions"
export CUDA_CACHE_PATH="$JOB_CACHE/cuda"
export TILELANG_CACHE_DIR="$JOB_CACHE/tilelang"
export APPTAINER_CACHEDIR="$JOB_CACHE/apptainer"
export APPTAINER_TMPDIR="$JOB_CACHE/apptainer-tmp"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
for key in TMPDIR HF_HOME HF_DATASETS_CACHE XDG_CACHE_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR CUDA_CACHE_PATH TILELANG_CACHE_DIR PYTHONDONTWRITEBYTECODE; do
    export "APPTAINERENV_${key}=${!key}"
done
TASK_DIR="$HERE"
if [[ "$1" == preflight ]]; then
    "$ADM_PYTHON" -u "$TASK_DIR/preflight.py"
elif [[ "$1" == initial ]]; then
    "$ADM_PYTHON" -u "$TASK_DIR/initial.py"
    "$ADM_PYTHON" -u "$TASK_DIR/control.py"
elif [[ "$1" == dispatch ]]; then
    "$ADM_PYTHON" -u "$TASK_DIR/control.py"
else
    "$ADM_PYTHON" -u "$TASK_DIR/run_stage.py" "$@"
fi
