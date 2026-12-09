#!/usr/bin/env bash
# Source from an installed checkout. Only locations and infrastructure are set.
export ADM_ROOT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export ADM_ASSETS="${ADM_ASSETS:-$ADM_ROOT/.runtime}"
export ADM_ARTIFACTS="${ADM_ARTIFACTS:-$ADM_ROOT/artifacts}"
export ADM_MODELS="${ADM_MODELS:-$ADM_ASSETS/models}"
export ADM_QWEN35_MODEL="${ADM_QWEN35_MODEL:-$ADM_MODELS/Qwen3.5-4B}"
export ADM_CONTAINER="${ADM_CONTAINER:-$ADM_ASSETS/containers/vllm-0.28.0-cu129.sif}"
adm_repo="$(cd -- "$ADM_ROOT/../.." && pwd)"
export ADM_APPTAINER_BIND="${ADM_APPTAINER_BIND:-$adm_repo:$adm_repo,$ADM_ASSETS:$ADM_ASSETS,$ADM_MODELS:$ADM_MODELS}"
export ADM_SLURM_PARTITION="${ADM_SLURM_PARTITION:-}"
export ADM_STORAGE="${ADM_STORAGE:-$ADM_ASSETS}"
export ADM_PYTHON="${ADM_PYTHON:-$ADM_ASSETS/env/bin/python}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$ADM_ASSETS/data/alfworld}"
export HF_HOME="${HF_HOME:-$ADM_ASSETS/hf}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ADM_ASSETS/cache}"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton-home/cache"
export TILELANG_CACHE_DIR="$XDG_CACHE_HOME/tilelang-home/cache"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch-extensions"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="$MAX_JOBS"
export PYTHONPATH="$ADM_ROOT:$ADM_ROOT/../webshop:$ADM_ROOT/vendor/alfworld:$ADM_ROOT/vendor/WebShop${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$MAX_JOBS" OPENBLAS_NUM_THREADS="$MAX_JOBS" MKL_NUM_THREADS="$MAX_JOBS"
if [ -x "$ADM_ASSETS/tools/bin/java" ]; then
    export JAVA_HOME="$ADM_ASSETS/tools/lib/jvm"
    export PATH="$JAVA_HOME/bin:$PATH"
fi
# Apptainer --cleanenv must retain installation settings in child services.
for adm_var in ${!ADM_@}; do export "APPTAINERENV_${adm_var}=${!adm_var}"; done
mkdir -p "$ALFWORLD_DATA" "$HF_HOME" "$XDG_CACHE_HOME" "$ADM_STORAGE/runs" "$CUDA_CACHE_PATH" "$ADM_ROOT/reports"
