#!/usr/bin/env bash
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
stage="$1"
mode="$2"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"
export APPTAINERENV_PYTHONPATH="$ADM_ROOT/artifacts/head-runtime/fla-core-0.5.2:$ADM_ROOT/vendor/LLaMA-Factory/src:$ADM_ROOT/../../web:$ADM_ROOT"
for key in HF_HOME XDG_CACHE_HOME TRITON_CACHE_DIR TILELANG_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH TORCH_EXTENSIONS_DIR MAX_JOBS TORCHINDUCTOR_COMPILE_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do
    export "APPTAINERENV_${key}=${!key}"
done
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TOKENIZERS_PARALLELISM=false
container=${ADM_CONTAINER}
python=${ADM_ASSETS}/train-env/bin/python
if [[ "$stage" == prepare ]]; then
    exec apptainer exec --cleanenv --bind "${ADM_APPTAINER_BIND}" "$container" "$python" -u adm_text_envs/adm_training/prepare.py "$mode"
fi
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
exec apptainer exec --nv --cleanenv --bind "${ADM_APPTAINER_BIND}" "$container" "$python" -u adm_text_envs/adm_training/train.py "$stage" "$mode" "${@:3}"
