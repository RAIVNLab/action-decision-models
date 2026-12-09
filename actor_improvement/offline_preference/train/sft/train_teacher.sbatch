#!/bin/bash
#SBATCH --job-name=teacher-sft
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x_%j.out
# Usage: DATA=<teacher corpus dir with dataset_info.json> OUT=<checkpoint dir> sbatch train_teacher.sbatch
set -euo pipefail
: "${RELEASE_ROOT:?path to this repository}"
: "${DATA:?teacher SFT corpus directory (dataset_info.json, openwebrl_sft_llamafactory.jsonl, images/)}"
: "${OUT:?output checkpoint directory}"
: "${ACTOR:?OpenWebRL-4B-SFT directory}"
: "${LLAMAFACTORY_REPO:?LlamaFactory checkout}"
: "${ENV_PREFIX:?LlamaFactory python environment}"
: "${CUDA_HOME:?CUDA toolkit for DeepSpeed}"
X=$RELEASE_ROOT/train/sft
mkdir -p logs "$(dirname "$OUT")"
YAML=$(dirname "$OUT")/$(basename "$OUT").yaml
LOG=logs/teacher-sft_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}.train.log
python3 $X/render_yaml.py $X/teacher-sft.yaml $YAML

export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
export TMPDIR=/tmp/job_${SLURM_JOB_ID}
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
trap 'rm -rf "$TMPDIR" "$TRITON_CACHE_DIR"' EXIT
export PATH="$ENV_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export FORCE_TORCHRUN=1 NPROC_PER_NODE=4 MASTER_PORT=$((29600 + SLURM_JOB_ID % 300))

llamafactory-cli train $YAML 2>&1 | tee "$LOG"
python $X/post_process_llamafactory_ckpt.py --ckpt-path $OUT --original-model-path $ACTOR
