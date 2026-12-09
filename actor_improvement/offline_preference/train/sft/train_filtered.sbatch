#!/bin/bash
#SBATCH --job-name=sft-tokenized
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=3:30:00
#SBATCH --output=logs/%x_%j.out
# Usage: DATA=<build_tokenized_filtered.sbatch output dir> OUT=<checkpoint dir> sbatch train_filtered.sbatch
set -euo pipefail
: "${RELEASE_ROOT:?path to this repository}"
: "${DATA:?directory with tokenized/ and tokenized_pass.json}"
: "${OUT:?output checkpoint directory}"
: "${ACTOR:?OpenWebRL-4B-SFT directory}"
: "${LLAMAFACTORY_REPO:?LlamaFactory checkout at 2322bf1 (unmodified)}"
: "${ENV_PREFIX:?LlamaFactory python environment}"
: "${CUDA_HOME:?CUDA toolkit for DeepSpeed}"
X=$RELEASE_ROOT/train/sft
ROW=filtered
mkdir -p logs "$(dirname "$OUT")"
YAML=$(dirname "$OUT")/$(basename "$OUT").yaml
LOG=logs/$ROW-sft_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}.train.log
python3 $X/render_yaml.py $X/$ROW-sft.yaml $YAML

# LlamaFactory resumes from the newest checkpoint-* in OUT
if [ -d "$OUT" ] && ! ls -d "$OUT"/checkpoint-* >/dev/null 2>&1 && [ -n "$(ls -A "$OUT")" ]; then
  mv "$OUT" "${OUT}.stale_${SLURM_JOB_ID}"; echo "moved checkpoint-less $OUT aside"
fi
ls -d "$OUT"/checkpoint-* 2>/dev/null && echo "will resume from the newest checkpoint above" || true

export HF_HUB_OFFLINE=1
export TMPDIR=/tmp/job_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR=$TMPDIR/triton HF_DATASETS_CACHE=$TMPDIR/hf_datasets
trap 'rm -rf "$TMPDIR"' EXIT
export PATH="$ENV_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / 8 ))
MASTER_PORT=$((29600 + SLURM_JOB_ID % 300))

# llamafactory_train.py = LlamaFactory's launcher plus Liger support for Qwen3-VL
PYTHONPATH=$LLAMAFACTORY_REPO/src${PYTHONPATH:+:$PYTHONPATH} \
torchrun --nnodes 1 --nproc_per_node 4 --master_addr 127.0.0.1 --master_port $MASTER_PORT \
  $X/llamafactory_train.py $YAML 2>&1 | tee "$LOG"

# restore the base model's processor files
python $X/post_process_llamafactory_ckpt.py --ckpt-path $OUT --original-model-path $ACTOR
