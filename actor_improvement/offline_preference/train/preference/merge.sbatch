#!/bin/bash
#SBATCH --job-name=dpo-rpo-merge
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=34G
#SBATCH --time=0:40:00
#SBATCH --output=logs/%x_%j.out
# Usage: RUN_NAMES="main-rpo main-dpo" sbatch merge.sbatch   (merges each run's final update into <run>/evaluation/merged-endpoint)
set -euo pipefail
: "${RUN_NAMES:?space-separated run names under RUNS}"
: "${RUNS:?output root used for training}"
: "${RELEASE_ROOT:?path to actor_improvement/offline_preference/}"
: "${ENV_PREFIX:?python environment with peft 0.18.1}"
export HF_HUB_OFFLINE=1
for A in $RUN_NAMES; do
  ROOT=$RUNS/$A
  N=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['total_updates'])" $RUNS/$A.json)
  # merge the final LoRA update into OpenWebRL-4B-SFT
  $ENV_PREFIX/bin/python $RELEASE_ROOT/train/preference/merge_lora.py --run-root $ROOT \
    --checkpoint $ROOT/student/update-$(printf %06d $N) --output $ROOT/evaluation/merged-endpoint
done
