#!/bin/bash
# Offline actor improvement: DPO or RPO on the ADM preference pairs, submitted as a Slurm job.
#   bash actor_improvement/offline_preference/train.sh [rpo|dpo]
# Needs ENV_PREFIX (python env) and CUDA_HOME; ACTOR defaults to web/checkpoints/OpenWebRL-4B-SFT.
set -euo pipefail
cd "$(dirname "$0")"
METHOD=${1:-rpo}
export ACTOR=${ACTOR:-$(realpath ../../web/checkpoints/OpenWebRL-4B-SFT)} DATA=${DATA:-$PWD/data} RUNS=${RUNS:-runs}
export RELEASE_ROOT=$PWD JOINT_REPO=${JOINT_REPO:-$(realpath ../../web)}
: "${ENV_PREFIX:?python environment}" "${CUDA_HOME:?CUDA toolkit}"
[ -d "$DATA/selection_adm_pairs" ] || hf download davidan03/adm-offline-policy-improvement --repo-type dataset \
  --include "selection_adm_pairs/*" --local-dir "$DATA"
CONFIG=train/preference/main-$METHOD.json sbatch train/preference/train.sbatch
