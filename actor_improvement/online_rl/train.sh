#!/bin/bash
# Online RL of the web actor, inside an allocation of 8 GPUs.
#   bash actor_improvement/online_rl/train.sh [adm|outcome_only] [extra train_adm_rl.py options, e.g. --resume <run>/runtime]
# adm: outcome reward plus the ADM action reward (needs OPENAI_API_KEY for the outcome judge); outcome_only: the control.
set -euo pipefail
cd "$(dirname "$0")/../.."
RECIPE=${1:-adm}; shift || true
if [ "$RECIPE" = outcome_only ]; then
  python actor_improvement/online_rl/train_adm_rl.py --recipe outcome_only --output runs/outcome --rollout-batch-size 56 "$@"
else
  python actor_improvement/online_rl/train_adm_rl.py --output runs/adm-rl \
    --actor web/checkpoints/OpenWebRL-4B-SFT --selector web/checkpoints/ADM-Decoder-4B "$@"
fi
