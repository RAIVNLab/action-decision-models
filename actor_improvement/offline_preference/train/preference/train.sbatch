#!/bin/bash
#SBATCH --job-name=dpo-rpo
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=4:30:00
#SBATCH --output=logs/%x_%j.out
# Usage: CONFIG=train/preference/main-rpo.json sbatch train.sbatch   (add RESUME=1 to continue a run that paused at the time limit)
set -euo pipefail
: "${RELEASE_ROOT:?path to this repository}"
: "${CONFIG:?release config, e.g. train/preference/main-rpo.json}"
export JOINT_REPO=${JOINT_REPO:-$RELEASE_ROOT/../../web}   # the web/ OpenWebRL tree of this monorepo (slime, openwebrl, .env)
: "${ACTOR:?OpenWebRL-4B-SFT directory}"
: "${DATA:?directory holding the released pair subsets}"
: "${RUNS:?output root for training runs}"
: "${ENV_PREFIX:?python environment with torch, transformers, peft 0.18.1, sglang}"
: "${CUDA_HOME:?CUDA toolkit (the native tool-parser check imports sglang)}"
EXP=$RELEASE_ROOT/train/preference
mkdir -p $RUNS
CFG=$RUNS/$(basename $CONFIG)
# fill {ACTOR}/{DATA}/{RUNS} into a run-local copy of the config
python3 - "$RELEASE_ROOT/$CONFIG" "$CFG" "$ACTOR" "$DATA" "$RUNS" <<'PY'
import json, sys
src, dst, actor, data, runs = sys.argv[1:]
c = json.load(open(src))
fill = lambda v: v.replace('{ACTOR}', actor).replace('{DATA}', data).replace('{RUNS}', runs) if isinstance(v, str) else v
c = {k: fill(v) for k, v in c.items()}
text = json.dumps(c, indent=2) + '\n'
try:
    if open(dst).read() != text:
        sys.exit(f'{dst} exists with different contents')
except FileNotFoundError:
    open(dst, 'w').write(text)
PY
OUT=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['output'])" $CFG)
if [ -z "${RESUME:-}" ] && [ -e "$OUT/student" ]; then echo "$OUT/student exists; set RESUME=1 or use a fresh RUNS"; exit 1; fi
export HF_HUB_OFFLINE=1 SLIME_HF_VISION_ATTN_IMPL=sdpa WANDB_MODE=${WANDB_MODE:-offline}
export PYTHONPATH=$JOINT_REPO PATH=$ENV_PREFIX/bin:$CUDA_HOME/bin:$PATH
export TMPDIR=/tmp/job_${SLURM_JOB_ID}
mkdir -p $TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT
# checkpoint and exit 20 minutes before the time limit; resubmit with RESUME=1
END=$(squeue -h -j $SLURM_JOB_ID -o %e)
STOP=$(( $(date -d "$END" +%s) - 1200 ))
DATA_DIR=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['data'])" $CFG)
# rows reference screenshots relative to the data directory
cd "$DATA_DIR"
torchrun --nproc_per_node 2 --master_port $((20000 + SLURM_JOB_ID % 10000)) $EXP/train_dpo_rpo_ddp.py \
  --config $CFG --stop-unix $STOP ${RESUME:+--resume}
