#!/bin/bash
#SBATCH --job-name=rejudge --cpus-per-task=2 --mem=16G --time=12:00:00
# Requests no GPU. Judges deferred records with each benchmark's native judge under a per-day cap (default $100/day).
# Usage: sbatch scripts/eval/rejudge.sbatch <daily_usd> <ABSOLUTE plan dir: <root>/<condition>/<benchmark>> ...
# The judge key comes from JUDGE_API_KEY or OPENAI_API_KEY in the repo's .env (never printed). See ../../README.md.
REPO=${OPENWEBRL_REPO:-$SLURM_SUBMIT_DIR}
source $REPO/scripts/h200_env.sh
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO
cd $REPO
CAP=$1; shift
exec ${PYTHON:-$OPENWEBRL_RUNTIME_ROOT/venv/bin/python} $REPO/scripts/eval/web_eval_deferred_judge.py \
  rejudge --daily-usd $CAP --concurrency 4 --dirs "$@"
