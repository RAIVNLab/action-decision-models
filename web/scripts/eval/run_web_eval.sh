#!/usr/bin/env bash
# Live evaluation on WebVoyager, Online-Mind2Web and DeepShop: one GPU job per benchmark, judged afterwards.
#   run_web_eval.sh ROOT CONDITION          prepare the plans and submit the jobs (rollouts; judging deferred)
#   run_web_eval.sh judge ROOT CONDITION    judge the finished rollouts (CPU job per benchmark, $JUDGE_USD/day cap)
#   run_web_eval.sh prepare|submit ROOT CONDITION   one of the two steps only
#   GPUS=0,1 run_web_eval.sh local ROOT CONDITION   no Slurm: roll out on this machine's GPUs (one benchmark per GPU at a
#                                                   time; judging deferred as above), logs in ROOT/<benchmark>/local.log
# CONDITION: sft1 (actor alone) | adm5 (ADM-Decoder-4B) | adm5:<decoder dir> | head5:<head.pt> | head5x:<head.pt>
# Missing models are downloaded to $ADM_CHECKPOINT_ROOT (default web/checkpoints). Use a separate ROOT per repeated run.
# Env (optional): ACCOUNT, PARTITION, QOS (Slurm), BENCHMARKS (default all three), QOS, EXCLUDE, DEPENDENCY, JUDGE_USD (100),
#   N (tasks per benchmark; default the full benchmark), TASK_SOURCE (a task file in the benchmark's format instead of the
#   pinned one, e.g. an offline smoke-test site; use with one benchmark), GPUS (local mode, default 0).
set -euo pipefail
case "${1:-}" in prepare|submit|judge|local) MODE=$1; shift ;; *) MODE=run ;; esac
ROOT=${1:?usage: run_web_eval.sh [prepare|submit|judge|local] ROOT CONDITION}; C=${2:?usage: run_web_eval.sh [prepare|submit|judge|local] ROOT CONDITION}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-${OPENWEBRL_RUNTIME_ROOT:-$REPO/runtime}/venv/bin/python}
CK=${ADM_CHECKPOINT_ROOT:-$REPO/checkpoints}
mkdir -p "$ROOT"; ROOT=$(cd "$ROOT" && pwd)
# Copy launch-<benchmark>.sbatch (written by web_eval_jobs.py launch-script) to
# launch-<benchmark>-defer.sbatch, which runs web_eval_deferred_judge.py exec (roll out now, judge later); print its path.
defer() {
  local S=$1/launch-$2.sbatch O=$1/launch-$2-defer.sbatch
  grep -q 'scripts/web_eval_jobs.py execute' "$S" || return 1
  sed "s#[^ ]*scripts/web_eval_jobs.py execute#$REPO/scripts/eval/web_eval_deferred_judge.py exec#; s#--job-name=xbench-#--job-name=xdefer-#" "$S" > "$O"
  grep -q 'web_eval_deferred_judge.py exec' "$O" || return 1
  echo "$O"
}
download() {   # repo_id revision dir
  [ -f "$3/config.json" ] || "$PY" -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' "$1" "$2" "$3"
}
NTASKS=${N:-}; unset N; LOCAL=(); declare -A N=([online_mind2web]=300 [webvoyager]=595 [deepshop]=150) T=([online_mind2web]=03:30:00 [webvoyager]=05:00:00 [deepshop]=02:30:00)
cd $REPO
if [ "$MODE" != judge ]; then
  download OpenWebRL/OpenWebRL-4B-SFT 15e777db2ddba2e0e82080ebccd3ad8d215b7f0a "$CK/OpenWebRL-4B-SFT"
  if [[ "$C" =~ ^(adm|arm)([2-5])$ ]]; then C="adm${BASH_REMATCH[2]}:$CK/ADM-Decoder-4B"; download zixianma/ADM-Decoder-4B main "$CK/ADM-Decoder-4B"; fi
  # An ADM decoder condition needs the decoder's sglang copy (DIR-sglang) next to it; build it once if missing.
  if [[ "$C" =~ ^(adm|arm)[2-5]:(.+)$ ]]; then
    D=$(readlink -f "${BASH_REMATCH[2]%/}")   # as parse_condition resolves it (symlinked checkpoints)
    [ -f "$D-sglang/config.json" ] || $PY scripts/serve_adm_decoder_sglang.py assemble --selection "$D" --out "$D-sglang"
  fi
fi
for B in ${BENCHMARKS:-webvoyager online_mind2web deepshop}; do
  if [ "$MODE" = prepare ] || [ "$MODE" = run ] || [ "$MODE" = local ]; then
    OMP_NUM_THREADS=1 $PY scripts/web_eval_jobs.py prepare --root $ROOT/$B --condition $C --benchmarks $B --n ${NTASKS:-${N[$B]}} \
        --seed 20261018 --temperature 1.0 --top-p 0.9 ${TASK_SOURCE:+--task-source "$TASK_SOURCE"}
  fi
  if [ "$MODE" = local ]; then
    out=$(OMP_NUM_THREADS=1 $PY scripts/web_eval_jobs.py launch-script --root $ROOT/$B --condition $C --benchmarks $B --time ${T[$B]})
    script=$(echo "$out" | $PY -c "import json,sys; print(json.load(sys.stdin)['submit'].split()[1])")
    LOCAL+=("$(defer $(dirname $script) $B) $B")
  fi
  if [ "$MODE" = submit ] || [ "$MODE" = run ]; then
    out=$(OMP_NUM_THREADS=1 $PY scripts/web_eval_jobs.py launch-script --root $ROOT/$B --condition $C --benchmarks $B --time ${T[$B]} ${ACCOUNT:+--account "$ACCOUNT"} ${PARTITION:+--partition "$PARTITION"})
    script=$(echo "$out" | $PY -c "import json,sys; print(json.load(sys.stdin)['submit'].split()[1])")
    script=$(defer $(dirname $script) $B)
    j=$(sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} ${QOS:+--qos=$QOS} ${EXCLUDE:+--exclude=$EXCLUDE} ${DEPENDENCY:+--dependency=$DEPENDENCY} $script)
    echo "$(date -Is) $B $C -> $(dirname $script) job $j"
  fi
  if [ "$MODE" = judge ]; then
    for plan in "$ROOT/$B"/*/"$B"/plan.json; do
      j=$(sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} scripts/eval/rejudge.sbatch ${JUDGE_USD:-100} "$(dirname "$plan")")
      echo "$(date -Is) judge $(dirname "$plan") job $j"
    done
  fi
done
if [ "$MODE" = local ]; then   # one lane per GPU; each lane runs its benchmarks one after another
  IFS=, read -ra G <<< "${GPUS:-0}"
  for i in "${!G[@]}"; do
    (for k in "${!LOCAL[@]}"; do
       [ $((k % ${#G[@]})) -eq $i ] || continue
       read -r script B <<< "${LOCAL[$k]}"
       echo "$(date -Is) $B $C on GPU ${G[$i]} -> $(dirname $script)/local.log"
       # numeric: execute derives its port-block lease from int(SLURM_JOB_ID)
       SLURM_JOB_ID=$(date +%s%N) CUDA_VISIBLE_DEVICES=${G[$i]} bash "$script" > "$(dirname $script)/local.log" 2>&1 \
         || { rc=$?; echo "$(date -Is) $B exited with $rc (see $(dirname $script)/local.log)"; }
     done) &
  done
  wait
fi
