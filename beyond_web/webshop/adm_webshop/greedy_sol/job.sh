#!/usr/bin/env bash
# Reconstructed in 2026-12: the original job.sh was not exported from the experiment directory. The subcommands are
# the ones controller.py and worker.py call (gpu METHOD, callback METHOD JOB RESUMES) plus the stages they depend on.
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../shared" && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
export PYTHONUNBUFFERED=1
pair_dir="$ADM_ROOT/../webshop/adm_webshop/greedy_sol"
python="$ADM_STORAGE/webshop-env/bin/python"
case "$1" in
    prepare)   # CPU: freeze the 500 test tasks, verify weights and run the contract tests
        exec "$python" -u "$pair_dir/prepare.py"
        ;;
    deploy)    # one GPU: five deployment tasks per method; full runs reuse this job's partition
        "$python" -c 'import os, sys, time; sys.path.insert(0, sys.argv[1]); from paired import RUN, save
save(RUN/"deployment-submitted.json", {"job_id": os.environ["SLURM_JOB_ID"], "partition": os.environ["SLURM_JOB_PARTITION"], "at": time.time()})' "$pair_dir"
        exec "$python" -u "$pair_dir/job.py" gigpo --smoke
        ;;
    gate)      # CPU: replay the deployment episodes exactly, then launch both methods through controller.py
        exec "$python" -u "$pair_dir/gate.py"
        ;;
    gpu)       # one GPU: one method over the 500 test tasks (submitted by controller.py)
        export PAIR_METHOD="$2"
        exec "$python" -u "$pair_dir/job.py" gigpo
        ;;
    callback)  # CPU: aggregate, resume only an explicit exit 75 (submitted by controller.py)
        shift
        exec "$python" -u "$pair_dir/callback.py" "$@"
        ;;
    report)
        exec "$python" -u "$pair_dir/report.py"
        ;;
    *) exit 2 ;;
esac
