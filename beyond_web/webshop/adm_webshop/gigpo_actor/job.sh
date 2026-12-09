#!/usr/bin/env bash
# CPU job: verify the downloaded GiGPO weights (weights.py verify). The GPU launcher (launcher.py) is started by
# ../greedy_sol/job.sh and ../training/job.sh, not from here.
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../shared" && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
export PYTHONUNBUFFERED=1
actor_dir="$ADM_ROOT/../webshop/adm_webshop/gigpo_actor"
case "${1:-}" in
    verify) exec "$ADM_STORAGE/webshop-env/bin/python" -u "$actor_dir/weights.py" verify ;;
    *) echo "usage: job.sh verify" >&2; exit 2 ;;
esac
