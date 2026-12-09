#!/usr/bin/env bash
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
export PYTHONUNBUFFERED=1
exec "$ADM_PYTHON" -u adm_text_envs/evaluation/gpu_job.py "$@"
