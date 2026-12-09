#!/usr/bin/env bash
# Resources are explicit in the submitting command; successors are dependencies.
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$ADM_PYTHON" -u adm_text_envs/jobs/collection_workflow.py "$@"
