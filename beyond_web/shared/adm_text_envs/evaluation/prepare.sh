#!/usr/bin/env bash
set -euo pipefail
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
folder=adm_text_envs/evaluation
"$ADM_PYTHON" -m compileall -q "$folder"
for file in "$folder"/*.sh; do bash -n "$file"; done
if [[ "${ADM_EVALUATION_SCOPE:-pilot}" == official ]]; then
    "$ADM_PYTHON" -u "$folder/export_manifest.py" alfworld_text
    "${ADM_ASSETS}/webshop-env/bin/python" -u "$folder/export_manifest.py" webshop
fi
exec "$ADM_PYTHON" -u "$folder/prepare.py"
