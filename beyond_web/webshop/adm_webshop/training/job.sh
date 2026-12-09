#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ADM_CHECKOUT="${ADM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../shared" && pwd)}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
exec "$ADM_STORAGE/webshop-env/bin/python" -u "$HERE/pipeline.py" "$@"
