#!/usr/bin/env bash
#SBATCH --job-name=adm-webshop-index
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
HERE="${ADM_ROOT:+$ADM_ROOT/../webshop}"  # sbatch runs a spooled copy: set ADM_ROOT=<repo>/beyond_web/shared
HERE="${HERE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
ADM_CHECKOUT="${ADM_ROOT:-$HERE/../shared}"
source "$ADM_CHECKOUT/scripts/runtime.sh"
cd "$ADM_ROOT"
"$ADM_PYTHON" -u "$HERE/index_webshop.py"
"$ADM_PYTHON" -m pyserini.index.lucene \
    --collection JsonCollection --input "$ADM_STORAGE/data/webshop/resources" \
    --index "$ADM_STORAGE/data/webshop/indexes" \
    --generator DefaultLuceneDocumentGenerator --threads 4 \
    --storePositions --storeDocvectors --storeRaw
