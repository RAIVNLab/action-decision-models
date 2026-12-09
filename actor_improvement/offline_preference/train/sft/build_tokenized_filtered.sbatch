#!/bin/bash
#SBATCH --job-name=sft-tokenize
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#SBATCH --output=logs/%x_%j.out
# Usage: CORPUS_JSONL=<training.jsonl> DATA=<output dir> sbatch build_tokenized_filtered.sbatch
set -euo pipefail
: "${RELEASE_ROOT:?path to this repository}"
: "${CORPUS_JSONL:?collector training.jsonl of the corpus}"
: "${DATA:?output directory for her_reference.jsonl, tokenized/ and tokenized_pass.json}"
: "${ACTOR:?OpenWebRL-4B-SFT directory}"
OPENWEBRL_REPO=${OPENWEBRL_REPO:-$RELEASE_ROOT/../../web}  # slime, openwebrl; the collector's loader is ../../collect_adm_rollouts.py
: "${PANELS_ENV_PREFIX:?python environment of the OpenWebRL collector}"
: "${ENV_PREFIX:?LlamaFactory python environment}"
: "${LLAMAFACTORY_REPO:?LlamaFactory checkout}"
# absolute paths: the build runs from the corpus folder
for v in RELEASE_ROOT CORPUS_JSONL ACTOR OPENWEBRL_REPO PANELS_ENV_PREFIX ENV_PREFIX LLAMAFACTORY_REPO; do
  printf -v "$v" '%s' "$(realpath "${!v}")"
done
DATA=$(realpath -m "$DATA")
X=$RELEASE_ROOT/train/sft
ROW=filtered
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export TMPDIR=/tmp/job_${SLURM_JOB_ID}
mkdir -p "$TMPDIR" "$DATA"
trap 'rm -rf "$TMPDIR"' EXIT
OUT=$TMPDIR/unused python3 $X/render_yaml.py $X/$ROW-sft.yaml $DATA/$ROW-sft.yaml
# rows and captures refer to attempts/ and images/ relative to the corpus folder
cd "$(dirname "$CORPUS_JSONL")"
echo "stage A $(date)"
PYTHONPATH=$OPENWEBRL_REPO $PANELS_ENV_PREFIX/bin/python -u $X/collector_reference.py --openwebrl-repo $OPENWEBRL_REPO \
  --actor $ACTOR --data $CORPUS_JSONL --out $DATA/her_reference.jsonl
echo "stage B $(date)"
$ENV_PREFIX/bin/python -u $X/build_tokenized_filtered.py --corpus adm --data $CORPUS_JSONL \
  --her-reference $DATA/her_reference.jsonl --out-dir $DATA --yaml $DATA/$ROW-sft.yaml
test -s $DATA/tokenized_pass.json
echo "BUILD OK $ROW $(date)"
