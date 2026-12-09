#!/bin/bash
# ADM-Decoder-4B: download its training data, then train a LoRA on the actor with LLaMA-Factory
# (settings in train_adm_decoder.yaml). Output: runs/adm-decoder. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ ! -d data/adm-decoder-train ]; then
  hf download zixianma/ADM-Web-Data --repo-type dataset --include "adm-training-data/adm-decoder-train.tar" --local-dir data
  tar xf data/adm-training-data/adm-decoder-train.tar -C data
fi
llamafactory-cli train web/scripts/train_adm_decoder.yaml
