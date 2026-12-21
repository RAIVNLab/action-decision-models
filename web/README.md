# Web

- A frozen web actor (OpenWebRL-4B-SFT) proposes five candidate actions per step; an ADM picks one.
- This folder is a pruned copy of [OpenWebRL](https://github.com/OpenWebRL/OpenWebRL) (built on slime) plus the ADM code.

## Setup

```bash
bash web/set_up.sh
cp web/.env.example web/.env    # judge API keys
```

## Test-time scaling

```bash
bash web/scripts/eval/run_web_eval.sh runs/adm adm5        # actor + ADM-Decoder-4B
bash web/scripts/eval/run_web_eval.sh runs/sft sft1        # actor alone
bash web/scripts/eval/run_web_eval.sh judge runs/adm adm5  # judge the rollouts
```

- One Slurm job per benchmark (WebVoyager, Online-Mind2Web, DeepShop), each on one ~140 GB GPU (e.g. H200); judging
  runs later, with a daily cost cap.
- Models are downloaded to `web/checkpoints/` on first use. Other conditions: `adm5:<decoder dir>`, `head5:<head.pt>`
  (ADM-Head-4M).
- Optional: `ACCOUNT=`, `PARTITION=`, `QOS=` (Slurm), `BENCHMARKS="webvoyager"`. Websites change, so compare runs made at the same time.

## ADM training

```bash
bash web/scripts/train_adm_decoder.sh      # ADM-Decoder-4B: downloads its data, LoRA rank 32, alpha 64, 2 epochs, lr 1e-4
hf download zixianma/ADM-Web-Data --repo-type dataset --include "adm-training-data/adm-head-train.tar" --local-dir data
tar xf data/adm-training-data/adm-head-train.tar -C data      # ADM-Head-4M data: panels.jsonl, states.jsonl, features/
```

- ADM-Head-4M: `python web/scripts/train_adm_head.py --extra-only --d-model 128 --n-heads 4 --extra-panels data/adm-head-train/panels.jsonl
  --extra-states data/adm-head-train/states.jsonl --extra-features data/adm-head-train/features --output runs/adm-head`.
- To collect new data: plan jobs with `scripts/lookahead/collection_plans/build_p16_masters.py`, collect with
  `scripts/lookahead/launch.sbatch` (runs `collect.py`), label with `scripts/label_lookahead.py`.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/eval/run_web_eval.sh` | Evaluate an actor, with or without an ADM |
| `scripts/eval/rejudge.sbatch` | Judge finished rollouts |
| `scripts/eval/rejudge_om2w.py` | Re-judge Online-Mind2Web with another judge model |
| `scripts/train_adm_decoder.sh` | Train ADM-Decoder-4B |
| `scripts/train_adm_head.py` | Train ADM-Head-4M |
| `scripts/adm_training_data/label_panels.py` | Choose the candidate sets to label |
| `scripts/adm_training_data/build_decoder_panels.py` | Decoder panels from the labels |
| `scripts/build_adm_decoder_data.py` | Decoder SFT data from the panels |
| `scripts/adm_training_data/build_feature_inputs.py` | Inputs for actor feature extraction |
| `scripts/extract_actor_features.py` | Actor hidden-state features |
| `scripts/adm_training_data/build_head_data.py` | Head training data |
| `scripts/build_controlled_subset.py` | The controlled-rollout states |
| `scripts/serve_adm_decoder.py` | Serve ADM-Decoder-4B (started by the eval) |
| `scripts/serve_adm_decoder_sglang.py` | Serve ADM-Decoder-4B with SGLang (started by the eval) |
| `scripts/serve_adm_head.py` | Serve ADM-Head-4M (started by the eval) |
| `scripts/evaluate_rl_checkpoint.py` | Evaluate an online-RL checkpoint |
| `scripts/build_preference_pairs.py` | Base of the offline pair builder |
| `openwebrl/adm/decoder.py` | `ADMDecoder`: run ADM-Decoder-4B outside the eval |
| `openwebrl/adm/adm_head.py` | `SelectionHeadScorer`: run ADM-Head-4M outside the eval |

`ADMDecoder` and `SelectionHeadScorer` expect OpenWebRL-4B-SFT's responses and action format, as produced by this
harness; they do not work with other actors.
