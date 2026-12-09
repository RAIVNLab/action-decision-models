# OSWorld

- Actor: Qwen3.5-9B, SFT on teacher rollouts over synthetic OSWorld-style tasks.
- ADM: picks one of the actor's five sampled candidates, trained from teacher picks.
- Evaluation: OSWorld-Verified.

```bash
bash harness/install.sh ../OSWorld                                                                # OSWorld + overlay
MODEL=Qwen/Qwen3.5-9B DATA=<ADM-OSWorld-Data>/actor-sft/train.jsonl OUT=out/actor bash train_sft.sh # actor (released: OSWorld-9B-SFT)
MODE=sel TUNER=full DATA=<build_adm_data.py output> NAME=adm ACTOR=out/actor OUT_ROOT=out bash adm/train_adm.sh   # ADM
OSTG_ADM_SELECT=5 OSTG_ADM_DIR=$PWD/adm OSTG_ADM_URL=<ADM server> OSTG_ADM_MODEL=adm OSTG_ADM_KEYFILE=<key file> \
    python ../OSWorld/scripts/python/run_multienv_qwen.py <args from harness/paper.args.json>          # actor + ADM
```

- Serve the actor and the ADM with vLLM. Without `OSTG_ADM_SELECT`, the last command evaluates the actor alone.

## Scripts

- Actor data (`sft_actor/data/`, run as `python -m sft_actor.data.<name>`): `trajaudit` and `arb` (judge rollouts) →
  `stepaudit` → `curate` (keep / rescue / drop lists) → `terminalfix` (explicit stop) → `build` → `verify` → `to_swift`.
- ADM data (`adm/`): `states.py` → `sample_candidates.py` → `select_candidates.py` (teacher picks) →
  `build_adm_data.py --cot` → `train_adm.sh`.
- `harness/`: files changed or added in OSWorld (see `HARNESS_CHANGES.md`) and the evaluation settings.
