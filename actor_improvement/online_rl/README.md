# Online RL with the ADM action reward

- GRPO on the web actor, plus a per-step reward when the executed action matches the ADM's pick.
- `train_adm_rl.py` launches training on 8 already-allocated GPUs and serves the ADM during collection.
- The RL hooks live in `../../web/openwebrl/rl/`.

```bash
bash actor_improvement/online_rl/train.sh adm             # ADM action reward
bash actor_improvement/online_rl/train.sh outcome_only    # control
python web/scripts/evaluate_rl_checkpoint.py --help       # evaluate a checkpoint
```

- Needs `OPENAI_API_KEY` (outcome judge). Resume with `train.sh adm --resume <run>/runtime`.
- Settings: `configs/`. Released actor: Web-4B-ADM-RL ([`../../docs/REFERENCES.md`](../../docs/REFERENCES.md)).
