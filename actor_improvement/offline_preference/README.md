# Offline actor improvement (DPO / RPO)

- The ADM picks among the web actor's own candidates during rollouts.
- Each pick and a rejected candidate form a preference pair; the actor is trained on them with DPO or RPO.
- Baselines: filtered SFT and teacher SFT.

```bash
ENV_PREFIX=<python env> CUDA_HOME=<cuda> bash actor_improvement/offline_preference/train.sh rpo   # or dpo
```

- `train.sh` downloads the pairs to `data/` here and submits `train/preference/train.sbatch`. Optional: `ACTOR=` (default
  `web/checkpoints/OpenWebRL-4B-SFT`), `RUNS=`; resume with `RESUME=1`.
- Merged weights: from this folder, `RUN_NAMES=main-rpo sbatch train/preference/merge.sbatch` (same variables).

## Scripts

- Pair corpus: `collect_adm_rollouts.py` (ADM-guided rollouts, run from `../../web`) → `step1_build_adm_pairs.py` →
  `step2_finalize_corpus.py`.
- DPO / RPO: `train/preference/train.sbatch` (runs `train_dpo_rpo_ddp.py`), `merge.sbatch` (runs `merge_lora.py`).
- Baselines: `train/sft/train_filtered.sbatch` (after `build_tokenized_filtered.sbatch`) and `train_teacher.sbatch`.
- Released: the RPO actor and its training data ([`../../docs/REFERENCES.md`](../../docs/REFERENCES.md)).
