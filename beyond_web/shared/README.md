# Shared code for ALFWorld and WebShop

- Used by [`../alfworld`](../alfworld) and [`../webshop`](../webshop): native environments, teacher and ADM clients,
  ADM training and evaluation.
- One actor interface for every actor: `Actor(spec, endpoint)` in `adm_text_envs/actors.py`.
- Also runs the Qwen3.5-4B experiments: one collection over both environments, one ADM for both.

## Setup

```bash
pip install -e . -e ../webshop && python tools/bootstrap.py --profile full
python tools/download_model.py --model Qwen/Qwen3.5-4B --destination <dir> && python tools/download_alfworld.py
cp configs/runtime.example.env runtime.local.env    # edit paths and your Slurm account
source runtime.local.env && source scripts/runtime.sh
```

## Qwen3.5-4B actor + ADM

```bash
adm_text_envs/jobs/collection_workflow.sbatch bootstrap --config configs/iterative_adm_v6i.yaml # candidates and teacher labels
adm_text_envs/adm_training/gate.sh                                                            # train the ADM
ADM_EVALUATION_SCOPE=official adm_text_envs/evaluation/prepare.sh                             # freeze the test tasks
ADM_EVALUATION_SCOPE=official adm_text_envs/evaluation/gate.sh                                # actor alone vs actor + ADM
```

- Submit each line as a Slurm job (`adm submit <script> <args>` adds your account and partition); each chains its own
  follow-up jobs.
- Needs `OPENAI_API_KEY` for teacher labels. Third-party licenses: [`THIRD_PARTY.md`](THIRD_PARTY.md).
