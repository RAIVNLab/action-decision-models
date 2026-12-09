# ALFWorld

- Text ALFWorld with two frozen actors: Qwen3.5-4B (run from [`../shared`](../shared), with WebShop) and GiGPO
  Qwen2.5-7B (`gigpo/`).
- The ADM is a Qwen3.5-4B LoRA that picks one of the actor's five candidates.

```bash
cd ../shared && source scripts/runtime.sh && cd ../alfworld      # after the setup in ../shared
python gigpo/download.py && gigpo/job.sh preflight               # actor weights; task and API checks
gigpo/job.sh initial                                             # collect, label, train the ADM, evaluate
```

- Submit the `job.sh` lines as Slurm jobs (`adm submit <script> <args>`).
- `gigpo/job.sh dispatch` resumes the chain; `touch <run>/STOP` halts it.
- Results: `$ADM_ARTIFACTS/alfworld-gigpo/` (`ADM_ARTIFACTS` defaults to `shared/artifacts`).
