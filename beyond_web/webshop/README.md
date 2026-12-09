# WebShop

- WebShop (full catalog, text observations) with two frozen actors: Qwen3.5-4B (run from [`../shared`](../shared),
  with ALFWorld) and GiGPO Qwen2.5-7B (`adm_webshop/`).

```bash
cd ../shared && source scripts/runtime.sh && cd ../webshop                    # after the setup in ../shared
sbatch index_webshop.sbatch && python adm_webshop/gigpo_actor/weights.py download && adm_webshop/gigpo_actor/job.sh verify
adm_webshop/greedy_sol/job.sh prepare && adm_webshop/greedy_sol/job.sh deploy    # GiGPO actor alone (then: gate, report)
bash adm_webshop/training/job.sh dispatch                                        # collect, label and train the ADM
```

- Submit the job lines as Slurm jobs (`adm submit <script> <args>`; `deploy` needs one GPU).
- `adm_webshop/gigpo_actor/`: the GiGPO actor (weights, prompt, parser, vLLM launcher).
- `adm_webshop/greedy_sol/`: the actor alone (`greedy`) and with teacher picks (`sol5`).
- `adm_webshop/training/`: ADM training (collection, data, SFT, validation).
