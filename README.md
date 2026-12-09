# Action Decision Models for Computer Use

📄 [Paper](https://arxiv.org/abs/2612.11711) · 🤗 [Models and data](https://huggingface.co/collections/zixianma/action-decision-models-6b131876ae64dcd96c2f4982) · 🌐 [Blog post](https://raivnlab.github.io/action-decision-models/)

Choosing a plausible action does not guarantee progress toward a computer-use task. We introduce **Action Decision
Models (ADMs)**, which learn to make better action decisions by amortizing lookahead: they learn from the short-term
futures of competing actions and decide from the present context alone.

The same preferences serve two applications: **test-time scaling**, where the ADM picks among a frozen actor's candidate
actions, and **actor improvement**, where its picks supply preference pairs for offline training and rewards for online RL.

- **Web:** ADM-based test-time scaling improves mean task success on three web benchmarks by over 5% with local browsers
  and 7.2% with stealth browsers, including about 10% on WebVoyager.
- **Desktop:** Qwen3.5-9B SFT with an ADM reaches 60.1% success on OSWorld-Verified.
- **Efficiency:** a 4M-parameter ADM head matches the 4B decoder's web success with about 40% fewer system FLOPs.
- **Actor improvement:** reusing the preferences improves success by 5.7% with offline preference training and by up to
  8% over outcome-only baselines with online RL on Online-Mind2Web.

![Action decision models and their applications](docs/figure1.png)

| Folder | Experiments |
|---|---|
| [`web/`](web) | ADM training data and training; test-time scaling on web benchmarks |
| [`actor_improvement/`](actor_improvement) | Offline (DPO / RPO) and online RL improvement of the web actor |
| [`beyond_web/`](beyond_web) | ADMs on OSWorld, ALFWorld and WebShop |

🤗 Models and datasets: [`docs/REFERENCES.md`](docs/REFERENCES.md) (download any of them with `hf download <name>`).

## Test-time scaling on the web

```bash
bash web/set_up.sh                                         # environment
bash web/scripts/eval/run_web_eval.sh runs/adm adm5        # actor + ADM-Decoder-4B on WebVoyager, Online-Mind2Web, DeepShop
bash web/scripts/eval/run_web_eval.sh runs/sft sft1        # actor alone
bash web/scripts/eval/run_web_eval.sh judge runs/adm adm5  # judge the rollouts (same for runs/sft sft1)
```

## ADM training

```bash
bash web/scripts/train_adm_decoder.sh                      # ADM-Decoder-4B: LoRA on the actor
```

ADM-Head-4M and new training data: [`web/`](web/README.md#adm-training).

## Actor improvement

```bash
bash actor_improvement/offline_preference/train.sh rpo     # offline: RPO on ADM preference pairs (or dpo)
bash actor_improvement/online_rl/train.sh adm              # online RL with the ADM action reward (or outcome_only)
```

## Beyond the web

| Domain | Folder |
|---|---|
| OSWorld | [`beyond_web/osworld/`](beyond_web/osworld/README.md) |
| ALFWorld | [`beyond_web/alfworld/`](beyond_web/alfworld/README.md) (setup in [`shared/`](beyond_web/shared/README.md)) |
| WebShop | [`beyond_web/webshop/`](beyond_web/webshop/README.md) (setup in [`shared/`](beyond_web/shared/README.md)) |

## License

- Code: Apache License 2.0 ([`LICENSE`](LICENSE)).
- Vendored code keeps its upstream license: `web/slime/`, the OSWorld overlay, the `upstream/` folders
  ([`THIRD_PARTY.md`](beyond_web/shared/THIRD_PARTY.md)).
- Models and datasets: the licenses on their cards.

## Citation

```bibtex
@article{ma2026adm,
  title   = {Action Decision Models for Computer Use},
  author  = {Zixian Ma and Piotr Teterwak and David An and Jiayuan Yan and Qijia He and Xunmei Liu and Arijit Ray and
             Shaoxuan Li and Linxin Song and Bryan A. Plummer and Kate Saenko and Zihan Wang and Jason Ren and
             Ranjay Krishna},
  journal = {arXiv preprint arXiv:2612.11711},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.11711}
}
```
