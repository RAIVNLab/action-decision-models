# Models, data and upstream code

All released models and data are in the Hugging Face collection
[Action-Decision-Models](https://huggingface.co/collections/zixianma/action-decision-models-6b131876ae64dcd96c2f4982).
Use the latest version of each.

## Models

| Model | What |
|---|---|
| [`zixianma/ADM-Decoder-4B`](https://huggingface.co/zixianma/ADM-Decoder-4B) | Web ADM (merged weights; LoRA in `adapter/`) |
| [`zixianma/ADM-Head-4M`](https://huggingface.co/zixianma/ADM-Head-4M) | Compact web ADM on the actor's hidden states |
| [`zixianma/Web-4B-ADM-RL`](https://huggingface.co/zixianma/Web-4B-ADM-RL) | Web actor after online RL with the ADM reward |
| [`davidan03/Web-4B-ADM-RPO`](https://huggingface.co/davidan03/Web-4B-ADM-RPO) | Web actor after RPO on ADM preference pairs |
| [`DanielYanCua/OSWorld-9B-SFT`](https://huggingface.co/DanielYanCua/OSWorld-9B-SFT) | OSWorld actor |
| [`QijiaHe/ADM-Decoder-4B-ALFWorld`](https://huggingface.co/QijiaHe/ADM-Decoder-4B-ALFWorld) | ALFWorld ADM (GiGPO actor) |
| [`QijiaHe/ADM-Decoder-4B-WebShop`](https://huggingface.co/QijiaHe/ADM-Decoder-4B-WebShop) | WebShop ADM (GiGPO actor) |

## Data

| Dataset | What |
|---|---|
| [`zixianma/ADM-Web-Data`](https://huggingface.co/datasets/zixianma/ADM-Web-Data) | `adm-training-data/`: lookahead labels and ADM training sets; `controlled-rollouts/`: states with many continuations per action |
| [`davidan03/adm-offline-policy-improvement`](https://huggingface.co/datasets/davidan03/adm-offline-policy-improvement) | `selection_adm_pairs/`: ADM preference pairs for DPO / RPO; `filtered_sft/`, `teacher_sft_qwen235b/`: SFT baselines |
| [`DanielYanCua/ADM-OSWorld-Data`](https://huggingface.co/datasets/DanielYanCua/ADM-OSWorld-Data) | `lookahead/`: ADM labels; `actor-sft/`: actor SFT corpus and tasks |
| [`QijiaHe/ADM-ALFWorld-Data`](https://huggingface.co/datasets/QijiaHe/ADM-ALFWorld-Data) | ALFWorld ADM training data |
| [`QijiaHe/ADM-WebShop-Data`](https://huggingface.co/datasets/QijiaHe/ADM-WebShop-Data) | WebShop ADM training data |

Web benchmark tasks ship in `web/openwebrl/data/eval/`.

## Base actors (from their authors)

| Actor | Revision |
|---|---|
| [`OpenWebRL/OpenWebRL-4B-SFT`](https://huggingface.co/OpenWebRL/OpenWebRL-4B-SFT) | `15e777db` |
| [`langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld`](https://huggingface.co/langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld) | `895c9fe1` |
| [`langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop`](https://huggingface.co/langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop) | `8e58a29c` |

## Upstream code

| Project | Revision | Used for |
|---|---|---|
| [OpenWebRL](https://github.com/OpenWebRL/OpenWebRL) | research fork | `web/` is a pruned copy |
| [slime](https://github.com/THUDM/slime) | vendored | RL framework (`web/slime`) |
| [OSWorld](https://github.com/xlang-ai/OSWorld) | `091f5ef1` | Desktop harness (`beyond_web/osworld/harness/`) |
| [verl-agent](https://github.com/langfengQ/verl-agent), [SkillRL](https://github.com/aiming-lab/SkillRL) | `20bd331`, `4d984d4` | GiGPO prompts and parsers (`upstream/` folders) |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | `2322bf1` | SFT trainer |
| [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop) | | Text environments |
