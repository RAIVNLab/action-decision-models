# Third-party dependencies

`configs/vendor.lock.json` pins the exact revisions used. Bootstrap fetches them unmodified, retaining their own LICENSE/NOTICE files. Full vendor checkouts are excluded from this repository.

| Checkout | Upstream | Role |
|---|---|---|
| LLaMA-Factory | https://github.com/hiyouga/LLaMA-Factory | LoRA trainer |
| alfworld | https://github.com/alfworld/alfworld | Native environment and grammar |
| WebShop | https://github.com/princeton-nlp/WebShop | Native shopping environment |

The selection prompt and ADM inference come from this repository's `web/openwebrl/adm` (`selection_prompt.py`, `inference.py`).

The public WebShop prompt (via SkillRL) and GiGPO training defaults remain in `../webshop/adm_webshop/{gigpo_actor,greedy_sol}/upstream/`, with their license notices and source references. Their terms remain separate from the first-party code. Follow upstream terms before redistributing code, models or datasets.

The original-source archive contains exported experiment code/configuration, not the full vendor repositories, model weights, native datasets or paid labels. First-party code is under the repository's Apache License 2.0 (`../../LICENSE`).
