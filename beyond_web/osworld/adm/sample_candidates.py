"""Stage A: n candidates per state from the actor (upstream pilot_actor_infer.py, CUA form).

Sampling = the Verified100 eval protocol: enable_thinking + preserve_thinking, and the
sampling params the eval server forces via --override-generation-config (prepare_model.py;
cua-eval deployments/*): temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0,
repetition_penalty 1.0, max_tokens 81920.
The prompt is the corpus row's messages[:-1] + images, rendered by the model's chat template.
Out row: {state_id, row, screenshot, prompt, candidates: [{raw, action_str, terminate, finish_reason, n_tokens}]}
(screenshot/prompt/raw/action_str are the fields upstream build_onpolicy_sft.py and
onpolicy_precheck.py read; prompt is the corpus row index, resolved by to_swift.py.)
--draws K (upstream openwebrl_actor/sample_candidates.py): K candidate sets per state from one request of n*K
samples, cut in order into K sets (iid samples, so the grouping is arbitrary), state_id <id>#d<k> and
base_state_id <id>; K=1 writes the plain state_id as before.
Resumable: states with all K sets already in --out are skipped.
"""
import argparse
import collections
import json
import os

from vllm import LLM, SamplingParams

from common import corpus_rows, is_terminate, read_jsonl, render_calls, split_response, to_openai_messages

TEMPLATE_KW = {"enable_thinking": True, "preserve_thinking": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--draws", type=int, default=1, help="candidate sets of --n per state (see docstring)")
    ap.add_argument("--prefix-caching", action="store_true",
                    help="vLLM prefix caching (off by default for this hybrid model); the n*K samples share one prompt")
    a = ap.parse_args()

    sets = collections.Counter(r.get("base_state_id", r["state_id"]) for r in read_jsonl(a.out)) \
        if os.path.exists(a.out) else collections.Counter()
    done = {s for s, k in sets.items() if k == a.draws}
    states = [s for s in read_jsonl(a.states) if s["state_id"] not in done]
    rows = corpus_rows(a.corpus, [s["row"] for s in states])
    llm = LLM(model=a.model, max_model_len=a.max_model_len, limit_mm_per_prompt={"image": 10},
              enable_prefix_caching=True if a.prefix_caching else None,  # None = vLLM's per-model default
              allowed_local_media_path=os.path.dirname(os.path.commonpath(
                  [p for r in rows.values() for p in r["images"]] or ["/"])))
    sp = SamplingParams(**{**llm.llm_engine.model_config.get_diff_sampling_param(),
                           "n": a.n * a.draws, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                           "presence_penalty": 0.0, "repetition_penalty": 1.0, "max_tokens": 81920})
    # the generation prompt may already open the think block; candidates must carry it
    # like the corpus targets do
    gen_tail = llm.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False, **TEMPLATE_KW)
    prefix = "<think>\n" if gen_tail.endswith("<think>\n") else ""
    print(json.dumps({"sampling": repr(sp), "template_kwargs": TEMPLATE_KW, "think_prefix": prefix, "draws": a.draws,
                      "prefix_caching": a.prefix_caching, "states_todo": len(states), "skipped_done": len(done)}),
          flush=True)

    with open(a.out, "a") as f:
        for i in range(0, len(states), a.chunk):
            batch = states[i:i + a.chunk]
            convs = [to_openai_messages(rows[s["row"]]["messages"][:-1], rows[s["row"]]["images"]) for s in batch]
            outs = llm.chat(convs, sp, chat_template_kwargs=TEMPLATE_KW, use_tqdm=False)
            for s, o in zip(batch, outs):
                cands = []
                for c in o.outputs:
                    raw = c.text if c.text.lstrip().startswith("<think>") else prefix + c.text
                    calls = split_response(raw)[2]
                    cands.append({"raw": raw, "action_str": render_calls(calls), "terminate": is_terminate(calls),
                                  "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
                for k in range(a.draws):
                    sid = s["state_id"] if a.draws == 1 else "%s#d%d" % (s["state_id"], k)
                    f.write(json.dumps({"state_id": sid, "base_state_id": s["state_id"], "row": s["row"],
                                        "screenshot": s["screenshot"], "prompt": s["row"],
                                        "candidates": cands[k * a.n:(k + 1) * a.n]}, ensure_ascii=False) + "\n")
            f.flush()
            print("done %d/%d" % (min(i + a.chunk, len(states)), len(states)), flush=True)


if __name__ == "__main__":
    main()
