"""Stage B, selection ADM: Qwen-CUA picks 1 of a state's candidates.

Port of upstream actor_distillation/run_selector_offline.py: same env config, same
deterministic per-state shuffle, same call to selection_prompt.catts_vision_select_v2, same
output {state_id, selected_orig_idx, ok, raw} (read by upstream onpolicy_precheck.py and
build_onpolicy_sft.py). CUA parts: states/candidates come from our files; the served model
name contains "qwen3.5-397b", which upstream treats as a frontier model (plain prompt,
temperature 0, no forced JSON schema) and Qwen-CUA's chat template thinks by default; the
upstream prompt builder is wrapped to apply EDITS (each must hit exactly once). Upstream files
are not modified. Resumable by state_id.
"""
import argparse
import asyncio
import collections
import json
import os
import random
import sys
from types import SimpleNamespace

for k, v in {
    "CATTS_VISION_PROMPT_V2": "1", "CATTS_VISION_COLORED": "1", "CATTS_VISION_MAX_TOKENS": "16384",
    "VISION_NO_SOM": "1", "VISION_ABLATE_DOM": "1", "VISION_ABLATE_VOTES": "1",
    "NORMALIZE_COORDS": "1", "CLUSTER_NO_DOM": "1", "VISION_NO_COT": "1",
}.items():
    os.environ.setdefault(k, v)  # run_selector_offline.py's config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # selection_prompt.py beside this file
import selection_prompt  # noqa: E402
from openai import OpenAI  # noqa: E402
from selection_prompt import ArbiterCandidate, catts_vision_select_v2  # noqa: E402

from common import corpus_rows, read_jsonl, render_calls, split_response, task_of, thought_of  # noqa: E402

EDITS = [  # (part, old, new)
    ("system", "You are a web automation arbiter.", "You are a desktop automation arbiter."),
    ("pre", "#### Current URL ####\n\n\n", ""),
    ("post", "2. Which action targets a relevant, visible element on the current page?",
     "2. Which action targets a relevant, visible UI element on the current screen?"),
    ("post", "5. Locate each click(x, y) by mapping the normalized [0,1000] coordinates onto the screenshot "
             "directly (no markers are drawn).",
     "5. Locate each coordinate [x, y] by mapping the normalized [0,1000] grid onto the screenshot "
     "directly (no markers are drawn)."),
]
# --explain (labeling only): upstream's teacher batch (build_teacher_batch.py) had GPT-5.5 explain, then answer; its
# labels carry ~60-word reasons while the student still learns only {"selection": N}. That prompt is not public, so these
# replace just the two answer-format instructions. The ADM's prompt (build_adm_data.py, select_live) stays without them.
_JSON = '{"selection": <integer N matching a candidate number>}'
EXPLAIN_EDITS = [
    ("system", "Reply with a single JSON object: %s\nDo not output anything else." % _JSON,
     "First explain in 2-3 sentences which candidate best advances the task and why, then reply with a single "
     "JSON object: %s\nDo not output anything after the JSON." % _JSON),
    ("post", "Reply with a single JSON object:\n  %s\nDo not output anything else." % _JSON,
     "First explain in 2-3 sentences which candidate best advances the task and why. Then reply with a single "
     "JSON object:\n  %s\nDo not output anything after the JSON." % _JSON),
]
EXPLAIN = False
_upstream_builder = selection_prompt.build_catts_vision_prompt_v2


def cua_prompt(*args, **kwargs):
    system, user = _upstream_builder(*args, **kwargs)
    pre, img, post = user["content"]
    parts = {"system": system["content"], "pre": pre["text"], "post": post["text"]}
    for part, old, new in EDITS + (EXPLAIN_EDITS if EXPLAIN else []):
        if parts[part].count(old) != 1:
            raise SystemExit("template drift: %r found %d times in %s" % (old, parts[part].count(old), part))
        parts[part] = parts[part].replace(old, new)
    return [{"role": "system", "content": parts["system"]},
            {"role": "user", "content": [{"type": "text", "text": parts["pre"]}, img,
                                         {"type": "text", "text": parts["post"]}]}]


selection_prompt.build_catts_vision_prompt_v2 = cua_prompt  # catts_vision_select_v2 looks it up by name


def build_inputs(task, shot, history, cand_raws, sid):
    """-> (task, screenshot bytes, trajectory, cluster_list) in upstream's shapes and shuffle.
    history / cand_raws are full assistant responses (think + prose + tool_call)."""
    traj = [{"action": render_calls(split_response(t)[2]), "thought": thought_of(t)} for t in history]
    reps = []
    for i, raw in enumerate(cand_raws):
        ac = ArbiterCandidate(molmo_action=render_calls(split_response(raw)[2]), arbiter_action="",
                              thought=thought_of(raw))
        ac._orig = i
        reps.append(ac)
    order = list(range(len(reps)))
    random.Random(sid).shuffle(order)  # deterministic per-state shuffle
    cluster_list = [{"rep": reps[j], "vote_count": 1, "cluster_key": ("nodom", pos)} for pos, j in enumerate(order)]
    return task, shot, traj, cluster_list


def prompt_tokens(tok, row, cands, image_tokens):
    """Length of the ADM's prompt for this candidate set: text tokens of the rendered prompt (no screenshot bytes are
    read) plus one screenshot's tokens. Candidate order does not change it."""
    history = [m["content"] for m in row["messages"][:-1] if m["role"] == "assistant"]
    task, _, traj, cl = build_inputs(task_of(row), b"", history, [k["raw"] for k in cands["candidates"]], cands["state_id"])
    m = cua_prompt(task, traj, "", cl, b"")
    text = m[0]["content"] + m[1]["content"][0]["text"] + m[1]["content"][2]["text"]
    return len(tok(text, add_special_tokens=False)["input_ids"]) + image_tokens


def state_inputs(row, cands, salt=""):
    """Offline state from a corpus row + its sampled candidates. salt != "" gives the same state a
    different (still deterministic) shuffle, for re-labeling it in another candidate order."""
    history = [m["content"] for m in row["messages"][:-1] if m["role"] == "assistant"]
    with open(row["images"][-1], "rb") as f:
        return build_inputs(task_of(row), f.read(), history, [k["raw"] for k in cands["candidates"]],
                            cands["state_id"] + salt)


def select_live(task, shot, history, cand_raws, sid, base_url, api_key, model):
    """Online selection for the eval runner: same prompt, shuffle and upstream call as the offline
    labeler. Returns (picked index, record). On failure upstream returns the first shown candidate."""
    task, shot, traj, cluster_list = build_inputs(task, shot, history, cand_raws, sid)
    try:
        winner, text, ok = asyncio.run(catts_vision_select_v2(
            OpenAI(base_url=base_url, api_key=api_key), model, task, shot, traj, "", cluster_list))
    except Exception as e:  # noqa: BLE001 -- same handling as upstream run_selector_offline.py
        winner, text, ok = cluster_list[0]["rep"], "ERR %s" % e, False
    pick = winner._orig
    return pick, {"sid": sid, "ok": bool(ok), "picked": pick, "shown": [c["rep"]._orig for c in cluster_list],
                  "actions": [render_calls(split_response(r)[2]) for r in cand_raws], "raw": (text or "")[:300]}


def metered(client, rec):
    """Client stand-in for one upstream call: chat.completions.create also keeps the response's token usage in rec
    (prompt / cached prompt / completion / reasoning), so a run's cost is read from the API instead of estimated."""
    def create(**kw):
        r = client.chat.completions.create(**kw)
        u = r.usage
        if u is not None:
            rec.update(prompt=u.prompt_tokens, completion=u.completion_tokens,
                       cached=getattr(u.prompt_tokens_details, "cached_tokens", None) or 0,
                       reasoning=getattr(u.completion_tokens_details, "reasoning_tokens", None) or 0)
        return r
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


async def main_async(a):
    # only successful labels count as done: a failed call (ok false) is retried by the next run; readers keep the last
    # record of a state, so a later success replaces an earlier failure
    done = {r["state_id"] for r in read_jsonl(a.out) if r["ok"]} if os.path.exists(a.out) else set()
    # upstream build_teacher_batch.py: skip sets with fewer than --min-distinct action strings, then later draws of a
    # state (sample_candidates.py --draws) whose set of distinct action strings repeats an earlier draw's. Applied to
    # the whole file before dropping labeled sets, so a resumed run dedups against what it already labeled.
    seen, todo, skip = set(), [], collections.Counter()
    for c in read_jsonl(a.candidates):
        acts = frozenset(k["action_str"] for k in c["candidates"])
        key = (c.get("base_state_id", c["state_id"]), acts)
        if len(acts) < a.min_distinct:
            skip["min_distinct"] += 1
        elif key in seen:
            skip["dup_set"] += 1
        else:
            seen.add(key)
            if c["state_id"] in done:
                skip["done"] += 1
            else:
                todo.append(c)
    rows = corpus_rows(a.corpus, [c["row"] for c in todo])
    if a.max_prompt_tokens:  # sets the ADM could not train on (max_length) are not worth labeling
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        n = len(todo)
        todo = [c for c in todo if prompt_tokens(tok, rows[c["row"]], c, a.image_tokens) <= a.max_prompt_tokens]
        skip["prompt_tokens"] = n - len(todo)
    global EXPLAIN
    EXPLAIN = a.explain
    client = OpenAI(base_url=a.base_url, api_key=open(a.key_file).read().strip(), max_retries=a.retries)
    sem, lock = asyncio.Semaphore(a.concurrency), asyncio.Lock()
    print(json.dumps({"edits": EDITS + (EXPLAIN_EDITS if EXPLAIN else []), "model": a.model, "shuffle_salt": a.shuffle_salt,
                      "min_distinct": a.min_distinct, "max_prompt_tokens": a.max_prompt_tokens,
                      "states_todo": len(todo), "skipped": dict(skip)}),
          flush=True)

    with open(a.out, "a") as fp:
        prog, tokens = {"n": 0}, collections.Counter()

        async def one(c):
            use = {}
            async with sem:
                task, shot, traj, cluster_list = state_inputs(rows[c["row"]], c, a.shuffle_salt)
                try:
                    winner, text, ok = await catts_vision_select_v2(metered(client, use), a.model, task, shot, traj, "",
                                                                    cluster_list)
                    sel = getattr(winner, "_orig", None) if winner is not None else None
                except Exception as e:  # noqa: BLE001 -- same handling as upstream
                    sel, ok, text = None, False, "ERR %s" % e
            async with lock:
                fp.write(json.dumps({"state_id": c["state_id"], "selected_orig_idx": sel, "ok": bool(ok),
                                     "shown": [x["rep"]._orig for x in cluster_list], "salt": a.shuffle_salt,
                                     "raw": (text or "") if a.explain else (text or "")[:160], "usage": use}) + "\n")
                fp.flush()
                tokens.update(use)
                prog["n"] += 1
                if prog["n"] % 50 == 0:
                    print("  %d/%d" % (prog["n"], len(todo)), flush=True)

        await asyncio.gather(*(one(c) for c in todo))
    print("DONE", json.dumps({"calls": prog["n"], "tokens": dict(tokens)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--model", default="qwen-cua-qwen3.5-397b")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--shuffle-salt", default="", help="re-label in another candidate order (self-consistency)")
    ap.add_argument("--retries", type=int, default=8, help="client retries per call (rate limits); as score_candidates.py")
    ap.add_argument("--min-distinct", type=int, default=1,
                    help="skip states with fewer distinct action strings (upstream ADM labels: 2)")
    ap.add_argument("--explain", action="store_true",
                    help="teacher explains in 2-3 sentences before the JSON (see EXPLAIN_EDITS); the full reply is kept in raw")
    ap.add_argument("--max-prompt-tokens", type=int, default=0,
                    help="skip sets whose ADM prompt is longer (train_adm.sh max_length less room for the answer), 0 = off")
    ap.add_argument("--tokenizer", help="the ADM's tokenizer (a2 checkpoint dir), for --max-prompt-tokens")
    ap.add_argument("--image-tokens", type=int, default=2040,
                    help="tokens of one full-resolution screenshot in the ADM's processor (10-04 smoke: 2,040)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
