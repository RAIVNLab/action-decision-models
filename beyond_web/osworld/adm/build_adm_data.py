"""ADM training data from teacher labels (upstream build_selection_sft.py + build_scalar_rm_data.py, CUA form).

Per labeled state (select_candidates.py output with ok and no shuffle salt):
  selection row  the prompt select_live builds (build_inputs + cua_prompt), screenshot as <image>, but with the
                 candidates re-shuffled (state_id + --train-salt): the teacher favours the first shown position
                 (r5 2026-10-07, picks of a unique action: 438/370/330/364/388), so the target {"selection": N} follows
                 the picked candidate to its new position and the trained ADM cannot learn the position preference.
                 The labeling order is still rebuilt and asserted against the recorded one (candidate-file integrity).
  BT rows        the pick vs each candidate with a different action string, at most 2 per state, seed 42 (upstream);
                 upstream's single-candidate framing, the candidate being the compared assistant response;
                 swift rm format (messages ending in the chosen response + rejected_response).
--cot (a reasoning ADM): the teacher's explanation (select_candidates.py --explain keeps it in raw) goes into the think
block before the answer, as upstream build_selection_sft.py --cot puts it before the JSON. The candidates then stay in the
labeling order, which the explanation's "Candidate N" refers to (the --explain labels show almost no position preference);
a label whose reply has no explanation, or whose JSON number is not the picked candidate's shown position, is skipped.
Split by task, not by row: every state of a task goes to val when sha256(task) falls in the first --val fraction,
so no trajectory leaks a near-identical step into training.
usage: python build_adm_data.py --set CORPUS CANDIDATES SELECTIONS [--set ...] --out DIR [--val 0.2]
"""
import argparse
import collections
import json
import os
import random
import re

import select_candidates as sel
from common import corpus_rows, is_val, read_jsonl, render_calls, split_response, task_of, thought_of

# upstream build_scalar_rm_data.py SYSTEM / action_prompt, with the same kind of minimal desktop edits as
# select_candidates.EDITS (web -> desktop, no URL line)
BT_SYSTEM = ("You are an expert desktop-agent action evaluator. Given the task, the current "
             "screen state and screenshot, and ONE proposed next action, judge how well "
             "the action advances the task.")


def bt_prompt(task, hist):
    hist_s = "\n".join(f"  {i + 1}. {h}" for i, h in enumerate(hist[-8:])) or "  (none)"
    return (f"Task: {task}\nRecent actions:\n{hist_s}\n"
            f"Current screenshot: <image>\n\nProposed action:\n(see candidate below)")


def bt_response(raw):
    return f"Action: {render_calls(split_response(raw)[2]).strip()[:800]}\nReasoning: {thought_of(raw)[:400]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs=3, action="append", required=True, metavar=("CORPUS", "CANDIDATES", "SELECTIONS"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--max-pairs", type=int, default=2)
    ap.add_argument("--train-salt", default="#train", help="re-shuffle shown to the ADM (see docstring)")
    ap.add_argument("--cot", action="store_true", help="explanation in the think block, labeling order (see docstring)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(42)
    rep = collections.Counter()
    tasks = {"train": set(), "val": set()}
    files = {k: open(os.path.join(a.out, k + ".jsonl"), "w") for k in ("sel_train", "sel_val", "bt_train", "bt_val")}
    for corpus, cand_path, sel_path in a.set:
        labels = {s["state_id"]: s for s in read_jsonl(sel_path) if s.get("salt", "") == ""}
        cands = [c for c in read_jsonl(cand_path) if c["state_id"] in labels]
        rows = corpus_rows(corpus, [c["row"] for c in cands])
        for c in cands:
            lab, row = labels[c["state_id"]], rows[c["row"]]
            rep["labeled"] += 1
            if not lab["ok"] or lab["selected_orig_idx"] is None:
                rep["skip_label_failed"] += 1
                continue
            history = [m["content"] for m in row["messages"][:-1] if m["role"] == "assistant"]
            raws = [k["raw"] for k in c["candidates"]]
            _, _, _, labeled = sel.build_inputs(task_of(row), b"", history, raws, c["state_id"])
            assert [x["rep"]._orig for x in labeled] == lab["shown"], "shuffle drift at %s" % c["state_id"]
            task, _, traj, cluster_list = sel.build_inputs(task_of(row), b"", history, raws,
                                                           c["state_id"] + ("" if a.cot else a.train_salt))
            shown = [x["rep"]._orig for x in cluster_list]
            msgs = sel.cua_prompt(task, traj, "", cluster_list, b"")
            pre, _, post = msgs[1]["content"]
            pick = lab["selected_orig_idx"]
            answer = '{"selection": %d}' % (shown.index(pick) + 1)
            if a.cot:
                said = list(re.finditer(r'\{\s*"selection"\s*:\s*(\d+)\s*\}', lab["raw"]))
                why = lab["raw"][:said[-1].start()].strip() if said else ""
                if not why or int(said[-1].group(1)) != shown.index(pick) + 1:
                    rep["skip_cot_unusable"] += 1
                    continue
                answer = "<think>\n%s\n</think>\n\n%s" % (why, answer)
            split = "val" if is_val(task, a.val) else "train"
            tasks[split].add(task)
            shot = [row["images"][-1]]
            files["sel_" + split].write(json.dumps({"messages": [
                {"role": "system", "content": msgs[0]["content"]},
                {"role": "user", "content": pre["text"] + "<image>" + post["text"]},
                {"role": "assistant", "content": answer}],
                "images": shot, "state_id": c["state_id"]}, ensure_ascii=False) + "\n")
            rep["sel_" + split] += 1
            rep["target_pos_%d" % (shown.index(pick) + 1)] += 1
            acts = [k["action_str"] for k in c["candidates"]]
            losers = sorted({i for i, x in enumerate(acts) if x != acts[pick]})
            rng.shuffle(losers)
            user = bt_prompt(task, [render_calls(split_response(h)[2]) for h in history])
            for i in losers[:a.max_pairs]:
                files["bt_" + split].write(json.dumps({"messages": [
                    {"role": "system", "content": BT_SYSTEM}, {"role": "user", "content": user},
                    {"role": "assistant", "content": bt_response(raws[pick])}],
                    "rejected_response": bt_response(raws[i]), "images": shot, "state_id": c["state_id"]},
                    ensure_ascii=False) + "\n")
                rep["bt_" + split] += 1
    for f in files.values():
        f.close()
    rep = dict(sorted(rep.items()), tasks_train=len(tasks["train"]), tasks_val=len(tasks["val"]), val_frac=a.val,
               train_salt="" if a.cot else a.train_salt, cot=a.cot, sets=a.set)
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
