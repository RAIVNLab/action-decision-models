"""Pick ADM states from a swift SFT corpus (upstream extract_states.py, CUA form).

One corpus row = one state: messages[:-1] + images is the actor prompt.
Out row: {state_id, row, channel, screenshot, task}
"""
import argparse
import hashlib
import json
import random

from common import is_val, task_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="random subset size; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="r", help="state_id prefix, one per corpus so ids never collide")
    ap.add_argument("--exclude-val", type=float, default=0.0,
                    help="drop states of held-out tasks (build_adm_data.py --val split, e.g. 0.2) before --n")
    ap.add_argument("--shuffle-seed", type=int, default=None,
                    help="write states in this seed's random order, so any processed prefix is a uniform sample")
    a = ap.parse_args()

    h, rows = hashlib.sha256(), []
    with open(a.corpus, "rb") as f:
        for i, line in enumerate(f):
            h.update(line)
            r = json.loads(line)
            rows.append({"state_id": "%s%05d" % (a.prefix, i), "row": i, "channel": r.get("channel"),
                         "screenshot": r["images"][-1], "task": task_of(r)})
    total = len(rows)
    rows = [r for r in rows if not is_val(r["task"], a.exclude_val)]
    n_train_tasks = len(rows)
    if a.n:
        rows = sorted(random.Random(a.seed).sample(rows, a.n), key=lambda x: x["row"])
    if a.shuffle_seed is not None:
        random.Random(a.shuffle_seed).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"corpus": a.corpus, "corpus_sha256": h.hexdigest(), "rows": total,
                      "exclude_val": a.exclude_val, "rows_after_exclude_val": n_train_tasks, "n": a.n, "seed": a.seed, "prefix": a.prefix, "shuffle_seed": a.shuffle_seed,
                      "wrote": len(rows), "out": a.out}))


if __name__ == "__main__":
    main()
