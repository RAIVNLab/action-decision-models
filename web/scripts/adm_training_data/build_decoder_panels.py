#!/usr/bin/env python3
"""ADM-Decoder-4B training sets from the GPT-5.5 H = 4 labels of the ADM training data (no GPU needed).

A set is kept if it has >= 2 distinct executed targets and a valid label (batches p16a, p16d, p16e, p16f, p16g).
Target = equivalence_target(parsed calls, picked panel position): every draw whose parsed tool calls equal the
pick's is a positive. Split by task: the validation tasks of the earlier head data (train/data-all, 50 tasks) stay
validation, and 10% of the tasks new since then (seeded shuffle, seed 20261027) are added. Only train sets are
written. The paper's run: 18,786 train sets on 2,112 states / 806 tasks; 1,739 sets on 90 validation tasks.

Then build the decoder SFT data with
  ../build_adm_decoder_data.py --panels OUT/panels.jsonl --targets OUT/targets.json --source teacher_k3 \\
      --out-dir SFT_DIR --test-fold 0 --ties all
(32,974 examples in the paper's run: HF zixianma/ADM-Web-Data, adm-training-data/adm-decoder-train.tar).

Ported from the collection's build_lora_panels_v2.py, with panel_fields() from
build_lora_panels.py. Changes: paths come from ADM_DATA_ROOT; --validation-tasks may give the validation task ids
directly instead of the earlier head data (--previous-split).
Usage: build_decoder_panels.py --output DIR [--previous-split PANELS.jsonl | --validation-tasks TASKS.json]
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from openwebrl.adm.selection_head import equivalence_target, parse_calls  # noqa: E402
sys.path.insert(0, str(HERE))
from label_panels import LABELS as LAB, P16  # noqa: E402

BATCHES = ('p16a', 'p16d', 'p16e', 'p16f', 'p16g')



def collection_task_ids(ids):
    """Task ids from a released file, in the collection's form. The released data drops the `piotr_release/` prefix
    of the earlier release's tasks (bare 24-hex ids); lists that keep it pass through unchanged."""
    return {t if '/' in t else 'piotr_release/' + t for t in ids}

def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def panel_fields(anchor):
    obs = anchor['before_observation']
    return dict(image=obs['screenshot']['path'], screenshot_sha256=obs['screenshot'].get('sha256'), task=anchor['task'],
                url=obs.get('active_tab_url', ''), history=[e['output'][0] for e in anchor['prefix']])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--previous-split', type=Path, default=P16/'train/data-all/k3/panels.jsonl',
                    help='earlier head data whose validation tasks stay validation')
    ap.add_argument('--validation-tasks', type=Path, help='JSON list of validation task ids (replaces the split rule)')
    args = ap.parse_args()
    old = collections.defaultdict(set)
    if not args.validation_tasks:
        for r in map(json.loads, open(args.previous_split)):
            old[r['split']].update(collection_task_ids([r['task_group']]))   # released head data has bare ids
    rows, seen, counts = [], set(), collections.Counter()
    for b in BATCHES:
        for p in map(json.loads, open(LAB / b / 'panels.jsonl')):
            lid = f"{p['state']}-p{p['panel']:02d}"
            if p['distinct_targets'] < 2 or lid in seen:
                continue
            k = [x for x in (load(LAB / b / 'k3' / 'judgments' / f'{lid}.json') or []) if x.get('valid')]
            if not k:
                counts[f'{b}_no_valid_k3'] += 1; continue
            seen.add(lid); counts[f'{b}_panels'] += 1
            rows.append((b, lid, p, equivalence_target([parse_calls(t) for t in p['texts']], k[0]['shown_position'])))
    if args.validation_tasks:
        val = collection_task_ids(json.loads(args.validation_tasks.read_text()))
        new_tasks = []
    else:
        new_tasks = sorted({p['task_id'] for _, _, p, _ in rows} - old['train'] - old['validation'])
        random.Random(20261027).shuffle(new_tasks)
        val = old['validation'] | set(new_tasks[:round(0.1 * len(new_tasks))])
    out_panels, out_targets, fields = [], {}, {}
    for b, lid, p, t in rows:
        if p['task_id'] in val:
            counts['validation_panels'] += 1; continue
        if p['state'] not in fields:
            fields[p['state']] = panel_fields(json.loads(Path(p['anchor']).read_text()))
        assert len(p['texts']) == len(t) == 5, lid
        out_panels.append(dict(state_id=lid, base_state_id=p['state'], task_id=p['task_id'], split='train', **fields[p['state']],
                               candidates=p['texts'], draws=p['draws'], actions=list(range(len(p['texts'])))))
        out_targets[lid] = dict(task=p['task_id'], fold=1, targets={'teacher_k3': t})
    counts.update(train_panels=len(out_panels), train_states=len({p['base_state_id'] for p in out_panels}),
                  train_tasks=len({p['task_id'] for p in out_panels}), validation_tasks=len(val), new_tasks=len(new_tasks),
                  train_piotr_tasks=sum(p['task_id'].startswith('piotr_release/') for p in out_panels))
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / 'panels.jsonl', 'w') as f:
        for p in out_panels:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    (args.output / 'targets.json').write_text(json.dumps(dict(sources=['teacher_k3'], states=out_targets)))
    (args.output / 'summary.json').write_text(json.dumps(dict(counts), indent=1)); print(json.dumps(dict(counts), indent=1))


if __name__ == '__main__':
    main()
