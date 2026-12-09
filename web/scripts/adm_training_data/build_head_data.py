#!/usr/bin/env python3
"""ADM-Head training data from the GPT-5.5 H = 4 labels of the ADM training data, in the extra-panel format of
../train_adm_head.py (CPU; loads the extracted feature shards).

Sets: label batches p16a, p16d, p16e, p16f, p16g, restricted to >= 2 distinct executed targets and a valid label
(MAX_PANELS=0 keeps every labelled set; the paper's run used 0), and to states with features.
Target = equivalence_target(parsed calls, picked panel position), as for the decoder. Split = the decoder's: tasks of
the decoder's train sets (build_decoder_panels.py output) are train, every other task is validation, so heads and
decoders share train/validation tasks. Features: FEAT_DIR (../extract_actor_features.py output for
build_feature_inputs.py), layers 18/27/36 of the stored 9/18/27/36.
The paper's run: 20,508 sets on 2,309 states / 896 tasks (18,781 train; 91 validation tasks); 17 sets had no features.
HF zixianma/ADM-Web-Data, adm-training-data/adm-head-train.tar, holds its output.

Then train, e.g.:
  ../train_adm_head.py --extra-only --extra-panels OUT/k3/panels.jsonl --extra-features OUT/features \\
      --extra-states OUT/states.jsonl --batch-size 256 --seed 0 ...

Ported from the collection's build_train_v2.py. Changes: paths come from
ADM_DATA_ROOT, FEAT_DIR and --decoder-panels; the matched pre-execution arm (pre/) is left out. That run kept a set only
if both arms had a label; no set lacked a pre-execution label, so the H = 4 rows are unchanged.
Usage: FEAT_DIR=DIR build_head_data.py OUT_ROOT --decoder-panels DECODER_OUT/panels.jsonl
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from openwebrl.adm.selection_head import equivalence_target, parse_calls  # noqa: E402
sys.path.insert(0, str(HERE))
from label_panels import LABELS as LAB  # noqa: E402

FEAT = Path(os.environ['FEAT_DIR'])
LAYERS = (18, 27, 36)
MIN_TARGETS = 2
MAX_PANELS = int(os.environ.get('MAX_PANELS', '0'))   # 0 = all labelled sets
BATCHES = ('p16a', 'p16d', 'p16e', 'p16f', 'p16g')


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out', type=Path)
    ap.add_argument('--decoder-panels', type=Path, required=True, help='build_decoder_panels.py panels.jsonl (train tasks)')
    args = ap.parse_args()
    import torch
    out = args.out; (out/'features').mkdir(parents=True, exist_ok=True)
    meta = {r['state_id']: r for r in map(json.loads, open(FEAT/'panels.jsonl'))}
    lora_train = {json.loads(l)['task_id'] for l in open(args.decoder_panels)}
    val_tasks = {m['task_id'] for m in meta.values()} - lora_train
    rows, counts, per_state = [], collections.Counter(), collections.Counter()
    for b in BATCHES:
        if not (LAB/b/'panels.jsonl').exists():
            continue
        for r in map(json.loads, open(LAB/b/'panels.jsonl')):
            if r['distinct_targets'] < MIN_TARGETS or (MAX_PANELS and per_state[r['state']] >= MAX_PANELS):
                continue
            if r['state'] not in meta:
                counts['dropped_no_features'] += 1; continue
            lid = f"{r['state']}-p{r['panel']:02d}"
            k = [x for x in (load(LAB/b/'k3'/'judgments'/f'{lid}.json') or []) if x.get('valid')]
            if not k:
                counts['dropped_missing_label'] += 1; continue
            per_state[r['state']] += 1
            m = meta[r['state']]; calls = [parse_calls(t) for t in r['texts']]
            pos = k[0]['shown_position']; t = equivalence_target(calls, pos)
            rows.append(dict(state_id=lid, base_state_id=r['state'], split='validation' if m['task_id'] in val_tasks else 'train',
                             task_group=m['task_id'], part=b, feature_rows=[m['feature_draws'].index(d) for d in r['draws']],
                             target=t, picked=pos, informative=0 < sum(x > 0 for x in t) < 5))
            counts[f'{b}_panels'] += 1
    (out/'k3').mkdir(exist_ok=True)
    with open(out/'k3'/'panels.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    with open(out/'states.jsonl', 'w') as f:
        for line in open(FEAT/'states.jsonl'):
            f.write(line)
    by_state = collections.defaultdict(list)
    for r in rows:
        by_state[r['base_state_id']].append(r)
    k = 0
    for path in sorted((FEAT/'features').glob('shard*-chunk*.pt')):
        chunk = torch.load(path, map_location='cpu')
        stored = list(chunk['layers']); keep = [stored.index(l) for l in LAYERS]
        panels, states = {}, {}
        for sid, feats in chunk['panels'].items():
            if sid not in by_state:
                continue
            n = feats.shape[0]
            feats = feats.view(n, len(stored), 3, -1)[:, keep].reshape(n, -1)
            states[sid] = chunk['states'][sid].view(len(stored), -1)[keep].clone()
            for r in by_state[sid]:
                panels[r['state_id']] = feats[r['feature_rows']].clone()
        if panels:
            torch.save(dict(layers=list(LAYERS), panels=panels, states=states), out/'features'/f'shard00-chunk{k:04d}.pt'); k += 1
            counts['feature_panels'] += len(panels)
    counts.update(panels=len(rows), states=len(by_state), tasks=len({r['task_group'] for r in rows}), val_tasks=len(val_tasks),
                  train_panels=sum(r['split'] == 'train' for r in rows), informative_k3=sum(r['informative'] for r in rows))
    (out/'summary.json').write_text(json.dumps(dict(counts), indent=1))
    print(json.dumps(dict(counts)))
    assert counts['feature_panels'] == len(rows), 'panels without features'


if __name__ == '__main__':
    main()
