#!/usr/bin/env python3
"""Filter and merge preference pairs into the training corpus `selection_adm_pairs` (no GPU needed).

Runs three stages, each writing a complete corpus directory (joint_pairs.train.jsonl, the two validation panels copied
unchanged from the first pass, an `images` link and an audit):

  1. filtered/             first-pass joint data, keeping pairs whose chosen and rejected responses make the same
                           number of tool calls (unequal counts mostly teach the actor to emit an extra tool call);
  2. merged/               plus the second-pass ADM pairs from step1_build_adm_pairs.py, filtered the same way;
  3. selection_adm_pairs/  only pairs from the actor's own ADM-guided rollouts (drops source 'Piotr').

Every stage keeps the last batch of 32 pairs divisible over the trainer's 2 GPUs by dropping one row if needed, and
re-reads its output to check it.

Usage: python step2_finalize_corpus.py --first-pass <joint data dir> --second-pass <step1_build_adm_pairs output> \\
           --out <new dir> [--drop-for-batch <first-pass id>]
"""
import argparse
import collections
import hashlib
import json
import os
import shutil
from pathlib import Path

# the trainer needs the last batch of 32 pairs to split evenly over 2 GPUs
BATCH, WORLD = 32, 2
PANELS = ('validation-panel-c2.jsonl', 'validation-panel-piotr.jsonl')
# longest prompt + response the trainer has been run with
MAX_SEQ = 27869


def final_batch(n):
    return n - (-(-n // BATCH) - 1) * BATCH


def write_corpus(src, out, lines):
    """Write the train rows; copy the validation panels and link the images of `src`. Returns the rows' sha256."""
    out.mkdir(parents=True, exist_ok=False)
    h = hashlib.sha256()
    with open(out / 'joint_pairs.train.jsonl', 'wb') as g:
        for line in lines:
            g.write(line)
            h.update(line)
    for f in PANELS:
        shutil.copyfile(src / f, out / f)
    os.symlink((src / 'images').resolve(), out / 'images')
    return h.hexdigest()


def count_stops(d, stop):
    """Equal call counts; count pairs where only one side ends the episode."""
    cn = [x['name'] for x in d['chosen']['actions']]
    rn = [x['name'] for x in d['rejected']['actions']]
    assert len(cn) == len(rn), d['id']
    if 'done' in cn and 'done' not in rn:
        stop['stop_chosen'] += 1
    if 'done' in rn and 'done' not in cn:
        stop['continue_chosen'] += 1


def check_images(d, out, checked):
    for i in d['images']:
        p = Path(i['path'])
        p = p if p.is_absolute() else out / p
        if p not in checked:
            checked[p] = hashlib.sha256(p.read_bytes()).hexdigest()
        assert checked[p] == i['sha256'], ('screenshot hash mismatch', d['id'], p)


def write_audit(out, name, audit):
    json.dump(audit, open(out / name, 'w'), indent=2)
    print(json.dumps(audit, indent=2))


def filter_first_pass(data, out, drop_for_batch=None):
    c = collections.Counter()
    kept = []
    for line in open(data / 'joint_pairs.train.jsonl', 'rb'):
        d = json.loads(line)
        c['in'] += 1
        assert d['status'] == 'retained', d['id']
        nc, nr = len(d['chosen']['actions']), len(d['rejected']['actions'])
        assert nc >= 1 and nr >= 1, d['id']
        if nc != nr:
            c['drop_call_count_mismatch'] += 1
            continue
        kept.append((d['id'], line))
    dropped = None
    if final_batch(len(kept)) % WORLD:
        i = len(kept) - 1 if drop_for_batch is None else [k for k, _ in kept].index(drop_for_batch)
        dropped = kept.pop(i)[0]
    sha = write_corpus(data, out, [line for _, line in kept])

    # re-read: equal counts, unique ids, no train/validation task overlap
    ids, groups, stop = set(), set(), collections.Counter()
    for line in open(out / 'joint_pairs.train.jsonl'):
        d = json.loads(line)
        count_stops(d, stop)
        assert d['id'] not in ids
        ids.add(d['id'])
        groups.add(d['task_group'])
        c[f"source_{d['source']}"] += 1
        c[f"type_{d['pair_type']}"] += 1
    val_groups = {json.loads(l)['task_group'] for f in PANELS for l in open(out / f)}
    assert not groups & val_groups, 'train/validation task overlap'
    n = len(ids)
    assert final_batch(n) % WORLD == 0 and c['in'] == n + c['drop_call_count_mismatch'] + (dropped is not None)
    write_audit(out, 'filter-audit.json', dict(
        source=str(data / 'joint_pairs.train.jsonl'), sha256=sha, kept=n, updates=-(-n // BATCH),
        final_batch=final_batch(n), dropped_for_even_final_batch=dropped, **dict(sorted(c.items())), **dict(stop),
        validation_panels='copied unchanged from --data', images=str((data / 'images').resolve())))


def merge_second_pass(pass1, pass2, out):
    key = lambda d: (d['prompt_sha256'], tuple(i['sha256'] for i in d['images']))
    p1_lines = open(pass1 / 'joint_pairs.train.jsonl', 'rb').read().splitlines(keepends=True)
    p1 = [json.loads(l) for l in p1_lines]
    seen = {key(d) for d in p1}
    ids = {d['id'] for d in p1}
    val_groups = {json.loads(l)['task_group'] for f in PANELS for l in open(pass1 / f)}
    c = collections.Counter()
    new = []
    for f in ('joint_pairs.train.jsonl', 'joint_pairs.validation.jsonl'):
        for l in open(pass2 / f):
            d = json.loads(l)
            c['pass2_in'] += 1
            assert d['source'] == 'C2' and d['label_source'].startswith('SelectionARM; executed in C2 pass-2'), d['id']
            assert d['task_group'] not in val_groups, ('pass-2 row in a validation task group', d['id'])
            if d['status'] != 'retained':
                c['drop_not_retained'] += 1
                continue
            if d['terminal_success'] is not True:
                c[f"drop_success_{d['terminal_success']}"] += 1
                continue
            nc, nr = len(d['chosen']['actions']), len(d['rejected']['actions'])
            assert nc >= 1 and nr >= 1, d['id']
            if nc != nr:
                c['drop_call_count_mismatch'] += 1
                continue
            # same prompt and screenshots as a first-pass state
            if key(d) in seen:
                c['drop_state_in_pass1'] += 1
                continue
            if d['prompt_tokens'] + max(len(d['chosen']['token_ids']), len(d['rejected']['token_ids'])) > MAX_SEQ:
                c['drop_longer_than_proven'] += 1
                continue
            seen.add(key(d))
            # first-pass ids repeat for the same task/turn, and the trainer keys its reference cache by id
            d['id'] = 'C2p2:' + d['id'].split(':', 1)[1]
            assert d['id'] not in ids, d['id']
            ids.add(d['id'])
            new.append(d)
    n = len(p1) + len(new)
    dropped = new.pop()['id'] if final_batch(n) % WORLD else None
    sha = write_corpus(pass1, out, p1_lines + [(json.dumps(d, ensure_ascii=False) + '\n').encode() for d in new])

    # re-read: equal call counts, every screenshot hash
    checked, src, stop = {}, collections.Counter(), collections.Counter()
    rows = 0
    for l in open(out / 'joint_pairs.train.jsonl'):
        d = json.loads(l)
        rows += 1
        src['C2p2' if d['id'].startswith('C2p2:') else d['source']] += 1
        count_stops(d, stop)
        check_images(d, out, checked)
    assert rows == len(ids) - (dropped is not None) and rows == n - (dropped is not None)
    assert final_batch(rows) % WORLD == 0
    write_audit(out, 'merge-audit.json', dict(
        pass1=str(pass1), pass2=str(pass2), sha256=sha, rows=rows, updates=-(-rows // BATCH),
        final_batch=final_batch(rows), rows_by_source=dict(src), dropped_for_even_final_batch=dropped,
        screenshots_hashed=len(checked), **dict(sorted(c.items())), **dict(stop),
        validation_panels='copied unchanged from --pass1'))


def keep_onpolicy(src_dir, out):
    kept, c = [], collections.Counter()
    for l in open(src_dir / 'joint_pairs.train.jsonl', 'rb'):
        d = json.loads(l)
        if d['source'] == 'Piotr':
            c['drop_piotr'] += 1
            continue
        assert d['source'] == 'C2' and d['label_source'].startswith('SelectionARM; executed in'), d['id']
        kept.append(l)
    dropped = json.loads(kept.pop())['id'] if final_batch(len(kept)) % WORLD else None
    sha = write_corpus(src_dir, out, kept)

    # re-read: unique ids, equal call counts, every screenshot hash
    checked, ids, src, stop = {}, set(), collections.Counter(), collections.Counter()
    for l in open(out / 'joint_pairs.train.jsonl'):
        d = json.loads(l)
        assert d['id'] not in ids, d['id']
        ids.add(d['id'])
        assert d['source'] == 'C2' and d['status'] == 'retained' and d['terminal_success'] is True, d['id']
        src['C2p2' if d['id'].startswith('C2p2:') else 'C2'] += 1
        count_stops(d, stop)
        check_images(d, out, checked)
    n = len(ids)
    assert final_batch(n) % WORLD == 0
    write_audit(out, 'onpolicy-audit.json', dict(
        src=str(src_dir), sha256=sha, rows=n, updates=-(-n // BATCH), final_batch=final_batch(n),
        rows_by_source=dict(src), dropped_for_even_final_batch=dropped, screenshots_hashed=len(checked),
        **dict(c), **dict(stop), validation_panels='copied unchanged from --src'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--first-pass', type=Path, required=True, help='first-pass joint data directory')
    ap.add_argument('--second-pass', type=Path, required=True, help='step1_build_adm_pairs.py output')
    ap.add_argument('--out', type=Path, required=True, help='new directory; the corpus is <out>/selection_adm_pairs')
    ap.add_argument('--drop-for-batch', help='first-pass id to drop for an even final batch instead of the last kept row')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    filter_first_pass(a.first_pass, a.out / 'filtered', a.drop_for_batch)
    merge_second_pass(a.out / 'filtered', a.second_pass, a.out / 'merged')
    keep_onpolicy(a.out / 'merged', a.out / 'selection_adm_pairs')


if __name__ == '__main__':
    main()
