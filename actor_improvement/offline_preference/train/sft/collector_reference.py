#!/usr/bin/env python3
"""Reference token ids and image hashes for every corpus row, from the collector's own loader.

../../collect_adm_rollouts.py and slime/utils/processing_utils.py in ../../../../web are the collector's code at
OpenWebRL@1065034 (openwebrl/arm_c2.py there); load_training_example is unchanged.

Usage: python collector_reference.py --openwebrl-repo <repo>/web --actor <OpenWebRL-4B-SFT> --data <training.jsonl> --out <her_reference.jsonl>
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
import os
import sys

# the collector (load_training_example)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..'))
lines, processor = None, None


def ids_sha(ids):
    import numpy as np
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def pixel_sha(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def one(index):
    import torch
    from collect_adm_rollouts import load_training_example
    torch.set_num_threads(1)
    row = json.loads(lines[index])
    ex = load_training_example(row, processor)
    ids, labels = ex['input_ids'][0].tolist(), ex['labels'][0].tolist()
    sup = [i for i, v in enumerate(labels) if v != -100]
    start = len(row['prompt_token_ids'])
    assert sup == list(range(start, len(ids))) and labels[start:] == ids[start:], index
    return dict(index=index, n_tokens=len(ids), prompt_len=start, input_ids_sha=ids_sha(ids),
                image_grid_thw=ex['image_grid_thw'].tolist(), pixel_shape=list(ex['pixel_values'].shape),
                pixel_sha=pixel_sha(ex['pixel_values']), keys=sorted(ex))


def main():
    global lines, processor
    p = argparse.ArgumentParser()
    p.add_argument('--openwebrl-repo', required=True)
    p.add_argument('--actor', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    WT, ACTOR = os.path.realpath(a.openwebrl_repo), a.actor
    C = dict(data=a.data)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import collect_adm_rollouts, slime.utils.processing_utils
    assert slime.utils.processing_utils.__file__.startswith(WT)
    head = {m.__name__: hashlib.sha256(open(m.__file__, 'rb').read()).hexdigest()[:12]
            for m in (collect_adm_rollouts, slime.utils.processing_utils)}
    data = open(C['data'], 'rb').read()
    lines = [l for l in data.decode().splitlines() if l.strip()]
    import transformers
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(ACTOR, local_files_only=True)
    print(f'transformers {transformers.__version__}; processor {type(processor).__name__}; worktree {head}', flush=True)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    done = 0
    with Pool(workers) as pool, open(a.out + '.tmp', 'w') as f:
        for rec in pool.imap(one, range(len(lines)), chunksize=8):
            f.write(json.dumps(rec) + '\n')
            done += 1
            if done % 1000 == 0:
                print('done', done, flush=True)
    os.replace(a.out + '.tmp', a.out)
    print(f'HER_REFERENCE OK rows={done} -> {a.out}')


if __name__ == '__main__':
    main()
