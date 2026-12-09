#!/usr/bin/env python3
"""Write the filtered-SFT corpus as a LlamaFactory pre-tokenized dataset, using the collector's exact token ids.

Usage: python build_tokenized_filtered.py --corpus adm --data <training.jsonl> --her-reference <collector_reference output> --out-dir <dir> --yaml <rendered training yaml>
"""
from collections import Counter
from datetime import datetime, timezone
import glob
import hashlib
import json
from multiprocessing import Pool
import os
import shutil

import yaml

IM_END, NL = 151645, 198
G = {}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def one(i):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    row = json.loads(G['lines'][i])
    raw = open(row['source'], 'rb').read()
    assert sha_bytes(raw) == row['source_sha256'], i
    cap = json.loads(raw)
    t = cap['raw_candidates'][row['selected_index']]['response_token_ids']
    t = json.loads(t) if isinstance(t, str) else t
    assert t[-2:] == [IM_END, NL], i
    P = row['prompt_token_ids']
    ids = P + t
    labels = [-100] * len(P) + t
    # absolute: training runs from another directory than the corpus
    images = [os.path.abspath(im['path']) for im in cap['images']]
    her = G['her'][i]
    assert her['input_ids_sha'] == sha_bytes(np.asarray(ids, dtype=np.int64).tobytes()), (i, 'ids != her')
    assert her['prompt_len'] == len(P) and her['n_tokens'] == len(ids), (i, 'lengths != her')
    mm = G['template'].mm_plugin.get_mm_inputs(images, [], [], [len(images)], [0], [0], [ids], G['processor'])
    grid = mm['image_grid_thw'].tolist()
    assert grid == row['image_grid_thw'] == her['image_grid_thw'], (i, 'grid', grid)
    pads = sum(x == G['image_pad'] for x in ids)
    assert pads == sum(a * b * c for a, b, c in grid) // G['merge'] ** 2, (i, 'image pads', pads, grid)
    assert G['video_pad'] not in ids, i
    pix = her['pixel_sha'] == sha_bytes(mm['pixel_values'].detach().float().contiguous().numpy().tobytes())
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels, images=images, videos=None,
                audios=None), dict(n=len(ids), images=len(images), pix=pix, P=len(P))


def write_arrow(path, features):
    from datasets.arrow_writer import ArrowWriter
    with Pool(G['workers']) as pool, ArrowWriter(features=features, path=path) as writer:
        for k, (rec, st) in enumerate(pool.imap(one, range(len(G['lines'])), chunksize=8)):
            writer.write(rec)
            G['stats'].append(st)
            if (k + 1) % 1000 == 0:
                print('built', k + 1, flush=True)
        writer.finalize()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', required=True, help='corpus name recorded in tokenized_pass.json')
    p.add_argument('--data', required=True, help='collector training.jsonl')
    p.add_argument('--her-reference', required=True, help='collector_reference.py output')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--yaml', required=True, help='training yaml (processor and template settings)')
    a = p.parse_args()
    corpus, DATA, D, HER, YAML = a.corpus, a.data, a.out_dir, a.her_reference, a.yaml
    from datasets import Dataset, DatasetDict, Features, Sequence, Value
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    args = yaml.safe_load(open(YAML))
    out = os.path.join(D, 'tokenized')
    args.update(deepspeed=None, bf16=False, enable_liger_kernel=False, report_to='none', overwrite_output_dir=True,
                output_dir=os.path.join(os.environ.get('TMPDIR', '/tmp'), 'lf_out'))
    model_args, data_args, _, _, _ = get_train_args(args)
    tm = load_tokenizer(model_args)
    tok, processor = tm['tokenizer'], tm['processor']
    template = get_template_and_fix_tokenizer(tok, data_args)
    data = open(DATA, 'rb').read()
    lines = [l for l in data.decode().splitlines() if l.strip()]
    N = len(lines)
    her = {r['index']: r for r in map(json.loads, open(HER))}
    assert len(her) == N, (len(her), N)
    G.update(lines=lines, her=her, template=template, processor=processor, stats=[],
             image_pad=tok.convert_tokens_to_ids('<|image_pad|>'), video_pad=tok.convert_tokens_to_ids('<|video_pad|>'),
             merge=processor.image_processor.merge_size, workers=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    print(f'template {data_args.template}; image_max_pixels {model_args.image_max_pixels} min {model_args.image_min_pixels};'
          f' image_pad {G["image_pad"]} merge {G["merge"]}; -> {out}', flush=True)
    features = Features(input_ids=Sequence(Value('int64')), attention_mask=Sequence(Value('int64')),
                        labels=Sequence(Value('int64')), images=Sequence(Value('string')), videos=Value('null'),
                        audios=Value('null'))
    tmp_arrow = os.path.join(os.environ.get('TMPDIR', '/tmp'), f'{corpus}_train.arrow')
    write_arrow(tmp_arrow, features)
    ds = Dataset.from_file(tmp_arrow)
    st = G['stats']
    assert len(ds) == len(st) == N, (len(ds), len(st))
    for k in range(len(ds)):
        assert ds[k]['input_ids'] == json.loads(lines[k])['prompt_token_ids'] + ds[k]['labels'][st[k]['P']:]
    if os.path.exists(out):
        shutil.rmtree(out)
    DatasetDict(train=ds).save_to_disk(out, num_shards={'train': 1})
    files = sorted(glob.glob(os.path.join(out, '**', '*'), recursive=True))
    stamp = dict(corpus=corpus, utc=datetime.now(timezone.utc).isoformat(), job=os.environ.get('SLURM_JOB_ID'), rows=len(ds),
                 tokenized_path=out, source_sha256=sha_bytes(data), her_reference_sha256=sha_bytes(open(HER, 'rb').read()),
                 files={os.path.relpath(f, out): sha_bytes(open(f, 'rb').read()) for f in files if os.path.isfile(f)})
    json.dump(stamp, open(os.path.join(D, 'tokenized_pass.json'), 'w'), indent=2)
    n = len(st)
    print(f'rows {n}; max tokens {max(s["n"] for s in st)}; mean {sum(s["n"] for s in st) / n:.0f}; '
          f'images per row {sorted(Counter(s["images"] for s in st).items())}; '
          f'supervised tokens {sum(s["n"] - s["P"] for s in st):,}')
    print(f'pixel_values bit-identical to the reference environment: {sum(s["pix"] for s in st)}/{n} (not gated)')
    print(f'TOKENIZED PASS: ALL {n} rows: input_ids == her load_training_example (sha), labels = -100 on her prompt + '
          f'her response ids, LlamaFactory image_grid_thw == hers, <|image_pad|> count == grid; saved to {out}')


if __name__ == '__main__':
    main()
