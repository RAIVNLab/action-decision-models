#!/usr/bin/env python3
"""Shared helpers of the DPO / RPO trainer (train_dpo_rpo_ddp.py).

The shared helpers of the original training scripts, unchanged. REPO is the web/ OpenWebRL tree
(JOINT_REPO, default ../../../../web); make_example needs it on PYTHONPATH for slime.
"""
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random

REPO = Path(os.environ.get('JOINT_REPO') or Path(__file__).resolve().parents[4] / 'web')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024): h.update(block)
    return h.hexdigest()


def encoded(value): return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n'); tmp.replace(path)


def read_rows(path):
    with Path(path).open() as stream: return [json.loads(line) for line in stream]


def lr_factor(seen, total, warmup=512):
    if not 0 < warmup < total or not 0 < seen <= total:
        raise ValueError('Invalid exposure-based schedule')
    if seen <= warmup: return seen / warmup
    # Half of a full cosine, so the endpoint is exactly half the peak LR.
    return .5 * (1 + math.cos(math.pi * (seen - warmup) / (2 * (total - warmup))))


def training_order(rows, seed=42):
    """Shuffle within sources and interleave at natural retained proportions."""
    groups = defaultdict(list)
    for i, row in enumerate(rows): groups[row['source']].append(i)
    rng = random.Random(seed)
    for source in sorted(groups): rng.shuffle(groups[source])
    tickets = [( (k + .5) / len(items), source, index)
               for source, items in sorted(groups.items()) for k, index in enumerate(items)]
    return [index for _, _, index in sorted(tickets)]


def make_example(row, processor, branch='chosen'):
    import torch
    from PIL import Image
    from slime.utils.processing_utils import build_processor_kwargs
    images = []
    for item in row['images']:
        if digest(item['path']) != item['sha256']: raise ValueError('Screenshot hash changed')
        with Image.open(item['path']) as im: images.append(im.convert('RGB'))
    features = processor(text=[row['prompt']], **build_processor_kwargs({'images':images}))
    prefix = features['input_ids'][0]
    if hasattr(prefix, 'tolist'): prefix = prefix.tolist()
    if len(prefix) != row['prompt_tokens'] or hashlib.sha256(encoded(prefix).encode()).hexdigest() != row['prompt_token_sha256']:
        raise ValueError(f"Expanded prompt differs: {row['id']}")
    if features['image_grid_thw'].tolist() != row['image_grid_thw']: raise ValueError('Image grid mismatch')
    target = row[branch]['token_ids']
    if processor.tokenizer.decode(target, skip_special_tokens=False) != row[branch]['text']:
        raise ValueError('Response token/text mismatch')
    if len(prefix) + len(target) > 32768: raise ValueError('Context overflow')
    ids = torch.tensor([prefix + target], device='cuda', dtype=torch.long)
    tensors = {k:v.to('cuda') for k,v in features.items()
               if k not in ('input_ids','attention_mask') and isinstance(v,torch.Tensor)}
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), **tensors), len(prefix), len(target)


def token_logps(model, example, full_logits=False):
    """Causal response positions only; log-softmax arithmetic is FP32."""
    import torch
    inputs, prefix, count = example
    positions = torch.arange(prefix-1, prefix+count-1, device='cuda')
    output = model(**inputs, logits_to_keep=0 if full_logits else positions, use_cache=False)
    logits = output.logits[:, positions] if full_logits else output.logits
    if logits.shape[1] != count: raise ValueError('Prediction/target alignment failure')
    targets = inputs['input_ids'][:,prefix:]
    parts = []
    for start in range(0,count,32):
        chunk = logits[:,start:start+32].float()
        labels = targets[:,start:start+32]
        parts.append(chunk.gather(-1,labels.unsqueeze(-1)).squeeze(-1) - chunk.logsumexp(-1))
    return torch.cat(parts,dim=1).squeeze(0)


def language_targets(model):
    suffixes = {'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}
    names = [name for name, _ in model.named_modules()
             if name.startswith('model.language_model.layers.') and name.rsplit('.', 1)[-1] in suffixes]
    if not names or any('visual' in name for name in names):
        raise ValueError('Language-only LoRA target discovery failed')
    return names
