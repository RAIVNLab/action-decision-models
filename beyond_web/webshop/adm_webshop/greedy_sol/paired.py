"""Isolated, frozen GiGPO Greedy / Sol-of-five official-test comparison."""
import argparse
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
from adm_text_envs.layout import CORE as ROOT, source, relname
from adm_text_envs.runtime import ARTIFACTS
ACTOR_DIR = source('adm_webshop/gigpo_actor')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ACTOR_DIR))
import actor
from adm_text_envs.adm_training.common import read, save, digest, compute_only
from adm_text_envs.core import Observation, json_hash, stable_seed, append_jsonl
from adm_text_envs.providers import GPTSelector, post_json, ContextWindowExceeded
from adm_text_envs.reference import integration, selection_messages

RUN = ARTIFACTS/'webshop-greedy-sol'
ASSETS = actor.ASSETS
METHODS = ('greedy', 'sol5')
TERMINAL = actor.TERMINAL


def hashes():
    files = list(HERE.glob('*.py')) + [HERE/'job.sh', HERE/'README.md']
    files += [p for p in (HERE/'upstream').iterdir() if p.is_file()]
    result = actor.source_hashes()
    result.update({relname(p):digest(p) for p in files})
    # The two vendored rendering modules are now this repository's web/openwebrl copies.
    for name in ('adm_text_envs/reference.py', 'adm_text_envs/core.py', 'configs/teacher.lock.json',
                 '../../web/openwebrl/adm/inference.py',
                 '../../web/openwebrl/adm/selection_prompt.py'):
        result[name] = digest(source(name))
    return result


def verify():
    compute_only()
    study = read(RUN/'study.json')
    for name, expected in study['source_hashes'].items():
        assert digest(source(name)) == expected, 'Source changed: '+name
    assert len(study['tasks']) == 500
    assert [r['index'] for r in study['tasks']] == list(range(500))
    assert all(r['split']=='test' for r in study['tasks'])
    model = study['models']['gigpo']
    for name, expected in study['model_metadata'].items():
        assert digest(Path(model['path'])/name) == expected, 'Model metadata changed: '+name
    for entry in study['verified_weight_sizes']:
        assert (Path(model['path'])/entry['name']).stat().st_size == entry['bytes']
    return study


def history_for_selector(history):
    # Same two-step public history window as the actor; no hidden environment info.
    return [{'text':r['observation']['text'], 'action':r['action'],
             'thought':r['candidates'][r['selection']-1]['thought']} for r in history[-2:]]


candidate = actor.candidate


def selected(row):
    choice = row['selection']
    assert type(choice) is int and 1 <= choice <= len(row['candidates'])
    action = row['candidates'][choice-1]['action']
    assert row['action'] == action, 'Selection must execute an offered action unchanged'
    return action


def generation_parameters(method, task_id, step, index):
    assert method in METHODS
    seed = stable_seed(42, task_id, step)
    if method == 'sol5':
        seed = integration.candidate_seed(seed, task_id, step, index)
    return actor.parameters(method=='greedy', seed)


def teacher_config():
    base = read(actor.OFFICIAL/'study.json')['config']
    cfg = {k:base[k] for k in ('teacher_model','teacher_max_output_tokens','pricing_usd_per_million')}
    cfg['storage'] = str(RUN)
    return cfg

# Keep this directory's worker/report first on sys.path, ahead of gigpo_actor.
sys.path.insert(0, str(HERE))
