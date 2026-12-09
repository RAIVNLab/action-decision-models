"""Frozen seed-42 pilot evaluation; authoritative outputs stay on project."""
from adm_text_envs.runtime import resolve_path, evaluation_run
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from adm_text_envs.adm_training.common import RUN as TRAIN, SOURCE, check_freeze, digest, read, save

HERE=Path(__file__).resolve().parent
SCOPE=os.environ.get('ADM_EVALUATION_SCOPE','pilot')
assert SCOPE in ('pilot','official')
RUN=evaluation_run(SCOPE)
ASSETS=Path(resolve_path('${ADM_ASSETS}'))
ENVS=('alfworld_text','webshop')
METHODS=('greedy','arm5')
LABELS={'greedy':'Greedy','arm5':'SelectionADM of 5'}
TERMINAL={'completed','context_exhausted'}


def compute_only():
    assert os.environ.get('SLURM_JOB_ID'), 'Use a Slurm allocation'


def verify():
    check_freeze()
    study=read(RUN/'study.json')
    for name,sha in study['evaluation_sources'].items():
        assert digest(HERE/name)==sha, 'Evaluation code changed: '+name
    for env in ENVS:
        for name,record in study['checkpoints'][env].items():
            # Full checksums are verified at preparation and model service startup.
            assert Path(record['path']).stat().st_size==record['bytes']
    assert study['seed']==42 and study['scope']==SCOPE
    assert study['tasks_per_environment']==({'alfworld_text':50,'webshop':50} if SCOPE=='pilot' else {'alfworld_text':134,'webshop':500})
    assert study['config']['benchmarks']['webshop']['max_steps']==30
    return study


def state_signature(obs):
    value=obs.to_dict() if hasattr(obs,'to_dict') else dict(obs)
    value=dict(value,images=[digest(p) for p in value['images']])
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def valid_choice(choice,candidates):
    if type(choice) is not int or not 0<=choice<len(candidates):
        raise ValueError('Selector did not return an offered candidate index')
    return candidates[choice]['action']
