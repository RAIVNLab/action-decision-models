"""Isolated GiGPO full-catalog selector study; historical sources remain frozen."""
from adm_text_envs.runtime import resolve_path, ARTIFACTS
import sys
from pathlib import Path
from adm_text_envs.layout import CORE as ROOT, source, relname, pythonpath
OLD=source('adm_webshop/greedy_sol')
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(OLD))
from paired import *
BASE_RUN=RUN
HERE=Path(__file__).resolve().parent
RUN=ARTIFACTS/'webshop-gigpo'
SCRATCH=ASSETS/'selector-training'/RUN.name
MODEL=resolve_path('${ADM_QWEN35_MODEL}')
ACTOR=actor.MODELS['gigpo']['path']
ENVS=('webshop',)
from adm_text_envs.adm_training.common import validate_shared, choose_records

def verify():
    compute_only()
    study=read(RUN/'study.json')
    amendment=RUN/'runtime-amendments.json'
    overrides=read(amendment)['files'] if amendment.exists() else {}
    for name,sha in study['source_hashes'].items():
        if name in overrides:
            assert overrides[name]['original_sha256']==sha
            sha=overrides[name]['current_sha256']
        assert digest(source(name))==sha, 'Source changed: '+name
    return study

def check_freeze():
    verify()

def verify_prepared(mode):
    verify()
    receipt=read(RUN/mode/'prepared.json')
    assert receipt['passed'] and receipt['mode']==mode
    for name,sha in receipt['files'].items():
        assert digest(RUN/mode/name)==sha, 'Prepared data changed: '+name
    return receipt

def teacher_config():
    cfg=read(BASE_RUN/'study.json')['teacher_config'].copy()
    cfg['storage']=str(RUN)
    return cfg
