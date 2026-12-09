"""Freeze matched tasks/checkpoints before any model evaluation."""
from adm_text_envs.config import load_config
import os
from pathlib import Path
import sys
import time
import subprocess
import yaml
from common import *
from adm_text_envs.core import json_hash
from adm_text_envs.environments import reserved_for_pilot
from adm_text_envs.reference import validate_method


def main():
    compute_only();check_freeze()
    # Validate the exact source revision immediately before freezing it.
    subprocess.run([sys.executable,'-m','compileall','-q',str(HERE)],check=True)
    assert read(TRAIN/'completion-audit.json')['passed']
    assert read(TRAIN/'parallel/workflow.json')['status']=='complete'
    cfg=load_config((ROOT/'configs/experiment-webshop30.yaml').read_text())
    validate_method(cfg)
    cfg.update(storage=str(RUN),seeds=[42],strategies=list(METHODS),actor_token_logging='vllm-exact-ids-v1')
    tasks={}; origins={}; checkpoints={};deployment_tasks={}
    for env in ENVS:
        old=ASSETS/'runs/pilot-v3-sol-nativecmd'/env/'qwen35/pilot/42/manifest.json'
        original=read(old);deployment_tasks[env]=original['tasks'][:5]
        if SCOPE=='pilot':tasks[env]=original['tasks']
        else:tasks[env]=read(RUN/'preparation'/(env+'-tasks.json'))
        expected=50 if SCOPE=='pilot' else 134 if env=='alfworld_text' else 500
        assert len(tasks[env])==expected
        if SCOPE=='pilot':assert all(x['split']=='pilot' and reserved_for_pilot(x['group_id']) for x in tasks[env])
        else:assert all(x['split']==('valid_unseen' if env=='alfworld_text' else 'test') for x in tasks[env])
        groups={x['group_id'] for x in tasks[env]};ids={x['task_id'] for x in tasks[env]}
        assert len(ids)==expected
        records=read(SOURCE/'datasets/round0-5000'/env/'records.json')
        overlap=groups & {x['group_id'] for x in records}
        if SCOPE=='pilot' or env=='alfworld_text':assert not overlap
        assert not ids & {x['task_id'] for x in records}
        assert not {x['task_id'] for x in deployment_tasks[env]} & {x['task_id'] for x in records}
        assert sum(x['partition']=='train' for x in records)==5000
        assert sum(x['partition']=='development' for x in records)==500
        task_source=old if SCOPE=='pilot' else RUN/'preparation'/(env+'-tasks.json')
        origins[env]={'path':str(task_source),'sha256':digest(task_source),'task_manifest_hash':json_hash(tasks[env]),
                      'training_development_task_overlap':0,'training_development_group_overlap':len(overlap),
                      'note':'Official WebShop uses goal-index splits; shared product groups are reported, not filtered.'}
        if SCOPE=='official':origins[env]['official_source']=read(RUN/'preparation'/(env+'-source.json'))
        folder=TRAIN/'research'/env;sft=read(folder/'sft-result.json')
        p=folder/'sft-adapter/adapter_model.safetensors';assert digest(p)==sft['adapter_sha256']
        checkpoints[env]={'sft':{'path':str(p),'sha256':sft['adapter_sha256'],'bytes':p.stat().st_size}}
    study={'id':RUN.name,'created_at':time.time(),'preparation_job':os.environ['SLURM_JOB_ID'],
           'seed':42,'scope':SCOPE,'tasks_per_environment':{env:len(rows) for env,rows in tasks.items()},'smoke_prefix_tasks':5,'methods':list(METHODS),
           'config':cfg,'tasks':tasks,'deployment_tasks':deployment_tasks,'task_sources':origins,'checkpoints':checkpoints,
           'evaluation_sources':{p.name:digest(p) for p in HERE.iterdir() if p.suffix in {'.py','.sh'}},
           'inference':{'actor_vllm_memory_fraction':.60,'actor_execution':'graph',
                        'selector_backend':'transformers-bf16-sdpa','selector_max_new_tokens':32,
                        'selector_enable_thinking':False,'selector_json_grammar':False,
                        'invalid_selection_policy':'candidate_1_with_explicit_fallback_log'},
           'primary_comparison':'paired native task success versus Greedy',
           'heldout_evaluation':SCOPE=='official','historical_episode_reuse':False}
    assert not (RUN/'study.json').exists(), 'Do not replace a frozen evaluation study'
    save(RUN/'study.json',study)
    (RUN/'jobs').mkdir(exist_ok=True)
    print({'prepared':True,'planned_episodes':sum(len(rows) for rows in tasks.values())*len(METHODS),'run':str(RUN)},flush=True)


if __name__=='__main__':main()
