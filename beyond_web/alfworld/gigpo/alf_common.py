"""Isolated ALFWorld GiGPO study: official task identities, native actor prompt."""
import json, os, sys, time, csv, io
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'shared'));sys.path.insert(0,str(HERE))
from adm_text_envs.layout import CORE as ROOT, source, relname
from adm_text_envs.runtime import ARTIFACTS, evaluation_run, ASSETS, MODELS, QWEN35_MODEL, BIND, SLURM_PARTITION, slurm_account_args, slurm_partition_args
from adm_text_envs.adm_training.common import read,save,digest,compute_only,validate_shared
from adm_text_envs.core import Observation,json_hash,stable_seed,append_jsonl
from adm_text_envs.providers import GPTSelector as BaseGPTSelector,post_json,ContextWindowExceeded
from adm_text_envs.reference import integration,selection_messages,teacher_payload
from adm_text_envs.environments import ALFWorldText
from adm_text_envs.actors import ActorSpec,text_messages
from upstream.alfworld_prompt import ALFWORLD_TEMPLATE,ALFWORLD_TEMPLATE_NO_HIS
from upstream.projection import alfworld_projection
RUN=ARTIFACTS/'alfworld-gigpo'
SCRATCH=RUN/'runtime'
ACTOR=str(MODELS/'actor-screening/gigpo-alfworld')
ACTOR_ID='langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld'
MODEL=QWEN35_MODEL
METHODS=('greedy','sol5','arm5')
ENVS=('alfworld_text',)
TERMINAL={'completed','context_exhausted'}
BASE=evaluation_run('official')

def verify():
    compute_only();study=read(RUN/'study.json')
    amendment=RUN/'amendments/qwen-data-transfer-v1/manifest.json'
    changes=read(amendment)['files'] if amendment.exists() else {}
    amendment2=RUN/'amendments/same-tasks-new-gigpo-v2/manifest.json'
    second=read(amendment2) if amendment2.exists() else {}
    third_path=RUN/'amendments/reduced-data-v3/manifest.json'
    third=read(third_path) if third_path.exists() else {}
    fourth_path=RUN/'amendments/project-runtime-v4/manifest.json'
    fourth=read(fourth_path) if fourth_path.exists() else {}
    fifth_path=RUN/'amendments/local-checkpoints-v5/manifest.json'
    fifth=read(fifth_path) if fifth_path.exists() else {}
    for name,sha in fifth.get('added_files',{}).items():assert digest(source(name))==sha
    for name,sha in study['source_hashes'].items():
        if name in changes:
            change=changes[name];assert change['original_sha256']==sha
            assert digest(amendment.parent/'original'/Path(name).name)==sha
            sha=change['current_sha256']
        if name in second.get('files',{}):
            change=second['files'][name];assert change['previous_sha256']==sha
            assert digest(amendment2.parent/'previous'/Path(name).name)==sha
            sha=change['current_sha256']
        if name in third.get('files',{}):
            change=third['files'][name];assert change['previous_sha256']==sha
            assert digest(third_path.parent/'previous'/Path(name).name)==sha
            sha=change['current_sha256']
        if name in fourth.get('files',{}):
            change=fourth['files'][name];assert change['previous_sha256']==sha
            assert digest(fourth_path.parent/'previous'/Path(name).name)==sha
            sha=change['current_sha256']
        if name in fifth.get('files',{}):
            change=fifth['files'][name];assert change['previous_sha256']==sha
            assert digest(fifth_path.parent/'previous'/Path(name).name)==sha
            sha=change['current_sha256']
        assert digest(source(name))==sha,'Changed source: '+name
    assert digest(BASE/'study.json')==study['base_sha256']
    assert read(RUN/'model-verified.json')['revision']==study['model_revision']
    if second:
        path=amendment2.parent/'matched-tasks.json';assert digest(path)==second['matched_tasks_sha256']
        study=dict(study,training_tasks=read(path),training_protocol=second['protocol'],training_manifest_sha256=second['matched_tasks_sha256'])
    return study

def verify_prepared(mode):
    verify();r=read(RUN/mode/'prepared.json');assert r['passed']
    for name,sha in r['files'].items():assert digest(RUN/mode/name)==sha
    return r

class Environment(ALFWorldText):
    def observation(self,obs):
        obs.actions=list(self.info.get('admissible_commands',[[]])[0]);return obs
    def reset(self,record,seed):return self.observation(super().reset(record,seed))
    def step(self,action):
        obs,r,d,i=super().step(action);return self.observation(obs),r,d,i

def prompt(obs,history):
    actions='\n '.join("'"+a+"'" for a in obs.actions if a!='help')
    if not history:return ALFWORLD_TEMPLATE_NO_HIS.format(current_observation=obs.text,admissible_actions=actions),False
    recent=history[-2:];start=len(history)-len(recent)
    memory='\n'.join(f"[Observation {start+j+1}: '{r['observation']['text']}', Action {start+j+1}: '{r['action']}']" for j,r in enumerate(recent))
    return ALFWORLD_TEMPLATE.format(task_description=obs.task,step_count=len(history),history_length=len(recent),action_history=memory,current_step=len(history)+1,current_observation=obs.text,admissible_actions=actions),False

def candidate(raw):
    actions,valid=alfworld_projection([raw],[[]])
    return {'thought':integration.split_response(raw)['thought'],'action':actions[0],'parsed':bool(valid[0]),'raw':raw}

def selected(row):
    n=row['selection'];assert type(n)is int and 1<=n<=len(row['candidates'])
    action=row['candidates'][n-1]['action'];assert action==row['action'];return action

def history_for_selector(rows):
    return [{'text':r['observation']['text'],'action':r['action'],'thought':r['candidates'][r['selection']-1]['thought']} for r in rows[-2:]]

def generation_parameters(method,task_id,step,index,rollout_index=0):
    assert method in METHODS
    seed=stable_seed(42,task_id,step) if rollout_index==0 else stable_seed(42,task_id,step,'training-rollout',rollout_index)
    if method!='greedy':seed=integration.candidate_seed(seed,task_id,step,index)
    return parameters(method=='greedy',seed)

def parameters(greedy,seed):
    return {'model':ACTOR_ID,'temperature':0 if greedy else .7,'top_p':1 if greedy else .9,'top_k':-1,'n':1,'max_tokens':4096,'seed':seed}

# The shared actor interface (adm_text_envs.actors): only these inputs differ from the Qwen3.5-4B actor.
SPEC=ActorSpec('gigpo-alfworld',prompt,text_messages,lambda message:candidate(message.get('content') or ''),parameters)

def teacher_config():return read(RUN/'study.json')['teacher_config']

class GPTSelector(BaseGPTSelector):
    def select(self,obs,history,candidates):
        key=json_hash(teacher_payload(self.config,selection_messages(obs,history,candidates)))
        pending=self.cache/(key+'.pending')
        cached=self.cache/(key+'.json')
        if not cached.exists():
            assert not pending.exists(),'Unresolved paid selection; manual inspection needed'
            save(pending,{'job':os.environ['SLURM_JOB_ID'],'at':time.time(),'request_hash':key})
        index,meta=super().select(obs,history,candidates)
        if pending.exists() and cached.exists():pending.unlink()
        assert not meta.get('fallback'),'Teacher parse failure; do not execute fallback'
        return index,meta

original=SimpleNamespace(prompt=prompt,signature=lambda o:json_hash(o.to_dict()),environment=lambda:Environment(ROOT,RUN,50),MODELS={'gigpo':{'id':ACTOR_ID,'path':ACTOR}})
