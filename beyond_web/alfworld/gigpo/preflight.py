"""Early native-environment and API checks while weights are staged (no GPU needed)."""
from alf_common import *
from adm_text_envs.environments import alf_task_manifest
from adm_text_envs.iterative_data import partition
compute_only()
base=read(BASE/'study.json');tasks=base['tasks']['alfworld_text'];assert len(tasks)==134
training=alf_task_manifest(ROOT,'alfworld_text','train');counts={lane:sum(partition(t['group_id'],{'development_group_modulus':10,'development_group_bucket':1})==lane for t in training) for lane in ('train','development')}
pilot=base['deployment_tasks']['alfworld_text'][0]
env=original.environment()
try:
    obs=env.reset(pilot,42);text,_=prompt(obs,[])
    assert obs.actions and obs.task and obs.text in text
    action=next(a for a in obs.actions if a!='help');next_obs,reward,done,info=env.step(action)
    assert not info['invalid'];print(json.dumps({'native_environment_passed':True,'initial_admissible_actions':len(obs.actions),'training_task_counts':counts}),flush=True)
finally:env.close()
from adm_text_envs.core import load_credentials
load_credentials();assert os.environ.get('OPENAI_API_KEY')
import requests
r=requests.post('https://api.openai.com/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY']},json={'model':'gpt-6.1-sol','messages':[{'role':'user','content':'Reply OK.'}],'max_completion_tokens':2048},timeout=(15,180))
print(json.dumps({'teacher_http_status':r.status_code}),flush=True)
assert r.ok,'Teacher credential preflight failed'
data=r.json();assert data.get('choices') and data['choices'][0]['message'].get('content')
save(RUN/'preflight.json',{'passed':True,'training_tasks':counts,'job':os.environ['SLURM_JOB_ID'],'teacher_probe_usage':data.get('usage')})
