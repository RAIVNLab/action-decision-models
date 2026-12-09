"""Model checksum, task split and source-sealing preflight (no GPU needed)."""
from alf_common import *
from adm_text_envs.environments import alf_task_manifest
from adm_text_envs.iterative_data import partition
from adm_text_envs.collection_policy import ordered_tasks
compute_only()
if (RUN/'study.json').exists():verify();sys.exit(0)
metadata=read(HERE/'model-metadata.json');assert read(HERE/'download-complete.json')['complete']
checked={}
for entry in metadata['siblings']:
    name=entry['rfilename'];p=Path(ACTOR)/name
    if not p.exists():continue
    assert p.stat().st_size==entry['size']
    sha=digest(p)
    if entry.get('lfs'):assert sha==entry['lfs']['sha256'], 'Model checksum mismatch: '+name
    checked[name]={'sha256':sha,'bytes':p.stat().st_size}
assert len([n for n in checked if n.endswith('.safetensors')])==4
save(RUN/'model-verified.json',{'passed':True,'revision':metadata['sha'],'files':checked})
base=read(BASE/'study.json');test=base['tasks']['alfworld_text'];pilot=base['deployment_tasks']['alfworld_text'][:1]
assert len(test)==134 and all(t['split']=='valid_unseen' for t in test)
train=ordered_tasks(alf_task_manifest(ROOT,'alfworld_text','train'),42,0)
split={'development_group_modulus':10,'development_group_bucket':1}
for t in train:t['partition']=partition(t['group_id'],split)
assert all(t['split']=='train' and t['partition'] in ('train','development') for t in train)
assert not {t['task_id'] for t in train}&{t['task_id'] for t in test+pilot}
assert not {t['group_id'] for t in train}&{t['group_id'] for t in pilot}
for lane,n in [('train',5000),('development',500)]:assert sum(t['partition']==lane for t in train)*10>=n
cfg={k:base['config'][k] for k in ('teacher_model','teacher_max_output_tokens','pricing_usd_per_million')};cfg['storage']=str(RUN)
files=list(HERE.glob('*.py'))+list(HERE.glob('*.sh'))+list((HERE/'upstream').glob('*.py'))+[HERE/'model-metadata.json']
files+=list((ROOT/'adm_text_envs').glob('*.py'))
names=('scripts/runtime.sh','adm_text_envs/jobs/iterative_training.py','adm_text_envs/jobs/native_training_images.py','adm_text_envs/adm_training/sft_entry.py','adm_text_envs/adm_training/common.py','configs/iterative_adm_v6i.yaml','../../web/openwebrl/adm/inference.py','../../web/openwebrl/adm/selection_prompt.py')
study={'id':RUN.name,'created_at':time.time(),'model_revision':metadata['sha'],'models':original.MODELS,
    'base_sha256':digest(BASE/'study.json'),'tasks':test,'deployment_tasks':pilot,'training_tasks':train,
    'source_hashes':{**{relname(p):digest(p) for p in files},**{name:digest(source(name)) for name in names}},'teacher_config':cfg,
    'targets':{'train':5000,'development':500},'seed':42,'max_steps':50,'history_length':2,
    'max_output_tokens':4096,'max_context_tokens':16384,'protocol':'Pinned upstream GiGPO ALFWorld prompt/projection, official 134 task identities, native success. Greedy T0 vs five T.7 p.9 draws. This is a controlled selector comparison, not a reproduction of the original paper sampling configuration.',
    'training_split':split,'official_test_used_for_training':False}
save(RUN/'study.json',study);verify()
from adm_text_envs.core import load_credentials
load_credentials();assert os.environ.get('OPENAI_API_KEY')
# One small probe before any GPU allocation. Do not print headers or credentials.
import requests
r=requests.post('https://api.openai.com/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY']},json={'model':cfg['teacher_model'],'messages':[{'role':'user','content':'Reply OK.'}],'max_completion_tokens':2048},timeout=(15,180))
print(json.dumps({'teacher_preflight_http_status':r.status_code}),flush=True);assert r.ok
response=r.json();assert response.get('choices') and response['choices'][0]['message'].get('content')
save(RUN/'initial.json',{'passed':True,'training_tasks':len(train),'test_tasks':len(test),'teacher_probe_usage':response.get('usage'),'model_revision':metadata['sha'],'job':os.environ['SLURM_JOB_ID']})
print(json.dumps(read(RUN/'initial.json')),flush=True)
