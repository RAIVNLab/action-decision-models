"""Verified persistent archives for node-local training checkpoints."""
from alf_common import *
import tarfile,hashlib,shutil
STORE=RUN/'runtime/checkpoint-backups'
def file_hash(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def archive(checkpoint):
 STORE.mkdir(parents=True,exist_ok=True)
 dest=STORE/(checkpoint.name+'.tar.gz')
 if dest.exists():return dest
 files={p.name:digest(p) for p in checkpoint.iterdir() if p.is_file()}
 for name in ['adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json']:
  assert name in files,'Incomplete checkpoint '+str(checkpoint)
 tmp=dest.with_suffix('.tmp')
 with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
  for name in files:tar.add(checkpoint/name,arcname=checkpoint.name+'/'+name,recursive=False)
 with tarfile.open(tmp,'r:gz') as tar:
  for name,h in files.items():
   with tar.extractfile(checkpoint.name+'/'+name) as f:assert file_hash(f)==h
 tmp.replace(dest)
 save(dest.with_suffix('.manifest.json'),{'files':files,'sha256':digest(dest)})
 return dest

def persist(output,step,best):
 names={f'checkpoint-{step}'}
 if best:names.add(Path(best).name)
 for name in names:archive(output/name)
 save(STORE/'latest.json',{'step':step,'checkpoints':sorted(names),'best':Path(best).name if best else None})
 for p in STORE.glob('checkpoint-*.tar.gz'):
  if p.name[:-7] not in names:
   p.unlink();p.with_suffix('.manifest.json').unlink(missing_ok=True)

def restore(output):
 output.mkdir(parents=True,exist_ok=True)
 if not (STORE/'latest.json').exists():return
 r=read(STORE/'latest.json')
 for name in r['checkpoints']:
  p=STORE/(name+'.tar.gz');m=read(p.with_suffix('.manifest.json'));assert digest(p)==m['sha256']
  with tarfile.open(p,'r:gz') as tar:
   for member in tar.getmembers():
    assert member.isfile() and member.name in {name+'/'+n for n in m['files']}
    dest=output/member.name;dest.parent.mkdir(exist_ok=True)
    with tar.extractfile(member) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
    assert digest(dest)==m['files'][dest.name]
  statepath=output/name/'trainer_state.json';s=read(statepath)
  if s.get('best_model_checkpoint'):s['best_model_checkpoint']=str(output/Path(s['best_model_checkpoint']).name)
  save(statepath,s)
 return r
