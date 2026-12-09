"""One bounded, rate-limited HTTP transfer at a time; no GPU allocation."""
import json, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'shared'))
from adm_text_envs.runtime import MODELS
m=json.loads((HERE/'model-metadata.json').read_text())
dest=MODELS/'actor-screening/gigpo-alfworld';dest.mkdir(parents=True,exist_ok=True)
for f in m['siblings']:
    name=f['rfilename']
    if not (name.endswith(('.json','.txt','.safetensors')) or name=='README.md'):continue
    path=dest/name
    if path.exists() and path.stat().st_size==f['size']:continue
    tmp=path.with_name(path.name+'.download')
    url='https://huggingface.co/langfeng01/GiGPO-Qwen2.5-7B-Instruct-ALFWorld/resolve/'+m['sha']+'/'+name+'?download=true'
    print('Downloading',name,flush=True)
    subprocess.run(['curl','-fL','--silent','--show-error','--connect-timeout','30','--max-time','3600','--limit-rate','20M','--retry','2','--retry-delay','10','--continue-at','-','--output',str(tmp),url],check=True)
    assert tmp.stat().st_size==f['size'];tmp.replace(path)
(HERE/'download-complete.json').write_text(json.dumps({'revision':m['sha'],'path':str(dest),'complete':True})+'\n')
print('Download complete',flush=True)
