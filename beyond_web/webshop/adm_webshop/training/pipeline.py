"""Bounded Slurm chain; only explicit checkpoint exits can resume automatically."""
from adm_text_envs.runtime import BIND, resolve_path, slurm_account_args, slurm_partition_args
from adm_webshop.training.common import *
import subprocess
import fcntl

STAGES=[('initial','validation'),('collect-smoke','validation'),('prepare','validation'),
        ('validate','validation'),('collect','research'),('prepare','research'),('sft','research')]

def submit(stage,mode,callback=False,dependency=None):
    from adm_text_envs.adm_training import dispatch
    dispatch.RUN=RUN
    dispatch.scheduler()
    gpu=stage in ('collect-smoke','collect','validate','sft') and not callback
    smoke=mode=='validation' and not callback
    cpus=1 if callback else 4 if gpu else 2
    mem='4G' if callback else '120G' if gpu else '60G'
    duration='00:05:00' if callback else '00:15:00' if stage=='initial' else '01:00:00' if smoke else '12:00:00' if stage=='collect' else '08:00:00' if gpu else '02:00:00'
    name='callback' if callback else stage+'-'+mode
    cmd=['sbatch','--parsable',*slurm_account_args(),
        *slurm_partition_args(),'--gpus='+str(int(gpu)),
        '--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+duration,'--job-name=gigtrain-'+name,
        '--output='+str(RUN/'jobs'/(name+'-%j.out')),'--kill-on-invalid-dep=yes']
    if dependency: cmd+=['--dependency=afterany:'+dependency]
    cmd += [str(HERE/'job.sh'),'dispatch' if callback else 'stage',stage,mode]
    job=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    assert job.isdigit()
    save(RUN/'jobs'/('submission-'+job+'.json'),dict(job_id=job,command=cmd,at=time.time()))
    return job

def dispatch():
    RUN.mkdir(parents=True,exist_ok=True); (RUN/'jobs').mkdir(exist_ok=True)
    with (RUN/'dispatch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if (RUN/'STOP').exists(): return
        path=RUN/'workflow.json'
        flow=read(path) if path.exists() else dict(index=0,attempts=0,history=[],status='new')
        if flow.get('status') in ('blocked','complete'): print(json.dumps(flow)); return
        if flow.get('job_id'):
            job=flow['job_id']
            active=subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip()
            if active: return
            receipt=RUN/'jobs'/('exit-'+job+'.json')
            if not receipt.exists():
                flow.update(status='blocked',reason='Job ended without exit receipt; inspect Slurm logs')
                save(path,flow); return
            r=read(receipt); flow['history'].append(r)
            stage,mode=STAGES[flow['index']]
            if r['exit_code']==0:
                flow['index']+=1; flow['attempts']=0
            elif r['exit_code']==75 and flow['attempts'] < (20 if stage=='collect' else 6):
                flow['attempts']+=1
            else:
                flow.update(status='blocked',reason='Non-resumable failure or continuation limit')
                save(path,flow); return
            flow.pop('job_id',None)
        if flow['index']==len(STAGES):
            assert read(RUN/'research/webshop/sft-result.json')['passed']
            flow.update(status='complete',completed_at=time.time());save(path,flow)
            with (RUN/'status.md').open('a') as out: out.write('\nSelectionADM training completed and reload checks passed.\n')
            return
        stage,mode=STAGES[flow['index']]
        if stage!='initial': verify()
        job=submit(stage,mode)
        flow.update(status='submitted',job_id=job,stage=stage,mode=mode,updated_at=time.time())
        save(path,flow)
        flow['callback_job']=submit(stage,mode,callback=True,dependency=job)
        save(path,flow); print(json.dumps(flow),flush=True)

def run(stage,mode):
    compute_only()
    if stage=='initial':
        from adm_webshop.training.dataset import initial
        initial(); return
    verify()
    if stage in ('collect-smoke','collect'):
        cmd=[str(ASSETS/'webshop-env/bin/python'),'-u',str(HERE/'job.py'),'gigpo']
        if stage=='collect-smoke': cmd+=['--smoke']
    else:
        env=dict(os.environ)
        env.update(APPTAINERENV_SLURM_JOB_ID=os.environ['SLURM_JOB_ID'],
            APPTAINERENV_SLURM_CPUS_PER_TASK=os.environ.get('SLURM_CPUS_PER_TASK','1'),
            APPTAINERENV_PYTHONPATH=str(ROOT/'artifacts/head-runtime/fla-core-0.5.2')+':'+str(ROOT/'vendor/LLaMA-Factory/src')+':'+pythonpath(ROOT.parents[1]/'web'),
            APPTAINERENV_HF_HUB_OFFLINE='1',APPTAINERENV_TOKENIZERS_PARALLELISM='false')
        for key in ('HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TILELANG_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR','MAX_JOBS','TORCHINDUCTOR_COMPILE_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES'):
            if key in os.environ: env['APPTAINERENV_'+key]=os.environ[key]
        cmd=['apptainer','exec']+([] if stage=='prepare' else ['--nv'])+['--cleanenv','--bind',BIND,
            resolve_path('${ADM_CONTAINER}'),str(ASSETS/'train-env/bin/python'),'-u']
        if stage=='prepare': cmd += [str(HERE/'dataset.py'),mode]
        elif stage=='validate': cmd += [str(HERE/'validation.py')]
        else:
            cmd += [str(HERE/'train.py'),stage,mode,'--seconds','2700' if mode=='validation' else '25200']
            if stage=='sft': cmd+=['--environment','webshop']
        raise SystemExit(subprocess.run(cmd,env=env).returncode)
    raise SystemExit(subprocess.run(cmd).returncode)

if __name__=='__main__':
    if sys.argv[1]=='dispatch': dispatch()
    else:
        stage,mode=sys.argv[2:4]
        code=0
        try: run(stage,mode)
        except SystemExit as e: code=int(e.code or 0)
        except BaseException:
            import traceback
            traceback.print_exc();code=1
        save(RUN/'jobs'/('exit-'+os.environ['SLURM_JOB_ID']+'.json'),dict(stage=stage,mode=mode,
            job_id=os.environ['SLURM_JOB_ID'],exit_code=code,at=time.time()))
        sys.exit(code)
