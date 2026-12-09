"""Serial Slurm chain; released GPUs between stages, bounded checkpoint resumes."""
from alf_common import *
import subprocess,fcntl
STAGES=[('smoke','greedy','validation'),('smoke','sol5','validation'),('collect','sol5','validation'),
    ('prepare','arm5','validation'),('train','arm5','validation'),('smoke','arm5','validation'),
    ('evaluate','greedy','research'),('evaluate','sol5','research'),('collect','sol5','research'),
    ('prepare','arm5','research'),('train','arm5','research'),('smoke','arm5','research'),('evaluate','arm5','research')]

def submit(stage,method='',mode='',dependency=None):
    gpu=stage in ('smoke','collect','evaluate','train');short=stage=='smoke' or (mode=='validation' and gpu)
    duration='01:00:00' if short else '08:00:00' if gpu else '02:00:00' if stage=='prepare' else '00:10:00'
    cmd=['/usr/bin/sbatch','--parsable',*slurm_account_args(),*slurm_partition_args(),'--gpus='+str(int(gpu)),
        '--cpus-per-task='+('4' if gpu else '1'),'--mem='+('120G' if gpu else '30G' if stage=='prepare' else '4G'),
        '--time='+duration,'--job-name=gigalf-'+stage+('-'+method if method else ''),
        '--output='+str(RUN/'jobs/%j.out'),'--kill-on-invalid-dep=yes']
    if dependency:cmd+=['--dependency=afterany:'+dependency]
    cmd += [str(HERE/'job.sh'),stage]+([method,mode] if method else [])
    job=subprocess.check_output(cmd,text=True,env=dict(os.environ,ADM_ROOT=str(ROOT))).strip().split(';')[0];assert job.isdigit()
    save(RUN/'jobs'/('submission-'+job+'.json'),{'job_id':job,'command':cmd})
    return job

def dispatch():
    compute_only();verify();assert read(RUN/'initial.json')['passed']
    with (RUN/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=RUN/'workflow.json';flow=read(p) if p.exists() else {'index':0,'attempts':0,'history':[],'status':'ready'}
        if flow['status'] in ('complete','blocked') or (RUN/'STOP').exists():return
        if flow.get('job_id'):
            job=flow['job_id']
            if subprocess.check_output(['squeue','-h','-j',job,'-o','%T'],text=True).strip():return
            path=RUN/'jobs'/job/'execution.json';r=read(path) if path.exists() else {'exit_code':1,'error':'No exit receipt'}
            flow['history'].append({'job':job,**r});code=r.get('exit_code',1)
            stage,method,mode=STAGES[flow['index']]
            limit=24 if stage=='collect' and mode=='research' else 3 if mode=='validation' else 6
            if code==0:flow['index']+=1;flow['attempts']=0
            elif code==75 and stage in ('collect','evaluate','train') and flow['attempts']<limit:flow['attempts']+=1
            else:flow.update(status='blocked',reason=r);save(p,flow);return
            flow.pop('job_id',None)
        if flow['index']==len(STAGES):
            assert read(RUN/'research/alfworld_text/sft-result.json')['passed']
            for method in METHODS:assert read(RUN/'episodes'/method/'complete.json')['passed']
            flow.update(status='complete',completed_at=time.time());save(p,flow);return
        stage,method,mode=STAGES[flow['index']]
        job=submit(stage,method,mode);flow.update(status='submitted',stage=stage,method=method,mode=mode,job_id=job,updated_at=time.time())
        save(p,flow);flow['callback_job']=submit('dispatch',dependency=job);save(p,flow)

if __name__=='__main__':
    dispatch()
    subprocess.run([sys.executable,str(HERE/'report.py')],check=True)
