"""Idempotent scheduling, using live Slurm and only reviewed soft-pause retries."""
from adm_text_envs.runtime import slurm_account_args
import fcntl
import subprocess
from paired import *


def scheduler_snapshot(label):
    commands=[['sinfo','-s'],['scontrol','show','partition'],
        ['sacctmgr','show','qos','format=Name,Priority,MaxWall,MaxTRESPerUser%50,MaxJobsPU'],
        ['sacctmgr','show','assoc','where','user='+os.environ['USER'],
         'format=Account%20,Partition,QOS%40'],['scontrol','show','config']]
    checks=[]
    for command in commands:
        checks.append({'command':command,'stdout':subprocess.run(command,check=True,
                       capture_output=True,text=True).stdout})
    save(RUN/(label+'-slurm.json'),{'at':time.time(),'checks':checks})
    return checks


def submit(command):
    r=subprocess.run(command,capture_output=True,text=True,check=True)
    job=r.stdout.strip().split(';')[0]
    assert job.isdigit(), r.stdout
    return job


def launch(method, resumes=0):
    assert method in METHODS and 0<=resumes<=2
    verify()
    assert read(RUN/'deployment-gate.json')['passed']
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state_path=RUN/'controller.json'
        state=read(state_path) if state_path.exists() else {'methods':{}}
        previous=state['methods'].get(method)
        if previous and previous['resumes']>=resumes:
            return previous
        scheduler_snapshot(method+'-resume'+str(resumes))
        # Reuse the exact hardware on which the new deployment passed.
        smoke=read(RUN/'deployment-submitted.json')
        partition=smoke['partition']
        cpus,memory='4','120G'
        command=['sbatch','--parsable',*slurm_account_args(),'--partition='+partition,
            '--gpus=1','--cpus-per-task='+cpus,'--mem='+memory,
            '--time=12:00:00','--signal=B:TERM@90','--job-name=gigpo500-'+method,
            '--output='+str(RUN/('gigpo500-'+method+'-%j.out')),
            str(HERE/'job.sh'),'gpu',method]
        job=submit(command)
        record={'job_id':job,'method':method,'resumes':resumes,'partition':partition,
                'submitted_at':time.time(),'command':command,'status':'submitted'}
        state['methods'][method]=record
        save(state_path,state)
        callback=['sbatch','--parsable',*slurm_account_args(),'--gpus=0',
            '--cpus-per-task=1','--mem=4G','--time=00:10:00',
            '--dependency=afterany:'+job,'--job-name=gigpo-pair-callback',
            '--output='+str(RUN/'gigpo-pair-callback-%j.out'),
            str(HERE/'job.sh'),'callback',method,job,str(resumes)]
        record['callback_job_id']=submit(callback)
        save(state_path,state)
        print(json.dumps(record),flush=True)
        return record
