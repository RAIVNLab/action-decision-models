"""CPU Slurm callbacks, four concurrent evaluation lanes; no idle allocations."""
from adm_text_envs.runtime import slurm_account_args, slurm_partition_args
import fcntl
from functools import lru_cache
import subprocess
import time
from common import *
from adm_text_envs.adm_training import dispatch as legacy

ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED'}
LANES=['deployment']+[env+':'+method for method in METHODS for env in ENVS]


def query(command):return subprocess.check_output(command,text=True,timeout=40).strip()


@lru_cache(maxsize=1)
def scheduler():
    values={key:query(cmd) for key,cmd in {
        'partitions':['scontrol','show','partition'], 'sinfo':['sinfo','-s'],
        'qos':['sacctmgr','-nP','show','qos','format=Name,MaxWall,MaxTRESPerUser,MaxJobsPU'],
        'association':['sacctmgr','-nP','show','assoc','where','user='+os.environ['USER'],'format=Account,QOS'],
        'config':['scontrol','show','config']}.items()}
    save(RUN/'scheduler.json',values)


def status(job):
    current=query(['squeue','-h','-j',str(job),'-o','%T'])
    if current:return current.splitlines()[0],None
    rows=query(['sacct','-nP','-j',str(job),'--format=JobIDRaw,State,ExitCode']).splitlines()
    row=next(x.split('|') for x in rows if x.split('|')[0]==str(job))
    return row[1].split()[0],row[2]


def submit(lane=None,dependency=None):
    scheduler();gpu=lane is not None
    duration='01:00:00' if lane=='deployment' else '08:00:00' if gpu else '00:10:00'
    cmd=['sbatch','--parsable',*slurm_account_args(),*slurm_partition_args(),
         '--export=ALL,ADM_EVALUATION_SCOPE='+SCOPE,
         '--gpus='+str(int(gpu)),
         '--cpus-per-task='+('4' if gpu else '1'),'--mem='+('120G' if gpu else '4G'),
         '--time='+duration,'--kill-on-invalid-dep=yes','--job-name=adm-eval-'+(lane or 'gate').replace(':','-'),
         '--output='+str(RUN/'jobs'/((lane or 'gate').replace(':','-')+'-%j.out'))]
    if dependency:cmd+=['--dependency=afterany:'+str(dependency)]
    if not gpu:cmd+=[str(HERE/'gate.sh')]
    elif lane=='deployment':cmd+=[str(HERE/'job.sh'),'deployment']
    else:
        env,method=lane.split(':');cmd+=[str(HERE/'job.sh'),'evaluate','--environment',env,'--method',method]
    job=query(cmd).split(';')[0];assert job.isdigit()
    save(RUN/'jobs'/('submission-'+job+'.json'),{'job_id':job,'lane':lane,'command':cmd,'at':time.time()})
    return job


def finished(lane):
    path=RUN/'deployment-passed.json' if lane=='deployment' else RUN/'episodes'/lane.split(':')[0]/lane.split(':')[1]/'complete.json'
    return path.exists() and read(path)['passed']


def continuation(state,code,resumes):
    if state=='COMPLETED' and code=='0:0':return 'complete'
    if code=='75:0' and resumes<12:return 'resume'
    return 'blocked_for_review'


def main():
    compute_only();verify()
    with (RUN/'control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=read(RUN/'workflow.json') if (RUN/'workflow.json').exists() else {
            'lanes':{key:{'status':'new','resumes':0,'events':[]} for key in LANES},'max_active_gpu_jobs':4}
        def persist():
            state['updated_at']=time.time();save(RUN/'workflow.json',state)
        if (RUN/'STOP').exists():state['status']='stopped';persist();return
        for lane,node in state['lanes'].items():
            if node['status'] in ('complete','blocked_for_review'):continue
            try:
                if node.get('job_id'):
                    current,code=status(node['job_id'])
                    if current in ACTIVE:
                        node['status']='active'
                        if not node.get('watcher') or status(node['watcher'])[0] not in ACTIVE:
                            node['watcher']=submit(dependency=node['job_id'])
                        persist();continue
                    action=continuation(current,code,node['resumes'])
                    node['events'].append({'job':node['job_id'],'state':current,'code':code,'action':action,'at':time.time()})
                    if action=='complete':
                        assert finished(lane),'Successful exit without completion receipt'
                        node.update(status='complete',watcher=None);persist();continue
                    if action=='resume':node.update(status='new',job_id=None,watcher=None,resumes=node['resumes']+1)
                    else:node.update(status='blocked_for_review',error='Job stopped; inspect logs before retry');persist();continue
                if lane!='deployment' and state['lanes']['deployment']['status']!='complete':continue
                if sum(x['status']=='active' for x in state['lanes'].values())>=4:continue
                node['job_id']=submit(lane);node['status']='active';persist()
                node['watcher']=submit(dependency=node['job_id']);persist()
            except Exception as exc:
                node.update(status='blocked_for_review',error=str(exc));persist()
        state['status']='complete' if all(x['status']=='complete' for x in state['lanes'].values()) else (
            'partial_failure' if any(x['status']=='blocked_for_review' for x in state['lanes'].values()) else 'active')
        persist()
        import report
        report.main()
        print(json.dumps({key:value['status'] for key,value in state['lanes'].items()}),flush=True)


if __name__=='__main__':main()
