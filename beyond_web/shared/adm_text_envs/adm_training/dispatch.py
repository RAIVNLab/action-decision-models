"""Dependency controller (no GPU needed). No idle GPU while waiting for collection.

Training starts only after the new validation passes and the full immutable
5,000/500-per-environment cohort passes its final readiness audit. Hard errors
stop for review. Explicit checkpoint exits (75) can continue boundedly.
"""
from adm_text_envs.runtime import slurm_account_args, slurm_partition_args
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from adm_text_envs.adm_training.common import *

STAGES=[('prepare',None),('sft','alfworld_text'),('sft','webshop')]


def query(command):
    return subprocess.check_output(command,text=True,timeout=30).strip()


def scheduler():
    result={name:query(cmd) for name,cmd in {
        'sinfo':['sinfo','-s'],
        'partition':['scontrol','show','partition'],
        'qos':['sacctmgr','-nP','show','qos','format=Name,MaxWall,MaxTRESPerUser,MaxJobsPU'],
        'account':['sacctmgr','-nP','show','assoc','where','user='+os.environ['USER'],'format=Account,QOS'],
        'config':['scontrol','show','config'],
    }.items()}
    save(RUN/'scheduler-latest.json',result)


def submit(stage,environment=None,dependency=None):
    scheduler()
    gpu=stage=='sft'
    cpus=1 if stage=='gate' else 2 if stage=='prepare' else 4
    mem='4G' if stage=='gate' else '60G' if stage=='prepare' else '120G'
    duration='00:10:00' if stage=='gate' else '04:00:00' if stage=='prepare' else '08:00:00'
    command=['sbatch','--parsable',*slurm_account_args(),
        *slurm_partition_args(),'--gpus='+str(int(gpu)),
        '--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+duration,'--kill-on-invalid-dep=yes',
        '--job-name=adm-fit-'+stage,'--output='+str(RUN/'jobs'/(stage+'-%j.out'))]
    if dependency: command+=['--dependency=afterany:'+str(dependency)]
    if stage=='gate':
        command += [str(ROOT/'adm_text_envs/adm_training/gate.sh')]
    else:
        command += [str(ROOT/'adm_text_envs/adm_training/job.sh'),stage,'research']
        if environment: command+=['--environment',environment]
    job=query(command).split(';')[0]
    assert job.isdigit()
    save(RUN/'jobs'/('submission-'+job+'.json'),{'job_id':job,'command':command,'at':time.time()})
    return job


def collection_dependency(status):
    if status.get('error'): raise RuntimeError('Collection requires review: '+str(status['error']))
    job=status.get('next_job_id') or status.get('job_id')
    if not job or not str(job).isdigit(): raise RuntimeError('No active collection dependency')
    state=query(['squeue','-h','-j',str(job),'-o','%T'])
    if state not in ('PENDING','RUNNING','COMPLETING','CONFIGURING'):
        raise RuntimeError('Collection has no active successor; inspect its supervisor')
    return str(job)


def stage_finished(stage,environment):
    if stage=='prepare': return (RUN/'research/prepared.json').exists()
    path=RUN/'research'/environment/'sft-result.json'
    return path.exists() and read(path).get('passed',False)


def main():
    compute_only();RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(RUN/'workflow.json') if (RUN/'workflow.json').exists() else {'stage_index':0,'resumes':{},'events':[]}
        if (RUN/'STOP').exists():
            state['status']='stopped_by_marker';save(RUN/'workflow.json',state);return
        try:
            check_freeze()
            if state.get('status')=='complete': return
            # An accidental duplicate invocation must not submit duplicate fits.
            watcher=state.get('watcher')
            if watcher and str(watcher)!=os.environ['SLURM_JOB_ID']:
                if query(['squeue','-h','-j',str(watcher),'-o','%T']): return
            final=SOURCE/'datasets/round0-5000'
            if not (final/'training-readiness.json').exists():
                job=collection_dependency(read(SOURCE/'status.json'))
                state.update(status='waiting_for_frozen_data',waiting_for_job=job)
                state['watcher']=submit('gate',dependency=job)
                save(RUN/'workflow.json',state);return
            ready=read(final/'ready.json');audit=read(final/'training-readiness.json')
            assert ready['audited'] and ready['training_per_environment']==5000 and ready['development_per_environment']==500
            assert audit['passed']
            if state.get('job_id'):
                job=state['job_id'];stage,env=STAGES[state['stage_index']]
                rows=query(['sacct','-nP','-j',job,'--format=JobIDRaw,State,ExitCode']).splitlines()
                row=next(x.split('|') for x in rows if x.split('|')[0]==job)
                if row[1]=='COMPLETED' and stage_finished(stage,env):
                    state['events'].append({'job':job,'stage':stage,'environment':env,'result':'completed'})
                    state['stage_index']+=1
                elif row[2]=='75:0' and stage=='sft':
                    key=str(state['stage_index']);n=state['resumes'].get(key,0)+1
                    if n>12: raise RuntimeError('Checkpoint continuation limit reached; review measured throughput')
                    state['resumes'][key]=n
                    state['events'].append({'job':job,'stage':stage,'result':'checkpoint_continue'})
                else: raise RuntimeError('Training stage requires review: '+'|'.join(row))
                state.pop('job_id',None)
            if state['stage_index']==len(STAGES):
                state.update(status='complete',finished_at=time.time(),watcher=None)
                save(RUN/'workflow.json',state);return
            stage,env=STAGES[state['stage_index']]
            job=submit(stage,env)
            # Record the actual stage before watcher submission, so interruption
            # never loses track of an allocation already submitted.
            state.update(status='running',job_id=job,stage=stage,environment=env,watcher=None)
            save(RUN/'workflow.json',state)
            state['watcher']=submit('gate',dependency=job)
            save(RUN/'workflow.json',state)
        except Exception as exc:
            state.update(status='blocked_for_review',error=str(exc),updated_at=time.time())
            save(RUN/'workflow.json',state);raise


if __name__=='__main__':main()
