"""One H200 shared by frozen actor and selector; terminate every child on exit."""
from alf_common import *
import argparse
import signal
import socket
import subprocess
from adm_text_envs.jobs.iterative_job import CONTAINER,container_env,wait_for_server
from adm_text_envs.jobs.output_length_job import CHILDREN,start,stop

def port():
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));return sock.getsockname()[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['smoke','evaluate','collect']);p.add_argument('method',choices=METHODS)
    p.add_argument('mode',choices=['validation','research']);args=p.parse_args();study=verify()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')
    logs=RUN/'jobs'/os.environ['SLURM_JOB_ID'];logs.mkdir(parents=True,exist_ok=True)
    receipt={'stage':args.stage,'method':args.method,'mode':args.mode,'started_at':time.time(),'status':'starting'}
    deadline=time.time()+(48*60 if args.stage=='smoke' or args.mode=='validation' else 7*3600)
    def interrupt(*_):raise RuntimeError('Allocation interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        local=None;sep=''
        if args.method=='arm5':
            sp=port();slogs=logs/'selector';slogs.mkdir()
            env=container_env();env['APPTAINERENV_GIG_MODE']=args.mode
            env['APPTAINERENV_PYTHONPATH']=':'.join(map(str,[ROOT/'artifacts/head-runtime/fla-core-0.5.2',ROOT/'vendor/LLaMA-Factory/src',ROOT,HERE]))
            cmd=['apptainer','exec','--nv','--cleanenv','--bind',BIND,CONTAINER,str(ASSETS/'train-env/bin/python'),'-u',str(HERE/'selector_service.py'),'--method',args.method,'--port',str(sp)]
            local=start(cmd,slogs/'server.log',env);sep=f'http://127.0.0.1:{sp}/v1'
            wait_for_server(local,sep,{'local-selector'},slogs,timeout_seconds=900,stall_seconds=300)
        ap=port();alogs=logs/'actor';alogs.mkdir();model=study['models']['gigpo']
        cmd=['apptainer','exec','--nv','--cleanenv','--bind',BIND,CONTAINER,'/usr/local/bin/vllm','serve',model['path'],
            '--served-model-name',model['id'],'--host','127.0.0.1','--port',str(ap),'--tensor-parallel-size','1','--max-model-len','16384',
            '--max-num-seqs','1','--max-num-batched-tokens','2048','--gpu-memory-utilization','.60','--dtype','bfloat16','--enforce-eager']
        save(alogs/'command.json',cmd)
        actor=start(cmd,alogs/'server.log',container_env());aep=f'http://127.0.0.1:{ap}/v1'
        wait_for_server(actor,aep,{model['id']},alogs,timeout_seconds=900,stall_seconds=300)
        worker=start([str(ASSETS/'env/bin/python'),'-u',str(HERE/('collect_worker.py' if args.stage=='collect' else 'eval_worker.py')),'--model','gigpo','--endpoint',aep,'--deadline',str(deadline),'--task-limit','5' if args.stage=='smoke' or args.mode=='validation' else '0'],logs/'episodes.log',dict(os.environ,GIG_METHOD=args.method,GIG_MODE=args.mode,GIG_SELECTOR_ENDPOINT=sep,ADM_STORAGE=str(RUN)))
        receipt.update(status='running');save(logs/'execution.json',receipt)
        last=0
        while worker.poll() is None:
            if actor.poll() is not None or (local and local.poll() is not None):raise RuntimeError('Inference server exited')
            if time.time()-last>=60:
                result=subprocess.run(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=timestamp,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
                if result.returncode==0:
                    with (logs/'gpu-utilization.csv').open('a') as out:out.write(result.stdout)
                last=time.time()
            time.sleep(10)
        code=worker.returncode
        receipt.update(exit_code=code,status='complete' if code==0 else 'paused' if code==75 else 'failed')
        return code
    except Exception as exc:
        import traceback
        traceback.print_exc();receipt.update(exit_code=1,status='failed',error_type=type(exc).__name__);return 1
    finally:
        for child in reversed(CHILDREN):stop(child)
        receipt['finished_at']=time.time();save(logs/'execution.json',receipt)
if __name__=='__main__':sys.exit(main())
