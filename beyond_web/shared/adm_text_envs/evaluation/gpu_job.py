"""One allocated H200; bounded co-located actor, selector and native environment."""
from adm_text_envs.runtime import BIND
import argparse
import signal
import socket
import subprocess
import time
import traceback
from common import *
from adm_text_envs.jobs.iterative_job import CONTAINER, container_env, wait_for_server
from adm_text_envs.jobs.output_length_job import CHILDREN, start, stop


def port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


def container():
    value=container_env()
    value['APPTAINERENV_ADM_EVALUATION_SCOPE']=SCOPE
    value['APPTAINERENV_PYTHONPATH']=':'.join(map(str,[ROOT/'artifacts/head-runtime/fla-core-0.5.2',
        ROOT/'vendor/LLaMA-Factory/src',ROOT.parents[1]/'web',ROOT,HERE]))
    return value


def actor(study,logs):
    cfg=study['config'];p=port();logs.mkdir(parents=True,exist_ok=True)
    cmd=['apptainer','exec','--nv','--cleanenv','--bind',BIND,CONTAINER,
         '/usr/local/bin/vllm','serve',cfg['models']['qwen35']['path'],
         '--served-model-name',cfg['models']['qwen35']['id'],'--host','127.0.0.1','--port',str(p),
         '--tensor-parallel-size','1','--max-model-len',str(cfg['actor_context_tokens']),
         '--max-num-seqs','16','--gpu-memory-utilization',str(study['inference']['actor_vllm_memory_fraction']),
         '--dtype','bfloat16','--mm-processor-kwargs','{"min_pixels":65536,"max_pixels":262144}',
         '--limit-mm-per-prompt','{"image":10,"video":0}']
    # Keep the actor's original vLLM runtime; the HF-only FLA overlay belongs
    # solely to the reference-feature service in its separate process.
    save(logs/'command.json',cmd);proc=start(cmd,logs/'server.log',container_env())
    endpoint=f'http://127.0.0.1:{p}/v1'
    wait_for_server(proc,endpoint,{cfg['models']['qwen35']['id']},logs,timeout_seconds=900,stall_seconds=300)
    return proc,endpoint


def selector(environment,method,logs):
    p=port();logs.mkdir(parents=True,exist_ok=True)
    cmd=['apptainer','exec','--nv','--cleanenv','--bind',BIND,CONTAINER,
         str(ASSETS/'train-env/bin/python'),'-u',str(HERE/'selector_service.py'),
         '--environment',environment,'--method',method,'--port',str(p),'--logs',str(logs)]
    save(logs/'command.json',cmd);proc=start(cmd,logs/'server.log',container())
    endpoint=f'http://127.0.0.1:{p}/v1'
    wait_for_server(proc,endpoint,{'local-selector'},logs,timeout_seconds=900,stall_seconds=600)
    return proc,endpoint


def supervise(worker,servers,logs):
    while worker.poll() is None:
        if any(server.poll() is not None for server in servers):raise RuntimeError('Inference service exited')
        r=subprocess.run(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
            '--query-gpu=timestamp,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
        if r.returncode==0:
            with (logs/'allocated-gpu-utilization.csv').open('a') as stream:stream.write(r.stdout)
        time.sleep(15)
    return worker.returncode


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['deployment','evaluate'])
    p.add_argument('--environment',choices=ENVS);p.add_argument('--method',choices=METHODS)
    args=p.parse_args();compute_only();study=verify()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') and int(os.environ.get('SLURM_CPUS_PER_TASK','1'))>=4
    started=time.time();deadline=started+(45*60 if args.stage=='deployment' else 7*3600)
    logs=RUN/'jobs'/os.environ['SLURM_JOB_ID'];logs.mkdir(exist_ok=True)
    receipt={'stage':args.stage,'environment':args.environment,'method':args.method,'started_at':started,
             'slurm_job_id':os.environ['SLURM_JOB_ID'],'status':'starting'}
    save(logs/'execution.json',receipt)
    def interrupt(*_):raise RuntimeError('Allocation interrupted; inspect durable trajectory before resuming')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        server,endpoint=actor(study,logs/'actor')
        lanes=[(env,method) for env in ENVS for method in ('arm5',)] if args.stage=='deployment' else [(args.environment,args.method)]
        for environment,method in lanes:
            lane=RUN/('deployment-episodes' if args.stage=='deployment' and SCOPE=='official' else 'episodes')/environment/method
            if args.stage=='deployment' and (lane/'smoke-complete.json').exists():continue
            if time.time()>=deadline:return 75
            local=None;local_endpoint=None
            if method=='arm5':local,local_endpoint=selector(environment,method,logs/(environment+'-'+method))
            python=ASSETS/('webshop-env/bin/python' if environment=='webshop' else 'env/bin/python')
            cmd=[str(python),'-u',str(HERE/'runner.py'),'--environment',environment,'--method',method,
                 '--actor-endpoint',endpoint,'--deadline',str(deadline),'--task-limit','1' if args.stage=='deployment' else '0']
            if args.stage=='deployment':cmd+=['--deployment']
            if local_endpoint:cmd+=['--selector-endpoint',local_endpoint]
            worker=start(cmd,logs/(environment+'-'+method+'-episodes.log'),dict(os.environ,ADM_STORAGE=str(RUN)))
            code=supervise(worker,[server]+([local] if local else []),logs)
            if local:stop(local)
            if code:
                receipt.update(status='paused' if code==75 else 'failed',exit_code=code)
                return code
        if args.stage=='deployment':save(RUN/'deployment-passed.json',{'passed':True,'slurm_job_id':os.environ['SLURM_JOB_ID'],
            'checks':['four frozen-checkpoint parity checks','four complete first pilot episodes','actor and HF selector co-location'],
            'deployment_episodes_count_toward_evaluation':SCOPE=='pilot','at':time.time()})
        receipt.update(status='complete',exit_code=0);return 0
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__);traceback.print_exc();return 1
    finally:
        for child in reversed(CHILDREN):stop(child)
        receipt['finished_at']=time.time();save(logs/'execution.json',receipt)


if __name__=='__main__':sys.exit(main())
