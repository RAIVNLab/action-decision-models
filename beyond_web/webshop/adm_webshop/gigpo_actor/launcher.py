"""One allocated GPU, bounded GiGPO vLLM startup, native worker, reliable teardown.

Not run directly: `../greedy_sol/job.py` and `../training/job.py` load it and set RUN, HERE (whose worker.py and
report.py it runs) and verify (which returns their frozen study).
"""
from adm_text_envs.runtime import BIND
import argparse
import csv
import io
import signal
import socket
import subprocess
from actor import *
from adm_text_envs.jobs.iterative_job import CONTAINER, container_env, wait_for_server
from adm_text_envs.jobs.output_length_job import CHILDREN, start, stop


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=list(MODELS))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    study=verify()
    assert os.environ.get('CUDA_VISIBLE_DEVICES'), 'Use an explicit GPU allocation'
    model=study['models'][args.model]
    memory_fraction = model['memory_fraction']
    assert read(RUN/(args.model+'-verified.json'))['passed']
    logs=RUN/'jobs'/os.environ['SLURM_JOB_ID']
    logs.mkdir(parents=True,exist_ok=True)
    receipt={'model':args.model,'status':'starting','job_id':os.environ['SLURM_JOB_ID'],
             'started_at':time.time(),'logs':str(logs),
             'cpus':os.environ.get('SLURM_CPUS_PER_TASK'),'partition':os.environ['SLURM_JOB_PARTITION']}
    save(logs/'execution.json',receipt)
    deadline=time.time()+(50*60 if args.smoke else 11*3600)
    receipt['stage']='five-task prefix deployment check' if args.smoke else 'full run'
    def interrupted(*_):
        raise RuntimeError('Allocation interrupted; durable episode prefix retained')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    try:
        p=port()
        env=container_env()
        env.update(APPTAINERENV_VLLM_NO_USAGE_STATS='1',APPTAINERENV_DO_NOT_TRACK='1',
                   APPTAINERENV_VLLM_CONFIG_ROOT=str(ASSETS/'cache/vllm-config'))
        command=['apptainer','exec','--nv','--cleanenv','--bind',BIND,CONTAINER,
                 '/usr/local/bin/vllm','serve',model['path'],'--served-model-name',model['id'],
                 '--host','127.0.0.1','--port',str(p),'--tensor-parallel-size','1',
                 '--max-model-len','16384','--max-num-seqs','1','--max-num-batched-tokens','2048',
                 '--gpu-memory-utilization',str(memory_fraction),
                 '--dtype','bfloat16','--enforce-eager']
        save(logs/'actor-command.json',command)
        server=start(command,logs/'actor.log',env)
        endpoint=f'http://127.0.0.1:{p}/v1'
        wait_for_server(server,endpoint,{model['id']},logs,timeout_seconds=900,stall_seconds=300)
        worker=start([str(ASSETS/'webshop-env/bin/python'),'-u',str(HERE/'worker.py'),
                      '--model',args.model,'--endpoint',endpoint,'--deadline',str(deadline),
                      '--task-limit','5' if args.smoke else '0'],
                     logs/'episodes.log',dict(os.environ,ADM_STORAGE=str(RUN)))
        receipt.update(status='running',inference_ready_at=time.time())
        save(logs/'execution.json',receipt)
        last_record=0
        while worker.poll() is None:
            if server.poll() is not None:
                raise RuntimeError('Model server exited; inspect actor.log')
            if time.time()-last_record>=60:
                # Explicitly address only the allocated GPU/MIG identifier.
                r=subprocess.run(['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
                                  '--query-gpu=timestamp,utilization.gpu,memory.used','--format=csv,noheader'],
                                 capture_output=True,text=True,timeout=15)
                if r.returncode==0:
                    with (logs/'gpu-utilization.csv').open('a') as stream:
                        stream.write(r.stdout)
                last_record=time.time()
            time.sleep(15)
        code=worker.returncode
        receipt.update(status='complete' if code==0 else 'paused' if code==75 else 'failed',exit_code=code)
        return code
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        for child in reversed(CHILDREN):
            stop(child)
        receipt['finished_at']=time.time()
        save(logs/'execution.json',receipt)
        subprocess.run([str(ASSETS/'webshop-env/bin/python'), '-u', str(HERE/'report.py')], check=False)


if __name__=='__main__':
    sys.exit(main())
