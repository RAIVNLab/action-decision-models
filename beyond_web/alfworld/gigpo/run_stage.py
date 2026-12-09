from alf_common import *
import subprocess
from adm_text_envs.jobs.iterative_job import container_env,CONTAINER
compute_only();stage,method,mode=sys.argv[1:4];verify()
# Node-local uncompressed checkpoints; project keeps verified compressed backups.
logs=RUN/'jobs'/os.environ['SLURM_JOB_ID'];logs.mkdir(parents=True,exist_ok=True)
r={'stage':stage,'method':method,'mode':mode,'started_at':time.time(),'exit_code':1,'status':'starting'}
try:
    if stage in ('collect','evaluate','smoke'):
        code=subprocess.run([sys.executable,str(HERE/'gpu_job.py'),stage,method,mode]).returncode
        sys.exit(code)
    env=container_env()
    env['APPTAINERENV_PYTHONPATH']=':'.join(map(str,[ROOT/'artifacts/head-runtime/fla-core-0.5.2',ROOT/'vendor/LLaMA-Factory/src',ROOT.parents[1]/'web',ROOT,HERE]))
    cmd=['apptainer','exec']+(['--nv'] if stage=='train' else [])+['--cleanenv','--bind',BIND,CONTAINER,str(ASSETS/'train-env/bin/python'),'-u',str(HERE/('dataset.py' if stage=='prepare' else 'train.py')),mode]
    code=subprocess.run(cmd,env=env).returncode
    r.update(exit_code=code,status='complete' if code==0 else 'paused' if code==75 else 'failed')
    sys.exit(code)
finally:
    if stage not in ('collect','evaluate','smoke'):
        r['finished_at']=time.time();save(logs/'execution.json',r)
