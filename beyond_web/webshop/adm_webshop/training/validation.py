from adm_webshop.training.train import *
compute_only(); verify_prepared('validation')
import torch
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
sft('validation','webshop',stop_at=4,seconds=1200)
sft('validation','webshop',seconds=1200)
s=read(RUN/'validation/webshop/sft-result.json')
assert s['resumed_from_step']==4 and s['global_step']==8 and s['finite_reloaded_logits']
save(RUN/'validation/passed.json',dict(passed=True,sft=s,job_id=os.environ['SLURM_JOB_ID']))
