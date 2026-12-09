"""Native closed-loop episodes with durable pre-action decisions and exact replay."""
import argparse
import gzip
import shutil
import signal
import time
import traceback
from common import *
from adm_text_envs.core import Observation, json_hash, stable_seed, append_jsonl
from adm_text_envs.environments import make_environment
from adm_text_envs.actors import Actor, qwen35, qwen35_seeds
from adm_text_envs.providers import ContextWindowExceeded, post_json

STOP=False


def stop_requested(*_):
    global STOP
    STOP=True


def read_trace(path):
    if not path.exists(): return []
    with gzip.open(path,'rt') as stream:return [json.loads(line) for line in stream]


def write_trace(path,rows):
    """An atomic compressed snapshot also preserves a decision before execution."""
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=3,mtime=0) as stream:
            for row in rows:stream.write((json.dumps(row)+'\n').encode())
        raw.flush();os.fsync(raw.fileno())
    temporary.replace(path)


def preserve(obs):
    images=[];folder=RUN/'images';folder.mkdir(parents=True,exist_ok=True)
    for original in obs.images:
        src=Path(original);target=folder/(digest(src)+src.suffix.lower())
        if not target.exists():
            tmp=target.with_name(target.name+'.'+os.environ['SLURM_JOB_ID']+'.tmp')
            shutil.copyfile(src,tmp);tmp.replace(target)
        images.append(str(target))
    return Observation(obs.task,obs.text,images,list(obs.actions),obs.url)


def history_entry(row):
    return {'text':row['observation']['text'],'action':row['action'],
            'thought':row['candidates'][row['selection']-1]['thought']}


def audit_row(row,method):
    candidates=row['candidates'];choice=row['selection']-1
    assert len(candidates)==(1 if method=='greedy' else 5)
    assert row['action']==valid_choice(choice,candidates)
    assert row['observation_signature']==state_signature(row['observation'])
    meta=row['actor_meta'];assert meta['token_ids_provenance']=='vllm-return-token-ids-exact-v1'
    assert len(meta['output_token_ids'])==len(candidates)
    parameters=meta['request_parameters']
    assert parameters['max_tokens']==1024 and parameters['chat_template_kwargs']['enable_thinking']
    assert parameters['temperature']==(0 if method=='greedy' else .7)
    if method=='arm5':
        assert row['selector_meta']['native_image_count']==len(row['observation']['images'])


def replay(env,record,rows,method):
    obs=env.reset(record,42);history=[]
    for row in rows:
        assert row['step']==len(history)
        audit_row(row,method)
        assert state_signature(obs)==row['observation_signature'],'Replay observation changed'
        assert row['history']==history,'Replay actor history changed'
        if 'outcome' not in row:break
        obs,reward,done,info=env.step(row['action']);expected=row['outcome']
        assert reward==expected['reward'] and bool(done)==expected['done'] and info==expected['diagnostics']
        assert state_signature(obs)==expected['next_observation_signature'],'Replay successor changed'
        history.append(history_entry(row))
        if done:assert len(history)==len(rows),'Trace continues after terminal action'
    return obs,history


def summarize(base,rows,status,max_steps,**extra):
    executed=[r for r in rows if 'outcome' in r]
    outcome=executed[-1]['outcome'] if executed else {'reward':0.,'diagnostics':{'success':False}}
    finishes=[x for r in rows for x in r['actor_meta'].get('finish_reasons',[])]
    return {**base,'status':status,'steps':len(executed),
        'reward':outcome['reward'],'success':bool(outcome['diagnostics']['success']) if status=='completed' else False,
        'invalid_actions':sum(bool(r['outcome']['diagnostics'].get('invalid')) for r in executed),
        'candidate_count':sum(len(r['candidates']) for r in rows),'truncated_candidates':finishes.count('length'),
        'selected_truncated_actions':sum(r['actor_meta']['finish_reasons'][r['selection']-1]=='length' for r in executed),
        'selector_fallbacks':sum(bool(r['selector_meta'].get('fallback')) for r in rows),
        'charged_usd':sum(r['selector_meta'].get('charged_usd',0) for r in rows),
        'actor_seconds':sum(r['actor_meta']['latency_seconds'] for r in rows),
        'selector_seconds':sum(r['selector_meta'].get('latency_seconds',0) for r in rows),
        'image_steps':sum(bool(r['observation']['images']) for r in executed),
        'max_images':max((len(r['observation']['images']) for r in rows),default=0),
        'reached_step_limit':len(executed)==max_steps and not outcome['diagnostics']['success'],
        'updated_at':time.time(),**extra}


def prefix_audit(study,environment,method,folder):
    images=0
    for record in study['tasks'][environment][:5]:
        stem=json_hash(record['task_id'])[:16];result=read(folder/(stem+'.summary.json'))
        assert result['status'] in TERMINAL and result['manifest_sha256']==digest(RUN/'study.json')
        rows=read_trace(Path(result['trajectory']));assert len(rows)==result['steps']
        assert result['steps']<=study['config']['benchmarks'][environment]['max_steps']
        for row in rows:audit_row(row,method)
        images+=result['image_steps']
    # A policy that never leaves the search page has genuinely failed; do not
    # exclude such episodes or replace them to force image-bearing states.
    save(folder/'prefix-audit.json',{'passed':True,'tasks':5,'included_in_final_denominator':True,
        'image_steps':images,'native_images_exercised':bool(images),'at':time.time()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--environment',choices=ENVS,required=True)
    p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--actor-endpoint',required=True)
    p.add_argument('--selector-endpoint');p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--task-limit',type=int,default=0);p.add_argument('--deployment',action='store_true')
    args=p.parse_args();compute_only();study=verify();cfg=study['config']
    assert args.task_limit in (0,1,5)
    signal.signal(signal.SIGUSR1,stop_requested)
    separate_deployment=args.deployment and SCOPE=='official'
    tasks=study['deployment_tasks'][args.environment] if separate_deployment else study['tasks'][args.environment]
    task_limit=args.task_limit or len(tasks)
    folder=RUN/('deployment-episodes' if separate_deployment else 'episodes')/args.environment/args.method;folder.mkdir(parents=True,exist_ok=True)
    scratch=ASSETS/'selector-evaluation'/RUN.name/os.environ['SLURM_JOB_ID'];scratch.mkdir(parents=True,exist_ok=True)
    actor=Actor(qwen35(cfg,cfg['models']['qwen35']['id'],args.environment),args.actor_endpoint)
    cap=cfg['benchmarks'][args.environment]['max_steps'];signature=digest(RUN/'study.json')
    env=make_environment(args.environment,ROOT,ASSETS,cap)
    try:
        if SCOPE=='official' and args.environment=='webshop':
            assert json_hash(env.env.server.goals)==study['task_sources']['webshop']['official_source']['ordered_goals_sha256']
        for task_index,record in enumerate(tasks[:task_limit]):
            if task_index==5 and not (folder/'prefix-audit.json').exists():prefix_audit(study,args.environment,args.method,folder)
            stem=json_hash(record['task_id'])[:16];summary=folder/(stem+'.summary.json');trace=folder/(stem+'.jsonl.gz')
            previous=read(summary) if summary.exists() else {}
            if previous.get('status') in TERMINAL:
                assert previous['manifest_sha256']==signature
                continue
            if STOP or time.time()>=args.deadline:return 75
            base={'task_id':record['task_id'],'group_id':record['group_id'],'benchmark':args.environment,
                  'strategy':args.method,'seed':42,'split':record['split'],'manifest_sha256':signature,
                  'trajectory':str(trace),'slurm_job_id':os.environ['SLURM_JOB_ID']}
            rows=read_trace(trace)
            try:
                obs,history=replay(env,record,rows,args.method)
                done=bool(rows and 'outcome' in rows[-1] and rows[-1]['outcome']['done'])
                while len(history)<cap and not done:
                    if STOP or time.time()>=args.deadline:
                        save(summary,summarize(base,rows,'paused',cap));return 75
                    step=len(history)
                    if len(rows)==step:
                        obs=preserve(obs)
                        count=1 if args.method=='greedy' else 5
                        candidates,actor_meta=actor.generate(obs,history,count,
                            qwen35_seeds(stable_seed(42,record['task_id'],step),obs,history,count),args.method=='greedy',
                            cfg.get('actor_token_logging')=='vllm-exact-ids-v1')
                        row={**base,'step':step,'observation':obs.to_dict(),'observation_signature':state_signature(obs),
                             'history':list(history),'candidates':candidates,'actor_meta':actor_meta}
                        selection_start=time.monotonic()
                        if args.method=='arm5':
                            pending=scratch/'pending.jsonl'
                            pending.write_text(json.dumps(row)+'\n')
                            selected=post_json(args.selector_endpoint+'/select',{**row,'source_path':str(pending)})
                            if 'context_exhausted' in selected:
                                raise ContextWindowExceeded('Selector context budget exhausted',selected['context_exhausted'])
                            choice,meta=selected['choice'],selected['meta']
                        else:choice,meta=0,{}
                        meta.setdefault('latency_seconds',time.monotonic()-selection_start)
                        row.update(selection=choice+1,action=valid_choice(choice,candidates),selector_meta=meta)
                        audit_row(row,args.method);rows.append(row);write_trace(trace,rows)
                    row=rows[step]
                    execution_start=time.monotonic()
                    obs,reward,done,info=env.step(row['action'])
                    row['outcome']={'reward':reward,'done':bool(done),'diagnostics':info,
                        'environment_seconds':time.monotonic()-execution_start,'next_observation_signature':state_signature(obs)}
                    history.append(history_entry(row));write_trace(trace,rows)
                    save(summary,summarize(base,rows,'running',cap))
                result=summarize(base,rows,'completed',cap)
            except ContextWindowExceeded as exc:
                result=summarize(base,rows,'context_exhausted',cap,context_details=exc.details)
            except Exception as exc:
                result=summarize(base,rows,'infrastructure_error',cap,error_type=type(exc).__name__)
                save(summary,result);append_jsonl(RUN/'infrastructure_events.jsonl',result)
                traceback.print_exc();return 1
            save(summary,result)
            print(json.dumps({'completed_task':task_index+1,**result}),flush=True)
        if task_limit>=5:prefix_audit(study,args.environment,args.method,folder)
        save(folder/('complete.json' if args.task_limit==0 else 'smoke-complete.json'),
             {'passed':True,'tasks':task_limit,'manifest_sha256':signature,'at':time.time()})
        return 0
    finally:env.close()


if __name__=='__main__':sys.exit(main())
