"""Persist every candidate, then selection, before a single native action."""
import argparse
import gzip
import signal
import traceback
from alf_common import *
from adm_text_envs.actors import Actor

STOP = False

def interrupted(*_):
    global STOP
    STOP = True


def read_trace(path):
    if not path.exists():
        return []
    with gzip.open(path,'rt') as f:
        return [json.loads(line) for line in f]


def write_trace(path, rows):
    temp = path.with_name(path.name+'.tmp')
    with temp.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=3, mtime=0) as f:
            for row in rows:
                f.write((json.dumps(row)+'\n').encode())
        raw.flush()
        os.fsync(raw.fileno())
    temp.replace(path)


def audit(row, method, study_hash):
    assert row['study_sha256']==study_hash and row['method']==method
    maximum = 1 if method=='greedy' else 5
    assert 0 <= len(row['candidates']) <= maximum
    assert len(row['candidate_meta']) == len(row['candidates'])
    for i,(c,m) in enumerate(zip(row['candidates'],row['candidate_meta'])):
        assert c == candidate(c['raw'])
        assert m['parameters'] == generation_parameters(method,row['task_id'],row['step'],i)
    if 'selection' in row:
        assert len(row['candidates']) == maximum
        selected(row)
    if 'outcome' in row:
        assert 'selection' in row


def replay(env, record, rows, method, study_hash):
    obs = env.reset(record,42)
    history = []
    for i,row in enumerate(rows):
        audit(row,method,study_hash)
        assert row['step']==i and row['observation']==obs.to_dict()
        text,fallback = original.prompt(obs,history)
        assert (row['prompt'],row['prompt_fallback']) == (text,fallback)
        if 'outcome' not in row:
            assert i==len(rows)-1
            break
        obs,reward,done,info = env.step(selected(row))
        out = row['outcome']
        assert (reward,bool(done),info,original.signature(obs)) == (
            out['reward'],out['done'],out['diagnostics'],out['next_observation_signature'])
        history.append(row)
        if done:
            assert i==len(rows)-1
    return obs,history


def summarize(base, rows, status, **extra):
    executed = [r for r in rows if 'outcome' in r]
    last = executed[-1]['outcome'] if executed else {'reward':0,'diagnostics':{'success':False}}
    metadata = [m for r in rows for m in r['candidate_meta']]
    return {**base, 'status':status, 'steps':len(executed),
            'success':bool(last['diagnostics']['success']) if status=='completed' else False,
            'native_reward':last['reward'],
            'invalid_actions':sum(r['outcome']['diagnostics']['invalid'] for r in executed),
            'candidate_count':len(metadata),
            'truncated_candidates':sum(m['finish_reason']=='length' for m in metadata),
            'parse_failures':sum(not c['parsed'] for r in rows for c in r['candidates']),
            'prompt_fallbacks':sum(r['prompt_fallback'] for r in rows),
            'selector_fallbacks':sum(bool(r.get('selector_meta',{}).get('fallback')) for r in rows),
            'actor_seconds':sum(m['latency_seconds'] for m in metadata),
            'selector_seconds':sum(r.get('selector_meta',{}).get('latency_seconds',0) for r in rows),
            'charged_usd':sum(r.get('selector_meta',{}).get('charged_usd',0) for r in rows),
            'output_tokens':sum(m['usage'].get('completion_tokens',0) for m in metadata),
            'updated_at':time.time(), **extra}


def evaluate(method, endpoint, deadline, deployment=False, env=None):
    study = verify()
    study_hash = digest(RUN/'study.json')
    folder = RUN/('deployment-'+os.environ.get('GIG_MODE','research') if deployment else 'episodes')/method
    folder.mkdir(parents=True,exist_ok=True)
    teacher = GPTSelector(teacher_config()) if method=='sol5' else None
    gigpo = Actor(SPEC,endpoint)
    records = study['deployment_tasks'] if deployment else study['tasks']
    owns_environment = env is None
    if owns_environment:
        env = original.environment()
    try:
        for task_index,record in enumerate(records):
            stem = json_hash(record['task_id'])[:16]
            summary,trace = folder/(stem+'.summary.json'),folder/(stem+'.jsonl.gz')
            previous = read(summary) if summary.exists() else {}
            if previous.get('status') in TERMINAL:
                assert previous['study_sha256']==study_hash
                continue
            if STOP or time.time()>=deadline:
                return 75
            base = {'method':method,'task_id':record['task_id'],'index':record.get('index',task_index),
                    'split':record['split'],'study_sha256':study_hash,
                    'trajectory':str(trace),'job_id':os.environ['SLURM_JOB_ID']}
            rows = read_trace(trace)
            try:
                obs,history = replay(env,record,rows,method,study_hash)
                done = bool(history and history[-1]['outcome']['done'])
                while len(history)<50 and not done:
                    if STOP or time.time()>=deadline:
                        save(summary,summarize(base,rows,'paused'))
                        return 75
                    step = len(history)
                    if len(rows)==step:
                        text,fallback = original.prompt(obs,history)
                        rows.append({**base,'step':step,'observation':obs.to_dict(),
                                     'prompt':text,'prompt_fallback':fallback,
                                     'candidates':[],'candidate_meta':[]})
                        write_trace(trace,rows)
                    row = rows[step]
                    count = 1 if method=='greedy' else 5
                    for index in range(len(row['candidates']),count):
                        if STOP or time.time()>=deadline:
                            save(summary,summarize(base,rows,'paused'))
                            return 75
                        parameters = generation_parameters(method,record['task_id'],step,index)
                        started = time.monotonic()
                        sampled,choice,data = gigpo.sample(row['prompt'],obs,parameters,return_token_ids=True)
                        row['candidates'].append(sampled)
                        row['candidate_meta'].append({'parameters':parameters,
                            'finish_reason':choice.get('finish_reason'),'usage':data.get('usage',{}),
                            'returned_model':data.get('model'),'latency_seconds':time.monotonic()-started,
                            'prompt_token_ids':data['prompt_token_ids'],'output_token_ids':choice['token_ids']})
                        write_trace(trace,rows)
                    if 'selection' not in row:
                        started = time.monotonic()
                        if method=='arm5':
                            response=post_json(os.environ['GIG_SELECTOR_ENDPOINT']+'/select',{**row,'history':history_for_selector(history)})
                            index,meta=response['choice'],response['meta']
                            assert not meta['fallback'], 'Local selector parse failure'
                        elif teacher is None:
                            index,meta = 0,{'fallback':False,'charged_usd':0}
                        else:
                            index,meta = teacher.select(obs,history_for_selector(history),row['candidates'])
                        assert type(index) is int and 0 <= index < count
                        row.update(selection=index+1,action=row['candidates'][index]['action'],
                                   selector_meta={**meta,'latency_seconds':time.monotonic()-started})
                        write_trace(trace,rows)
                    audit(row,method,study_hash)
                    obs,reward,done,info = env.step(selected(row))
                    row['outcome'] = {'reward':reward,'done':bool(done),'diagnostics':info,
                                      'next_observation_signature':original.signature(obs)}
                    history.append(row)
                    write_trace(trace,rows)
                    save(summary,summarize(base,rows,'running'))
                result = summarize(base,rows,'completed')
            except ContextWindowExceeded:
                result = summarize(base,rows,'context_exhausted')
            except Exception as exc:
                save(summary,summarize(base,rows,'infrastructure_error',error_type=type(exc).__name__))
                traceback.print_exc()
                return 1
            save(summary,result)
            print(json.dumps({'finished':task_index+1,'total':len(records),**result}),flush=True)
        save(folder/'complete.json',{'passed':True,'tasks':len(records),'study_sha256':study_hash})
        return 0
    finally:
        if owns_environment:
            env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',choices=['gigpo'],required=True)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--task-limit',type=int,choices=[0,5],default=0)
    args = p.parse_args()
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGUSR1,interrupted)
    methods = (os.environ['GIG_METHOD'],)
    # One native world for both deployment methods. Each task reset still uses
    # the locked manifest and seed; reinitialization must not regenerate prices.
    env = original.environment()
    try:
        for method in methods:
            code = evaluate(method,args.endpoint,args.deadline,
                            deployment=bool(args.task_limit),env=env)
            if code:
                return code
        return 0
    finally:
        env.close()

if __name__=='__main__':
    sys.exit(main())
