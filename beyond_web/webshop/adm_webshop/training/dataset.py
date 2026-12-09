"""Admission and immutable common panels: no outcomes in teacher/student inputs."""
from adm_text_envs.config import load_config
from adm_webshop.training.common import *
from adm_text_envs.iterative_data import partition
from adm_text_envs.runtime import ADM_TRAINING_RUN
from adm_text_envs.collection_policy import admission_reason
from adm_text_envs.reference import sharegpt_messages
import gzip

SPLIT={'development_group_modulus':10,'development_group_bucket':1}

def accepted_for_episode(summary, task):
    with gzip.open(summary['trajectory'],'rt') as f: rows=[json.loads(x) for x in f]
    result=[]; seen=set(); history=[]
    for row in rows:
        assert row['study_sha256']==summary['study_sha256'] and row['task_id']==task['task_id']
        if 'outcome' not in row: break
        obs=Observation(**row['observation'])
        public_history=history_for_selector(history)
        text,fallback=actor.prompt(obs,history)
        assert text==row['prompt'] and fallback==row['prompt_fallback']
        assert row['action']==row['candidates'][row['selection']-1]['action']
        messages=selection_messages(obs,public_history,row['candidates'])
        assert row['selector_meta']['prompt_hash']==json_hash(messages)
        history.append(row)
        reason=admission_reason(dict(row,teacher_selection=row['selection'],teacher_meta=row['selector_meta'],benchmark='webshop'))
        if reason: continue
        state=json_hash([row['task_id'],row['observation'],public_history])
        if state in seen: continue
        seen.add(state)
        metas=row['candidate_meta']; prefixes=[m['prompt_token_ids'] for m in metas]
        assert len(metas)==5 and all(p==prefixes[0] for p in prefixes)
        for i,(c,m) in enumerate(zip(row['candidates'],metas)):
            assert c==candidate(c['raw'])
            assert m['parameters']==generation_parameters('sol5',row['task_id'],row['step'],i)
        identity=json_hash([state,row['candidates']])
        picked=row['selection']; actions=[c['action'].strip() for c in row['candidates']]
        hits=[a==actions[picked-1] for a in actions]
        panel=dict(id=identity,state_id=state,benchmark='webshop',partition=task['partition'],
            task_id=task['task_id'],group_id=task['group_id'],images=[],
            source={'trajectory':summary['trajectory'],'step':row['step']},actor_prompt=row['prompt'],
            prompt_token_ids=prefixes[0],actor_prompt_tokens=len(prefixes[0]),
            candidate_token_ids=[m['output_token_ids'] for m in metas],
            token_ids_provenance='vllm-return-token-ids-exact-v1',candidates=row['candidates'],
            teacher_selection=picked,equivalence_target=[float(h)/sum(hits) for h in hits],
            finish_reasons=[m['finish_reason'] for m in metas])
        sft={'messages':sharegpt_messages(messages)+[{'role':'assistant','content':json.dumps({'selection':picked})}], 'images':[]}
        result.append(dict(panel=panel,sft=sft))
    result.sort(key=lambda r:stable_seed(42,r['panel']['id'],'task-cap'))
    return result[:10]

def update_collection(study, summary_path=None, load_records=True):
    index=RUN/'accepted-index.json'
    current=read(index) if index.exists() else {'completed_tasks':[],'chunks':[]}
    done=set(current['completed_tasks']); chunks=current['chunks']
    tasks={t['task_id']:t for t in study['tasks']}
    counts={lane:sum(c['count'] for c in chunks if c['partition']==lane) for lane in ('train','development')}
    paths=[summary_path] if summary_path else sorted((RUN/'episodes/sol5').glob('*.summary.json'))
    changed=False
    for path in paths:
        summary=read(path)
        if summary.get('status') not in TERMINAL or summary['task_id'] in done: continue
        task=tasks[summary['task_id']]; lane=task['partition']
        assert summary['study_sha256']==digest(RUN/'study.json')
        candidates=accepted_for_episode(summary,task)
        target=5000 if lane=='train' else 500
        chosen=candidates[:max(0,target-counts[lane])]
        if chosen:
            dest=RUN/'accepted'/(json_hash(task['task_id'])[:16]+'.json.gz')
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.tmp')
            with gzip.open(temp,'wt') as out: json.dump(chosen,out)
            temp.replace(dest)
            chunks.append(dict(path=str(dest),sha256=digest(dest),partition=lane,count=len(chosen)))
        counts[lane]+=len(chosen)
        done.add(task['task_id']); changed=True
    if changed:
        save(index,{'completed_tasks':sorted(done),'chunks':chunks})
    status=dict(counts=counts,targets={'train':5000,'development':500},episodes=len(done),
        complete=counts=={'train':5000,'development':500},updated_at=time.time())
    save(RUN/'collection.json',status)
    (RUN/'status.md').write_text('# GiGPO full catalog + human goals\n\n'+
        f"Collected: {counts['train']}/5000 training, {counts['development']}/500 development states; {len(done)} episodes.\n"+
        'Training status: see workflow.json; complete means both final training receipts passed.\n')
    records=[]
    if load_records:
        for chunk in chunks:
            assert digest(chunk['path'])==chunk['sha256']
            with gzip.open(chunk['path'],'rt') as f: records.extend(json.load(f))
    return records,counts


def initial():
    compute_only()
    # Existing actor checkpoint, prompt, parser and environment are frozen inputs.
    import paired
    base=paired.verify()
    if (RUN/'study.json').exists(): verify(); return
    env=actor.environment()
    try:
        assert json_hash(env.env.server.goals)==base['ordered_goals_sha256']
        from adm_text_envs.collection_policy import ordered_tasks
        tasks=ordered_tasks(env.manifest('train'),42,0)
        for t in tasks:
            t['partition']=partition(t['group_id'],SPLIT)
            assert t['index']>=1500 and t['partition'] in ('train','development')
        test_ids={t['task_id'] for t in base['tasks']}
        pilot_groups={t['group_id'] for t in env.manifest('pilot')}
        assert not test_ids & {t['task_id'] for t in tasks}
        assert not pilot_groups & {t['group_id'] for t in tasks}
        for lane in ('train','development'):
            assert sum(t['partition']==lane for t in tasks)*10 >= (5000 if lane=='train' else 500)
        hashes=dict(base['source_hashes'])
        for folder in (HERE,ROOT/'adm_text_envs/adm_training'):
            hashes.update({relname(p):digest(p) for p in folder.glob('*.py')})
        for name in ('adm_webshop/training/job.sh','adm_text_envs/jobs/iterative_training.py','adm_text_envs/jobs/native_training_images.py',
                     'adm_text_envs/collection_policy.py','adm_text_envs/iterative_data.py'):
            hashes[name]=digest(source(name))
        study=dict(base,id=RUN.name,tasks=tasks,source_hashes=hashes,
            base_study_sha256=digest(BASE_RUN/'study.json'),targets={'train':5000,'development':500},
            selector_model=MODEL,
            teacher_config=teacher_config(),task_split_policy=SPLIT,
            authorization='2026-10-29 user requests 5k GiGPO human-goal data and the SelectionADM',
            max_states_per_task=10,official_test_used_for_training=False)
        save(RUN/'study.json',study)
        save(RUN/'gigpo-verified.json',read(BASE_RUN/'gigpo-verified.json'))
    finally: env.close()
    assert GPTSelector(teacher_config()).key
    verify()
    save(RUN/'initial.json',{'passed':True,'tasks':len(tasks),'job_id':os.environ['SLURM_JOB_ID']})


def prepare(mode):
    compute_only(); study=verify()
    records,counts=update_collection(study)
    target={'train':16,'development':4} if mode=='validation' else {'train':5000,'development':500}
    selected=[]
    for lane,n in target.items():
        pool=[r for r in records if r['panel']['partition']==lane]
        assert len(pool)>=n
        selected.extend(pool[:n])
    directory=RUN/mode
    if (directory/'prepared.json').exists(): verify_prepared(mode); return
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ACTOR)
    panels=[r['panel'] for r in selected]
    for panel in panels:
        ids=tokenizer.apply_chat_template([{'role':'user','content':panel['actor_prompt']}],tokenize=True,add_generation_prompt=True,return_dict=False)
        assert ids==panel['prompt_token_ids'] and len(ids)+4096<=16384
        for candidate_row,ids in zip(panel['candidates'],panel['candidate_token_ids']):
            assert tokenizer.decode(ids,skip_special_tokens=True)==candidate_row['raw'], 'Candidate token/text mismatch'
    flat=[{**r['panel'],'sft':r['sft']} for r in selected]
    validate_shared(flat,target['train'],target['development'])
    dataset=directory/'webshop/dataset'
    save(dataset/'panels.json',panels); save(dataset/'records.json',flat)
    for lane in target:
        save(dataset/('sft_'+lane+'.json'),[r['sft'] for r in flat if r['partition']==lane])
    save(dataset/'dataset_info.json',read(ADM_TRAINING_RUN/'research/webshop/dataset/dataset_info.json'))
    import yaml
    from adm_text_envs.jobs.iterative_training import training_config,prepare_encoding
    cfg=training_config(load_config((ROOT/'configs/iterative_adm_v6i.yaml').read_text()),dataset,SCRATCH/mode/'webshop/sft-checkpoints','sft')
    cfg.update(tokenized_path=str(SCRATCH/mode/'webshop/tokenized-sft'),
        eval_strategy='steps',eval_steps=50,save_steps=50,save_strategy='steps',
        load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
        prediction_loss_only=True,save_total_limit=2)
    if mode=='validation': cfg.update(max_steps=8,gradient_accumulation_steps=1,logging_steps=1,save_steps=4,eval_steps=4)
    cfg.pop('resume_from_checkpoint',None)
    prepare_encoding(cfg,dataset); save(directory/'webshop/sft-config.json',cfg)
    files={str(p.relative_to(directory)):digest(p) for p in dataset.glob('*.json')}
    files['webshop/sft-config.json']=digest(directory/'webshop/sft-config.json')
    save(directory/'prepared.json',dict(passed=True,mode=mode,files=files,counts=target,
        study_sha256=digest(RUN/'study.json'),exact_actor_tokens=True,shared_panels=True))

if __name__=='__main__':
    if sys.argv[1]=='initial': initial()
    else: prepare(sys.argv[1])
