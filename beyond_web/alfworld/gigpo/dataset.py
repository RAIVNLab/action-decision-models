"""Admission and immutable common panels: no outcomes in teacher/student inputs."""
from alf_common import *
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
        text,fallback=original.prompt(obs,history)
        assert text==row['prompt'] and fallback==row['prompt_fallback']
        assert row['action']==row['candidates'][row['selection']-1]['action']
        messages=selection_messages(obs,public_history,row['candidates'])
        assert row['selector_meta']['prompt_hash']==json_hash(messages)
        history.append(row)
        reason=admission_reason(dict(row,teacher_selection=row['selection'],teacher_meta=row['selector_meta'],benchmark='alfworld_text'))
        if reason: continue
        state=json_hash([row['task_id'],row['observation'],public_history])
        if state in seen: continue
        seen.add(state)
        metas=row['candidate_meta']; prefixes=[m['prompt_token_ids'] for m in metas]
        assert len(metas)==5 and all(p==prefixes[0] for p in prefixes)
        for i,(c,m) in enumerate(zip(row['candidates'],metas)):
            assert c==candidate(c['raw'])
            assert m['parameters']==generation_parameters('sol5',row['task_id'],row['step'],i,row.get('rollout_index',0))
        identity=json_hash([state,row['candidates']])
        picked=row['selection']; actions=[c['action'].strip() for c in row['candidates']]
        hits=[a==actions[picked-1] for a in actions]
        panel=dict(id=identity,state_id=state,benchmark='alfworld_text',partition=task['partition'],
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
    return result

def update_collection(study, summary_path=None, load_records=True):
    index=RUN/'accepted-index.json'
    current=read(index) if index.exists() else {'completed_tasks':[],'chunks':[]}
    done=set(current['completed_tasks']); chunks=current['chunks']
    task_counts=current.get('task_counts',{});seen_states=set(current.get('state_ids',[]))
    tasks={t['task_id']:t for t in study['training_tasks']}
    counts={lane:sum(c['count'] for c in chunks if c['partition']==lane) for lane in ('train','development')}
    paths=[summary_path] if summary_path else sorted((RUN/'collection-episodes/sol5').glob('*.summary.json'))
    changed=False
    for path in paths:
        summary=read(path)
        rollout_id=summary.get('rollout_id',summary['task_id'])
        if summary.get('status') not in TERMINAL or rollout_id in done: continue
        task=tasks[summary['task_id']]; lane=task['partition']
        assert summary['study_sha256']==digest(RUN/'study.json')
        assert summary['task_manifest_sha256']==study['training_manifest_sha256']
        candidates=accepted_for_episode(summary,task)
        target=5000 if lane=='train' else 500
        candidates=[r for r in candidates if r['panel']['state_id'] not in seen_states]
        chosen=candidates[:max(0,min(target-counts[lane],10-task_counts.get(task['task_id'],0)))]
        if chosen:
            dest=RUN/'accepted'/(json_hash(rollout_id)[:16]+'.json.gz')
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_suffix('.tmp')
            with gzip.open(temp,'wt') as out: json.dump(chosen,out)
            temp.replace(dest)
            chunks.append(dict(path=str(dest),sha256=digest(dest),partition=lane,count=len(chosen)))
        counts[lane]+=len(chosen)
        task_counts[task['task_id']]=task_counts.get(task['task_id'],0)+len(chosen)
        seen_states.update(r['panel']['state_id'] for r in chosen)
        done.add(rollout_id); changed=True
    if changed:
        save(index,{'completed_tasks':sorted(done),'chunks':chunks,'task_counts':task_counts,'state_ids':sorted(seen_states)})
    status=dict(counts=counts,targets={'train':5000,'development':500},episodes=len(done),
        complete=counts=={'train':5000,'development':500},updated_at=time.time())
    save(RUN/'collection.json',status)
    (RUN/'status.md').write_text('# GiGPO ALFWorld selector training\n\n'+
        f"Collected: {counts['train']}/5000 training, {counts['development']}/500 development states; {len(done)} episodes.\n"+
        'Training status: see workflow.json; complete means both final training receipts passed.\n')
    records=[]
    if load_records:
        for chunk in chunks:
            assert digest(chunk['path'])==chunk['sha256']
            with gzip.open(chunk['path'],'rt') as f: records.extend(json.load(f))
    return records,counts


def prepare(mode):
    compute_only(); study=verify()
    records,counts=update_collection(study)
    target={'train':16,'development':4} if mode=='validation' else {'train':3531,'development':410}
    selected=[]
    for lane,n in target.items():
        pool=[r for r in records if r['panel']['partition']==lane]
        assert len(pool)>=n
        selected.extend(pool[:n])
    directory=RUN/mode
    if (directory/'prepared.json').exists(): verify_prepared(mode); return
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ACTOR)
    from candidate_tokens import candidate_tokens_from_ids
    fixture='<think>compare products</think><action>click[x]</action>'
    exact=tokenizer.encode(fixture,add_special_tokens=False)
    normalized,spans=candidate_tokens_from_ids(tokenizer,exact)
    assert normalized[:-1]==exact and spans['thought'] and spans['action']
    assert 'compare products' in tokenizer.decode(normalized[slice(*spans['thought'])])
    assert 'click[x]' in tokenizer.decode(normalized[slice(*spans['action'])])
    assert candidate_tokens_from_ids(tokenizer,normalized)[0]==normalized
    panels=[r['panel'] for r in selected]
    for panel in panels:
        ids=tokenizer.apply_chat_template([{'role':'user','content':panel['actor_prompt']}],tokenize=True,add_generation_prompt=True,return_dict=False)
        assert ids==panel['prompt_token_ids'] and len(ids)+4096<=16384
        for candidate_row,ids in zip(panel['candidates'],panel['candidate_token_ids']):
            assert tokenizer.decode(ids,skip_special_tokens=True)==candidate_row['raw'], 'Candidate token/text mismatch'
    flat=[{**r['panel'],'sft':r['sft']} for r in selected]
    validate_shared(flat,target['train'],target['development'])
    dataset=directory/'alfworld_text/dataset'
    save(dataset/'panels.json',panels); save(dataset/'records.json',flat)
    for lane in target:
        save(dataset/('sft_'+lane+'.json'),[r['sft'] for r in flat if r['partition']==lane])
    save(dataset/'dataset_info.json',read(ADM_TRAINING_RUN/'research/alfworld_text/dataset/dataset_info.json'))
    from adm_text_envs.config import load_config
    from adm_text_envs.jobs.iterative_training import training_config,prepare_encoding
    cfg=training_config(load_config((ROOT/'configs/iterative_adm_v6i.yaml').read_text()),dataset,SCRATCH/mode/'alfworld_text/sft-checkpoints','sft')
    cfg.update(tokenized_path=str(SCRATCH/mode/'alfworld_text/tokenized-sft'),
        eval_strategy='steps',eval_steps=50,save_steps=50,save_strategy='steps',
        load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
        prediction_loss_only=True,save_total_limit=2)
    if mode=='validation': cfg.update(max_steps=8,gradient_accumulation_steps=1,logging_steps=1,save_steps=4,eval_steps=4)
    cfg.pop('resume_from_checkpoint',None)
    prepare_encoding(cfg,dataset); save(directory/'alfworld_text/sft-config.json',cfg)
    files={str(p.relative_to(directory)):digest(p) for p in dataset.glob('*.json')}
    files['alfworld_text/sft-config.json']=digest(directory/'alfworld_text/sft-config.json')
    save(directory/'prepared.json',dict(passed=True,mode=mode,files=files,counts=target,
        study_sha256=digest(RUN/'study.json'),exact_actor_tokens=True,shared_panels=True))

if __name__=='__main__': prepare(sys.argv[1])
