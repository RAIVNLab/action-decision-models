from alf_common import *
import math, shutil, subprocess
def sft(mode, env, stop_at=0, seconds=21000):
    import torch
    directory = RUN / mode / env
    cfg = read(directory/'sft-config.json')
    audit = read(directory/'dataset/sft-encoding-audit.json')
    assert audit['passed'] and audit['cutoff_len'] == cfg['cutoff_len']
    for name, sha in audit['files_sha256'].items(): assert digest(directory/'dataset'/name) == sha
    from checkpoint_store import restore,STORE
    output=Path(os.environ['TMPDIR'])/'training-output'
    restore(output)
    cfg['output_dir']=str(output)
    checkpoints = sorted(output.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    resumed = 0
    if checkpoints:
        checkpoint = checkpoints[-1]
        for name in ['optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json']:
            assert (checkpoint/name).exists(), 'Incomplete resume checkpoint: '+name
        cfg['resume_from_checkpoint'] = str(checkpoint)
        resumed = read(checkpoint/'trainer_state.json')['global_step']
    run_config = directory/'sft-active.json'; save(run_config,cfg)
    logdir=directory/'sft-logs'; logdir.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'-u',str(HERE/'local_sft_entry.py'),str(run_config),
             '--seconds',str(seconds)]
    if stop_at: command += ['--stop-at',str(stop_at)]
    start=time.monotonic()
    with (logdir/(f'job-{os.environ["SLURM_JOB_ID"]}-resume-{resumed}.log')).open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    state=read(output/'trainer_state.json')
    losses=[r['loss'] for r in state['log_history'] if 'loss' in r]
    assert losses and all(math.isfinite(x) for x in losses)
    assert any('eval_loss' in x and math.isfinite(x['eval_loss']) for x in state['log_history'])
    if stop_at:
        assert state['global_step']==stop_at
        save(directory/'sft-interruption.json',{'step':stop_at,'checkpoint':str(output/f'checkpoint-{stop_at}'),
            'seconds':time.monotonic()-start,'planned_max_steps':state['max_steps']})
        return
    if state['global_step'] < state['max_steps']: raise SystemExit(75)
    final=directory/'sft-adapter'; final.mkdir(parents=True,exist_ok=True)
    for name in ['adapter_model.safetensors','adapter_config.json']:
        shutil.copy2(output/name,final/name)
    save(final/'training-provenance.json',{'prepared_sha256':digest(RUN/mode/'prepared.json'),
        'config_sha256':digest(directory/'sft-config.json'),'selected_checkpoint':state['best_model_checkpoint'],
        'validation_only':mode=='validation'})
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    from adm_text_envs.reference import integration
    model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda'})
    model=PeftModel.from_pretrained(model,str(final)).eval()
    processor=AutoProcessor.from_pretrained(MODEL)
    records=[r for r in read(directory/'dataset/records.json') if r['partition']=='development']
    panels={p['id']:p for p in read(directory/'dataset/panels.json')}
    # All development examples for validation; a bounded native-image reload probe
    # after research fits. Full closed-loop evaluation is a separate stage.
    if mode=='research': records=records[:8]
    predictions=[]
    for record in records:
        messages=[]; images=iter(record['sft']['images'])
        for m in record['sft']['messages'][:-1]:
            blocks=[]; parts=m['content'].split('<image>')
            for j,part in enumerate(parts):
                if part: blocks.append({'type':'text','text':part})
                if j<len(parts)-1: blocks.append({'type':'image','image':next(images)})
            messages.append({'role':m['role'],'content':blocks})
        renderer=processor if record['sft']['images'] else processor.tokenizer
        encoded=renderer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,
            return_dict=True,return_tensors='pt',
            **({'processor_kwargs':{'min_pixels':65536,'max_pixels':262144}} if record['sft']['images'] else {}))
        inputs={k:v.cuda() for k,v in encoded.items()}
        with torch.inference_mode():
            logits=model(**inputs,logits_to_keep=1).logits
            assert torch.isfinite(logits).all()
            generated=model.generate(**inputs,max_new_tokens=32,do_sample=False)
        text=processor.tokenizer.decode(generated[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        try: pick=integration.parse_selection(text,5)
        except (ValueError,TypeError,KeyError): pick=None
        panel=panels[record['id']]
        predictions.append({'id':record['id'],'text':text,'picked_index':pick,
            'strict_hit':pick is not None and pick+1==panel['teacher_selection'],
            'equivalent_hit':pick is not None and panel['equivalence_target'][pick]>0})
    save(directory/'sft-result.json',{'passed':True,'validation_only':mode=='validation',
        'global_step':state['global_step'],'resumed_from_step':resumed,'losses':losses,
        'train_seconds_this_attempt':time.monotonic()-start,'finite_reloaded_logits':True,
        'checkpoint_selection':'development loss; not untouched test',
        'adapter_sha256':digest(final/'adapter_model.safetensors'),'predictions':predictions,
        'strict_agreement':sum(x['strict_hit'] for x in predictions)/len(predictions),
        'equivalent_agreement':sum(x['equivalent_hit'] for x in predictions)/len(predictions),
        'valid_index_fraction':sum(x['picked_index'] is not None for x in predictions)/len(predictions),
        'task_success_measured':False})
    # Both the selected final weights and reload receipt are durable before pruning.
    assert digest(output/'adapter_model.safetensors')==digest(final/'adapter_model.safetensors')
    save(directory/'final-trainer-state.json',state)
    removed=[]
    for checkpoint in output.glob('checkpoint-*'):
        if checkpoint.is_dir():
            removed.append(str(checkpoint));shutil.rmtree(checkpoint)
    (output/'adapter_model.safetensors').unlink()
    # Only after final reload succeeds; completed training needs no optimizer backup.
    for backup in STORE.glob('checkpoint-*.tar.gz'):
        backup.unlink();backup.with_suffix('.manifest.json').unlink(missing_ok=True)
    if (STORE/'latest.json').exists():(STORE/'latest.json').rename(STORE/'completed.json')
    save(directory/'checkpoint-cleanup.json',{'final_adapter_sha256':digest(final/'adapter_model.safetensors'),'removed_completed_checkpoints':removed,'only_after_successful_reload':True})


if __name__=='__main__':
    mode=sys.argv[1];compute_only();verify_prepared(mode)
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1')))
    sft(mode,'alfworld_text',seconds=2400 if mode=='validation' else 24000)
