"""Freeze identical panels for both methods and tokenize before reserving GPUs."""
from adm_text_envs.config import load_config
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adm_text_envs.adm_training.common import *


def make_panel(record, study, processor, task, pilot_groups):
    from adm_text_envs.core import Observation, actor_prompt, image_data_uri, json_hash
    from adm_text_envs.iterative_data import validate_partition, convert
    from adm_text_envs.collection_policy import content_state_id
    from adm_text_envs.reference import integration
    row = next(json.loads(line) for line in Path(record['source']['trajectory']).read_text().splitlines()
               if json.loads(line)['step'] == record['source']['step'])
    lane = validate_partition(row, study)
    rebuilt = convert(row, study)
    # Collection normalizes image paths to their content hashes before assigning
    # state IDs, whereas convert() alone retains the path-based legacy identity.
    assert rebuilt and rebuilt['sft'] == record['sft']
    assert content_state_id(row) == record['state_id']
    assert json_hash([record['state_id'], row['candidates']]) == record['id']
    assert task['split'] == 'train' and task['group_id'] == row['group_id']
    assert row['group_id'] not in pilot_groups
    if record['benchmark'] == 'webshop':
        assert task['index'] >= 1500
    else:
        assert '/train/' in task['path']
    obs = Observation(**row['observation'])
    content = [{'type': 'text', 'text': actor_prompt(obs, row['history'], record['benchmark'])}]
    content += [{'type': 'image', 'image': p} for p in obs.images]
    served = [content[0]] + [{'type': 'image_url', 'image_url': {'url': image_data_uri(p)}} for p in obs.images]
    assert json_hash([{'role': 'user', 'content': served}]) == row['actor_meta']['prompt_hash']
    renderer = processor if obs.images else processor.tokenizer
    encoded = renderer.apply_chat_template([{'role': 'user', 'content': content}], tokenize=True,
        add_generation_prompt=True, enable_thinking=True, return_dict=True,
        **({'processor_kwargs': {'min_pixels': 65536, 'max_pixels': 262144}} if obs.images else {}))
    ids = encoded['input_ids']
    if hasattr(ids, 'tolist'): ids = ids.tolist()
    if ids and isinstance(ids[0], list): ids = ids[0]
    exact = row['actor_meta'].get('output_token_ids')
    if exact:
        assert ids == row['actor_meta']['prompt_token_ids']
    eos = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    reconstructed = []
    for text in row['actor_meta']['raw']:
        tokens = processor.tokenizer.encode(text, add_special_tokens=False)
        if not tokens or tokens[-1] != eos: tokens.append(eos)
        reconstructed.append(tokens)
    selected = integration.parse_selection(row['teacher_meta']['text'], 5)
    assert selected + 1 == row['teacher_selection']
    assert json.loads(record['sft']['messages'][-1]['content'])['selection'] == selected + 1
    actions = [x['action'].strip() for x in row['candidates']]
    hits = [a == actions[selected] for a in actions]
    assert len(ids) + 1024 <= 262144
    return dict(id=record['id'], state_id=record['state_id'], benchmark=record['benchmark'],
        partition=lane, task_id=record['task_id'], group_id=record['group_id'], source=record['source'],
        actor_prompt_hash=row['actor_meta']['prompt_hash'], actor_prompt_tokens=len(ids), images=obs.images,
        candidates=row['candidates'], teacher_selection=selected+1,
        equivalence_target=[float(x)/sum(hits) for x in hits], candidate_token_ids=exact or reconstructed,
        token_ids_provenance='vllm-return-token-ids-exact-v1' if exact else 'reencoded-saved-response-plus-eos-not-captured-generation',
        finish_reasons=row['actor_meta']['finish_reasons'])


def main(mode):
    compute_only(); check_freeze()
    import yaml
    from transformers import AutoProcessor
    from adm_text_envs.jobs.iterative_training import training_config, prepare_encoding
    study = load_config((ROOT / 'configs/iterative_adm_v6i.yaml').read_text())
    directory = RUN / mode
    if (directory / 'prepared.json').exists():
        verify_prepared(mode); print('Verified existing frozen preparation', flush=True); return
    source = SOURCE / 'datasets' / ('round0-2500' if mode == 'validation' else 'round0-5000')
    ready = read(source / 'ready.json')
    assert ready['audited'] and ready['development_per_environment'] == 500
    if mode == 'research':
        assert ready['training_per_environment'] == 5000
        assert read(source / 'training-readiness.json')['passed']
    processor = AutoProcessor.from_pretrained(MODEL)
    receipt = {'passed': False, 'mode': mode, 'source': str(source), 'source_sha256': {},
               'environments': {}, 'files': {}, 'images': {}, 'source_trajectories': {},
               'label_type': 'Sol-pre-execution-choice', 'same_panels_for_both_methods': True,
               'full_actor_history': True, 'job_id': os.environ['SLURM_JOB_ID']}
    for env in ENVS:
        original = source / env
        before = digest(original / 'records.json')
        records = read(original / 'records.json')
        if mode == 'validation': records = choose_records(records)
        counts = (32, 8) if mode == 'validation' else (5000, 500)
        validate_shared(records, *counts)
        tasks = {x['task_id']: x for x in read(SOURCE / 'manifests' / (env + '.json'))['tasks']}
        pilot = {x['group_id'] for x in read(SOURCE / 'manifests' / (env + '-evaluation.json'))['tasks']}
        if mode == 'research':
            # The source cohort's candidate panels; the file name is frozen in its readiness hashes.
            panel_path = original / 'head-panels.jsonl'
            panels = [json.loads(line) for line in panel_path.read_text().splitlines()]
            assert {p['id'] for p in panels} == {r['id'] for r in records}
            hashes = read(source / 'training-readiness.json')['dataset_sha256'][env]
            assert digest(panel_path) == hashes['head-panels.jsonl'] and before == hashes['records.json']
        else:
            panels = [make_panel(r, study, processor, tasks[r['task_id']], pilot) for r in records]
        assert before == digest(original / 'records.json'), 'Source changed during preparation'
        dataset = directory / env / 'dataset'
        save(dataset / 'records.json', records)
        save(dataset / 'panels.json', panels)
        save(dataset / 'dataset_info.json', read(original / 'dataset_info.json'))
        for lane in ('train', 'development'):
            save(dataset / ('sft_' + lane + '.json'), [r['sft'] for r in records if r['partition'] == lane])
        output = SCRATCH / mode / env / 'sft-checkpoints'
        cfg = training_config(study, dataset, output, 'sft')
        cfg.update(tokenized_path=str(SCRATCH / mode / env / 'tokenized-sft'),
                   eval_strategy='steps', eval_steps=50, save_steps=50, save_strategy='steps',
                   load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
                   prediction_loss_only=True, save_total_limit=2)
        if mode == 'validation':
            cfg.update(max_steps=8, gradient_accumulation_steps=1, logging_steps=1, save_steps=4, eval_steps=4)
        cfg.pop('resume_from_checkpoint', None)
        prepare_encoding(cfg, dataset)
        save(directory / env / 'sft-config.json', cfg)
        receipt['source_sha256'][env] = before
        receipt['environments'][env] = {'train': counts[0], 'development': counts[1],
            'ids': [r['id'] for r in records], 'maximum_actor_tokens': max(p['actor_prompt_tokens'] for p in panels),
            'native_image_counts': sorted({len(p['images']) for p in panels}),
            'exact_token_panels': sum(p['token_ids_provenance'].startswith('vllm') for p in panels)}
        for p in panels:
            for path in p['images']:
                if path not in receipt['images']: receipt['images'][path] = digest(path)
            path = p['source']['trajectory']
            if path not in receipt['source_trajectories']: receipt['source_trajectories'][path] = digest(path)
        print(json.dumps({'prepared': env, **receipt['environments'][env]}), flush=True)
    for env in ENVS:
        for path in (directory / env / 'dataset').glob('*.json'):
            receipt['files'][str(path.relative_to(directory))] = digest(path)
        path = directory / env / 'sft-config.json'
        receipt['files'][str(path.relative_to(directory))] = digest(path)
    receipt.update(passed=True, completed_at=time.time())
    save(directory / 'prepared.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['validation', 'research'])
    main(parser.parse_args().mode)
