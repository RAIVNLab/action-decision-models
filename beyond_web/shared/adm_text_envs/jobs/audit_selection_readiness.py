"""Audit of saved labels and reconstructable selection-head inputs (no GPU needed)."""
from adm_text_envs.config import load_config
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adm_text_envs.core import Observation, actor_prompt, image_data_uri, json_hash, parse_action
from adm_text_envs.iterative_data import validate_partition
from adm_text_envs.reference import integration
from adm_text_envs.iterative_collect import save_json
from adm_text_envs.jobs.collection_encoding import NativeEncoder
from adm_text_envs.jobs.collection_workflow import validate_frozen, digest


def quantiles(values):
    ordered = sorted(values)
    return {str(q): ordered[min(len(ordered)-1, int(len(ordered)*q/100))]
            for q in (50, 90, 95, 99, 100)} if ordered else {}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset', choices=['audited-current', 'round0-2500', 'round0-5000'], default='audited-current')
    args = parser.parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Dataset auditing requires Slurm')
    study = load_config(args.config.read_text())
    base = load_config((ROOT / study['base_experiment']).read_text())
    root = Path(study['artifact_root']) / study['study_id']
    validate_frozen(study, base, root)
    encoder = NativeEncoder(study, root)
    tokenizer, processor = encoder.module['tokenizer'], encoder.module['processor']
    end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    results, data_hashes = {}, {}
    for benchmark in study['benchmarks']:
        directory = root / 'datasets' / args.dataset / benchmark
        records = json.loads((directory / 'records.json').read_text())
        manifest = json.loads((root / 'manifests' / (benchmark + '.json')).read_text())
        tasks = {r['task_id']: r for r in manifest['tasks']}
        pilot = json.loads((root / 'manifests' / (benchmark + '-evaluation.json')).read_text())
        pilot_groups = {r['group_id'] for r in pilot['tasks']}
        counters = Counter()
        groups, task_ids, types = defaultdict(set), defaultdict(set), defaultdict(Counter)
        positions, finishes = Counter(), Counter()
        lengths, panel_diversity, equivalence_sizes = [], Counter(), Counter()
        source_records = defaultdict(dict)
        for record in records:
            source_records[record['source']['trajectory']][record['source']['step']] = record
        head_file = directory / 'head-panels.jsonl'
        with head_file.open('w') as output:
            for source, selected in sorted(source_records.items()):
                visited = set()
                for line in Path(source).read_text().splitlines():
                    row = json.loads(line)
                    if row['step'] not in selected:
                        continue
                    record = selected[row['step']]
                    visited.add(row['step'])
                    lane = validate_partition(row, study)
                    task = tasks[row['task_id']]
                    assert task['split'] == 'train' and task['group_id'] == row['group_id']
                    assert row['group_id'] not in pilot_groups
                    if benchmark == 'webshop':
                        assert task['index'] >= 1500
                    else:
                        assert '/train/' in task['path']
                    groups[lane].add(row['group_id'])
                    task_ids[lane].add(row['task_id'])
                    types[lane][task.get('task_type', 'shopping')] += 1
                    teacher_index = integration.parse_selection(row['teacher_meta']['text'], 5)
                    assert teacher_index + 1 == row['teacher_selection']
                    expected = json.loads(record['sft']['messages'][-1]['content'])['selection']
                    assert expected == teacher_index + 1
                    positions[str(teacher_index + 1)] += 1
                    obs = Observation(**row['observation'])
                    text = actor_prompt(obs, row['history'], benchmark)
                    content = [{'type': 'text', 'text': text}] + [
                        {'type': 'image_url', 'image_url': {'url': image_data_uri(p)}} for p in obs.images]
                    assert json_hash([{'role': 'user', 'content': content}]) == row['actor_meta']['prompt_hash']
                    counters['actor_prompt_hash_verified'] += 1
                    params = row['actor_meta']['request_parameters']
                    assert params['max_tokens'] == 1024 and params['temperature'] == 0.7
                    assert params['top_p'] == 0.9 and params['model'] == study['student_model_id']
                    candidates = row['candidates']
                    assert len(candidates) == len(row['actor_meta']['raw']) == 5
                    raw_complete = True
                    reconstructed = []
                    for i, raw in enumerate(row['actor_meta']['raw']):
                        parsed = integration.split_response(raw)
                        parsed['action'] = parse_action(parsed['action'])
                        if any(parsed[k] != candidates[i][k] for k in ('thought', 'action')):
                            raw_complete = False
                            counters['raw_response_reconstruction_mismatch_candidates'] += 1
                        ids = tokenizer.encode(raw, add_special_tokens=False)
                        if not ids or ids[-1] != end:
                            ids.append(end)
                        reconstructed.append(ids)
                    if raw_complete:
                        counters['head_text_reconstructable'] += 1
                    else:
                        counters['head_text_incomplete'] += 1
                    # Existing traces have no original generated-token IDs. These
                    # sequences use the upstream text-plus-EOS training convention.
                    original_ids = row['actor_meta'].get('output_token_ids')
                    if original_ids:
                        assert len(original_ids) == 5 and all(original_ids)
                    counters['original_token_ids_present' if original_ids else 'original_token_ids_missing'] += 1
                    actions = [c['action'].strip() for c in candidates]
                    equivalent = [i for i, action in enumerate(actions) if action == actions[teacher_index]]
                    target = [1/len(equivalent) if i in equivalent else 0 for i in range(5)]
                    assert abs(sum(target)-1) < 1e-8
                    panel_diversity[str(len(set(actions)))] += 1
                    equivalence_sizes[str(len(equivalent))] += 1
                    reasons = row['actor_meta']['finish_reasons']
                    finishes.update(reasons)
                    counters['panels_with_truncated_candidate'] += 'length' in reasons
                    counters['selected_candidate_truncated'] += reasons[teacher_index] == 'length'
                    counters['selected_native_invalid'] += bool(row['diagnostics'].get('invalid'))
                    # Count the complete actor prompt with its native image tokens.
                    chat = [{'role': 'user', 'content': [{'type':'text','text':text}] + [
                        {'type':'image','image':p} for p in obs.images]}]
                    render = processor if obs.images else tokenizer
                    args = {'return_tensors':'pt', 'processor_kwargs':{'min_pixels':65536,'max_pixels':262144}} if obs.images else {}
                    encoded = render.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                        enable_thinking=params['chat_template_kwargs']['enable_thinking'], return_dict=True, **args)
                    ids = encoded['input_ids']
                    if hasattr(ids, 'tolist'): ids = ids.tolist()
                    if ids and isinstance(ids[0], list): ids = ids[0]
                    lengths.append(len(ids))
                    if original_ids:
                        assert ids == row['actor_meta']['prompt_token_ids'], 'Saved/native actor prefix differs'
                    assert len(ids) + 1024 <= base['actor_context_tokens']
                    panel = {'id':record['id'], 'state_id':record['state_id'], 'benchmark':benchmark,
                        'task_id':record['task_id'], 'group_id':record['group_id'], 'partition':lane,
                        'source':record['source'], 'actor_prompt_hash':row['actor_meta']['prompt_hash'],
                        'actor_prompt_tokens':len(ids), 'images':obs.images, 'candidates':candidates,
                        'teacher_selection':teacher_index+1, 'equivalence_target':target,
                        'candidate_token_ids':original_ids or reconstructed,
                        'token_ids_provenance':('vllm-return-token-ids-exact-v1' if original_ids else
                            'reencoded-saved-response-plus-eos-not-captured-generation'),
                        'raw_text_reconstructable':raw_complete, 'finish_reasons':reasons,
                        'features_extracted':False}
                    output.write(json.dumps(panel,ensure_ascii=False)+'\n')
                    counters[lane] += 1
                assert visited == set(selected), source
        assert not groups['train'] & groups['development']
        results[benchmark] = {'counts':dict(counters), 'groups':{k:len(v) for k,v in groups.items()},
            'tasks':{k:len(v) for k,v in task_ids.items()}, 'task_type_counts':{k:dict(v) for k,v in types.items()},
            'teacher_positions':dict(positions), 'candidate_finish_reasons':dict(finishes),
            'distinct_actions_per_panel':dict(panel_diversity), 'teacher_equivalent_actions':dict(equivalence_sizes),
            'actor_prompt_tokens':quantiles(lengths), 'head_panels_sha256':digest(head_file),
            'native_test_task_overlap':0, 'pilot_group_overlap':0, 'train_dev_group_overlap':0,
            'sft_ready':True, 'head_labels_ready':counters['head_text_incomplete']==0,
            'head_features_ready':False}
        data_hashes[benchmark] = {name:digest(directory/name) for name in
            ['records.json','sft_train.json','sft_development.json','head-panels.jsonl']}
        print(json.dumps({'readiness_completed':benchmark,**results[benchmark]}),flush=True)
    report = {'study_id':study['study_id'], 'job_id':os.environ['SLURM_JOB_ID'],
        'passed':True, 'source_audit_sha256':digest(root/'audit.json'), 'benchmarks':results,
        'dataset_sha256':data_hashes, 'teacher_labels_changed':False, 'new_teacher_calls':0,
        'gpu_used':False, 'training_started':False, 'dataset':args.dataset,
        'head_original_generation_tokens_available':all(
            r['counts'].get('original_token_ids_missing',0)==0 for r in results.values()),
        'head_feature_extraction_required':True, 'online_capture_parity_verified':False,
        'test_isolation_scope':'Native held-out task IDs; pilot and train/development groups. Shared catalog products are not a claim of official product-disjoint evaluation.'}
    destination = root if args.dataset == 'audited-current' else root/'datasets'/args.dataset
    save_json(destination/'training-readiness.json',report)


if __name__ == '__main__':
    main()
