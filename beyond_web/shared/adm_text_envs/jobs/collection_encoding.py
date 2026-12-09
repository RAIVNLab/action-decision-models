"""Incremental native-image/token audit for the collection job chain (no GPU needed)."""
from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from adm_text_envs.collection_policy import admission_reason, content_state_id
from adm_text_envs.core import json_hash, stable_seed
from adm_text_envs.iterative_data import convert, write_datasets
from adm_text_envs.iterative_collect import save_json
from adm_text_envs.jobs.iterative_training import training_config, git_revision
from adm_text_envs.jobs.native_training_images import native_config


class NativeEncoder:
    def __init__(self, study, root):
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
        from llamafactory.hparams import get_train_args
        from llamafactory.model import load_tokenizer
        cfg = training_config(study, root / 'datasets/encoding', root / 'encoding-only', 'sft', smoke=True)
        cfg.update(use_cpu=True, bf16=False, fp16=False, do_train=False)
        cfg = native_config(cfg)
        model_args, data_args, _, _, _ = get_train_args(cfg)
        self.module = load_tokenizer(model_args)
        template = get_template_and_fix_tokenizer(self.module['tokenizer'], data_args)
        unbounded = copy.deepcopy(data_args)
        unbounded.cutoff_len = 2_000_000
        self.full = SupervisedDatasetProcessor(template, self.module['tokenizer'], self.module['processor'], unbounded)
        self.limited = SupervisedDatasetProcessor(template, self.module['tokenizer'], self.module['processor'], data_args)
        self.cutoff = data_args.cutoff_len
        self.image_counts = set()
        self.checked_images = {}
        self.checked_pixel_panels = set()
        self.verify_pixels = bool(study.get('image_processing_policy'))
        self.prefix_checks = 0

    def check(self, record):
        row = record['sft']
        for path in row['images']:
            if path not in self.checked_images:
                content = Path(path).read_bytes()
                h = hashlib.sha256(content).hexdigest()
                if h != Path(path).stem:
                    raise ValueError('Image content hash mismatch')
                self.checked_images[path] = h
        if len(row['images']) > 10:
            raise ValueError('More native images than model capacity')
        messages = row['messages']
        system = messages[0]['content'] if messages[0]['role'] == 'system' else ''
        start = 1 if system else 0
        args = (messages[start:-1], messages[-1:], system, None, row['images'], [], [])
        full = self.full._encode_data_example(*args)
        length = len(full[0])
        if length > self.cutoff:
            return False, length
        limited = self.limited._encode_data_example(*args)
        if limited != full:
            raise ValueError('Unexpected silent encoder truncation')
        image_count = len(row['images'])
        # Different native dimensions can produce different visual grids even
        # at the same image count. Check every retained example, and use the
        # actual serving limits instead of the model's 16M-pixel default.
        chat, index = [], 0
        for message in messages[:-1]:
            if '<image>' not in message['content']:
                chat.append(message)
                continue
            blocks, parts = [], message['content'].split('<image>')
            for i, part in enumerate(parts):
                if part:
                    blocks.append({'type': 'text', 'text': part})
                if i < len(parts) - 1:
                    blocks.append({'type': 'image', 'image': row['images'][index]})
                    index += 1
            chat.append({'role': message['role'], 'content': blocks})
        if index != image_count:
            raise ValueError('Missing image placeholders')
        processor = self.module['processor'] if image_count else self.module['tokenizer']
        deployment = processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True,
            **({'return_tensors': 'pt', 'processor_kwargs': {
                'min_pixels': self.module['processor'].image_min_pixels,
                'max_pixels': self.module['processor'].image_max_pixels}} if image_count else {}))
        ids = deployment['input_ids']
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if [t for t, label in zip(full[0], full[1]) if label == -100] != ids:
            raise ValueError('Train/deployment prefix mismatch')
        if getattr(self, 'verify_pixels', False) and image_count:
            panel = tuple(row['images'])
            if panel not in self.checked_pixel_panels:
                import torch
                trained = self.full.template.mm_plugin._get_mm_inputs(row['images'], [], [], processor)
                for key in ('image_grid_thw', 'pixel_values'):
                    if not torch.equal(trained[key], deployment[key]):
                        raise ValueError('Train/deployment native image mismatch: ' + key)
                self.checked_pixel_panels.add(panel)
        self.prefix_checks = getattr(self, 'prefix_checks', 0) + 1
        self.image_counts.add(image_count)
        return True, length


def audit_collection(study, root):
    from adm_text_envs.jobs.collection_workflow import digest, update_status, ROOT
    if git_revision(ROOT / 'vendor/LLaMA-Factory') != study['llamafactory_commit']:
        raise ValueError('Training encoder revision changed')
    encoder = None
    retained, exclusions = [], Counter()
    eligible_total, context_total, maximum_tokens = 0, 0, 0
    episodes = Counter()
    costs = defaultdict(float)
    seen = set()
    image_counts = Counter()
    lengths = []
    for summary_path in sorted((root / 'collection/round0').glob('*/*/*.summary.json')):
        summary = json.loads(summary_path.read_text())
        if summary['status'] not in ('completed', 'context_exhausted'):
            continue
        source = Path(summary['trajectory'])
        fingerprint = {'summary_sha256': digest(summary_path), 'trajectory_size': source.stat().st_size,
                       'trajectory_mtime_ns': source.stat().st_mtime_ns,
                       'image_processing_policy': study.get('image_processing_policy'),
                       'prefix_audit_policy': study.get('prefix_audit_policy')}
        cache = root / 'audit-cache' / summary['benchmark'] / summary['training_partition'] / summary_path.name
        audited = json.loads(cache.read_text()) if cache.exists() else None
        if not audited or audited['fingerprint'] != fingerprint:
            candidates, rejected = [], Counter()
            for line in source.read_text().splitlines():
                row = json.loads(line)
                reason = admission_reason(row)
                if reason:
                    rejected[reason] += 1
                    continue
                record = convert(row, study)
                if record is None:
                    rejected['conversion'] += 1
                    continue
                record['state_id'] = content_state_id(row)
                record['id'] = json_hash([record['state_id'], row['candidates']])
                record['source'] = {'trajectory': str(source), 'step': row['step'],
                                    'summary_sha256': fingerprint['summary_sha256'],
                                    'original_study': study['source_study_id'] if summary.get('imported_from') else study['study_id']}
                record['diagnostics'] = {'actor_finish_reasons': row['actor_meta'].get('finish_reasons', []),
                                         'native_invalid': row['diagnostics'].get('invalid'),
                                         'episode_success': summary['success']}
                candidates.append(record)
            # Uniform deterministic ranking across the full episode, then length
            # admission until ten states qualify. No reward-based selection.
            candidates.sort(key=lambda r: stable_seed(study['seed'], r['id'], 'task-cap'))
            accepted, considered, context_excluded, examined_lengths = [], 0, 0, []
            local_seen = set()
            for record in candidates:
                if record['state_id'] in local_seen:
                    rejected['duplicate_context'] += 1
                    continue
                local_seen.add(record['state_id'])
                if encoder is None:
                    encoder = NativeEncoder(study, root)
                passed, length = encoder.check(record)
                considered += 1
                examined_lengths.append(length)
                if not passed:
                    context_excluded += 1
                    rejected['selector_context_limit'] += 1
                    continue
                record['expanded_tokens'] = length
                accepted.append(record)
                if len(accepted) >= study['maximum_states_per_task']:
                    break
            audited = {'fingerprint': fingerprint, 'trajectory_sha256': digest(source), 'records': accepted,
                       'exclusions': dict(rejected), 'encoding_considered': considered,
                       'context_excluded': context_excluded, 'examined_lengths': examined_lengths}
            save_json(cache, audited)
            print(json.dumps({'audited': str(summary_path.relative_to(root)), 'accepted': len(accepted),
                              'context_excluded': context_excluded}), flush=True)
        episodes[summary['benchmark']] += 1
        costs[summary['benchmark']] += summary.get('charged_usd', 0)
        exclusions.update(audited['exclusions'])
        eligible_total += audited['encoding_considered']
        context_total += audited['context_excluded']
        lengths.extend(audited['examined_lengths'])
        for record in audited['records']:
            if record['state_id'] in seen:
                continue
            seen.add(record['state_id'])
            retained.append(record)
            maximum_tokens = max(maximum_tokens, record['expanded_tokens'])
            image_counts[str(len(record['sft']['images']))] += 1
    prior_path = root / 'selected-ids.json'
    previous_ids = json.loads(prior_path.read_text()) if prior_path.exists() else []
    by_id = {r['id']: r for r in retained}
    if any(k not in by_id for k in previous_ids):
        raise ValueError('Previously accepted record disappeared')
    previous_set = set(previous_ids)
    ordered = [by_id[k] for k in previous_ids] + sorted((r for r in retained if r['id'] not in previous_set),
                           key=lambda r: stable_seed(study['seed'], r['id'], 'state-selection'))
    chosen, counts, groups = [], defaultdict(Counter), defaultdict(set)
    for record in ordered:
        env, lane = record['benchmark'], record['partition']
        target = study['initial_states_per_environment'] if lane == 'train' else study['development_states_per_environment']
        if counts[env][lane] >= target:
            continue
        counts[env][lane] += 1
        groups[lane].add(record['group_id'])
        chosen.append(record)
    if groups['train'] & groups['development']:
        raise ValueError('Training and development overlap')
    save_json(prior_path, [r['id'] for r in chosen])
    counts = {env: {lane: counts[env][lane] for lane in ['train', 'development']} for env in study['benchmarks']}
    report = {'counts': counts, 'episodes': dict(episodes), 'exclusions': dict(exclusions),
              'image_processing_policy': study.get('image_processing_policy'),
              'prefix_audit_policy': study.get('prefix_audit_policy'),
              'fresh_prefix_checks': encoder.prefix_checks if encoder else 0,
              'fresh_native_pixel_panels': len(encoder.checked_pixel_panels) if encoder else 0,
              'maximum_retained_tokens': maximum_tokens, 'image_counts': dict(image_counts),
              'encoding_considered': eligible_total, 'context_excluded': context_total,
              'completed_episode_teacher_usd_including_imports': dict(costs),
              'group_counts': {k: len(v) for k, v in groups.items()},
              'task_counts': {env: len({r['task_id'] for r in chosen if r['benchmark'] == env}) for env in study['benchmarks']},
              'length_percentiles': {str(q): sorted(lengths)[min(len(lengths)-1, int(len(lengths)*q/100))]
                                     for q in [50, 90, 95, 99]} if lengths else {}, 'updated_at': time.time()}
    size = int(subprocess.check_output(['du', '-sb', str(root)], text=True).split()[0])
    report['artifact_bytes'] = size
    old_status = json.loads((root / 'status.json').read_text())
    old_count = sum(sum(x.values()) for x in old_status.get('counts', {}).values())
    new_count = sum(sum(x.values()) for x in counts.values())
    no_progress = old_status.get('no_progress_audits', 0) + 1 if new_count <= old_count else 0
    save_json(root / 'audit.json', report)
    snapshot = root / 'datasets' / 'audited-current'
    for env in study['benchmarks']:
        records = [r for r in chosen if r['benchmark'] == env]
        write_datasets(records, snapshot / env)
        save_json(snapshot / env / 'records.json', records)
    save_json(snapshot / 'ready.json', {'counts': counts, 'audited': True,
              'target_complete': all(counts[e]['train'] >= study['initial_states_per_environment'] and
                  counts[e]['development'] >= study['development_states_per_environment'] for e in study['benchmarks']),
              'training_started': False, 'image_processing_policy': study.get('image_processing_policy')})
    update_status(root, counts=counts, audit=report, no_progress_audits=no_progress)
    if size > study['collection_artifact_limit_gib'] * 1024**3:
        raise RuntimeError('Collection artifact size limit reached (collection_artifact_limit_gib)')
    if no_progress >= study['collection_max_no_progress_audits']:
        raise RuntimeError('Three audits without additional usable states; collection stopped')
    if eligible_total >= study['collection_context_review_minimum'] and context_total / eligible_total > study['collection_context_review_fraction']:
        raise RuntimeError('Context exclusions exceed 25%; review long-history coverage before expansion')
    # Preserve a nested 2,500 example snapshot, then final 5,000. No optimizer runs.
    for milestone in [2500, study['initial_states_per_environment']]:
        if not all(counts[e]['train'] >= milestone and counts[e]['development'] >= study['development_states_per_environment']
                   for e in study['benchmarks']):
            continue
        destination = root / 'datasets' / ('round0-' + str(milestone))
        if (destination / 'ready.json').exists():
            continue
        for env in study['benchmarks']:
            records = [r for r in chosen if r['benchmark'] == env and r['partition'] == 'train'][:milestone]
            records += [r for r in chosen if r['benchmark'] == env and r['partition'] == 'development']
            write_datasets(records, destination / env)
            save_json(destination / env / 'records.json', records)
        save_json(destination / 'ready.json', {'training_per_environment': milestone,
                  'development_per_environment': study['development_states_per_environment'],
                  'audited': True, 'training_started': False})
    print(json.dumps(report), flush=True)
