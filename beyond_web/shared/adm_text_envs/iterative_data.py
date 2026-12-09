"""Train-only, task-grouped selector SFT/DPO data with exact teacher prompts.

DPO responses are selection indices, not actor actions. No rejected candidate
is treated as an absolute bad action or ordered against another loser.
"""
import hashlib
import json
import random
from pathlib import Path

from .core import Observation, json_hash, stable_seed
from .environments import reserved_for_pilot
from .reference import PROTOCOL, selection_messages, sharegpt_messages


def require_data_plan(config):
    if config.get('data_plan_status') != 'confirmed':
        raise RuntimeError('Task/data selection is pending; collection and training are paused at the user\'s request')


def partition(group_id, config):
    if reserved_for_pilot(group_id):
        return 'pilot'
    bucket = stable_seed('iterative-arm-dev-v1', group_id) % config['development_group_modulus']
    return 'development' if bucket == config['development_group_bucket'] else 'train'


def validate_partition(row, config):
    if row['split'] != 'train':
        raise ValueError('Pilot and official evaluation data cannot enter training')
    expected = partition(row['group_id'], config)
    if expected == 'pilot' or row['training_partition'] != expected:
        raise ValueError('Task-group partition mismatch')
    return expected


def selection_target(index):
    return {'role': 'assistant', 'content': json.dumps({'selection': index})}


def convert(row, config):
    lane = validate_partition(row, config)
    if row.get('probe') and not row.get('eligible_for_label'):
        return None
    teacher = row['teacher_meta']
    if teacher.get('fallback'):
        return None
    if teacher.get('protocol') != PROTOCOL:
        raise ValueError('Unexpected teacher rendering protocol')
    candidates = row['candidates']
    choice = row['teacher_selection']
    if len(candidates) != 5 or type(choice) is not int or not 1 <= choice <= 5:
        raise ValueError('Invalid teacher choice')
    obs = Observation(**row['observation'])
    messages = selection_messages(obs, row['history'], candidates)
    if teacher.get('prompt_hash') != json_hash(messages):
        raise ValueError('Teacher/train prompt mismatch')
    winner_action = candidates[choice - 1]['action'].strip()
    losers = [i + 1 for i, c in enumerate(candidates) if c['action'].strip() != winner_action]
    if not losers:
        return None
    state_id = json_hash([row['task_id'], row['observation'], row['history']])
    identity = json_hash([state_id, candidates])
    rng = random.Random(stable_seed(config['seed'], identity, 'dpo-losers'))
    rng.shuffle(losers)
    # Prefer the deployed student's disagreement when it is a different action.
    student_choice = row.get('executed_selection')
    if row['round'] > 0 and student_choice in losers:
        losers.remove(student_choice)
        losers.insert(0, student_choice)
    # Equivalent rejected actions do not need repeated weight.
    rejected, seen = [], set()
    for index in losers:
        action = candidates[index - 1]['action'].strip()
        if action not in seen:
            rejected.append(index)
            seen.add(action)
    context = sharegpt_messages(messages)
    sft = {'messages': context + [selection_target(choice)], 'images': obs.images}
    dpo = [{'messages': context, 'chosen': selection_target(choice),
            'rejected': selection_target(index), 'images': obs.images}
           for index in rejected[:config['max_pairs_per_state']]]
    return {'id': identity, 'state_id': state_id, 'task_id': row['task_id'],
            'group_id': row['group_id'], 'benchmark': row['benchmark'],
            'round': row['round'], 'partition': lane, 'sft': sft, 'dpo': dpo}


def select_records(rows, config, round_index):
    """Bound each task's contribution and retain a fixed group-disjoint dev set."""
    by_task, seen = {}, set()
    for row in rows:
        result = convert(row, config)
        if result is None or result['state_id'] in seen:
            continue
        seen.add(result['state_id'])
        key = (result['partition'], result['benchmark'], result['task_id'])
        by_task.setdefault(key, []).append(result)
    candidates = {}
    for key, values in sorted(by_task.items()):
        # Sample across the episode, not just its early steps.
        values.sort(key=lambda r: stable_seed(config['seed'], r['id'], 'task-cap'))
        candidates.setdefault(key[:2], []).extend(values[:config['maximum_states_per_task']])
    selected = []
    for (lane, benchmark), values in sorted(candidates.items()):
        values.sort(key=lambda r: stable_seed(config['seed'], r['id'], 'state-selection'))
        target = (config['development_states_per_environment'] if lane == 'development'
                  else config['initial_states_per_environment'] if round_index == 0
                  else config['refresh_states_per_environment'])
        selected.extend(values[:target])
    return selected


def write_datasets(records, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    datasets = {f'{stage}_{lane}': [] for stage in ('sft', 'dpo') for lane in ('train', 'development')}
    groups = {'train': set(), 'development': set()}
    provenance = []
    for record in records:
        lane = record['partition']
        groups[lane].add(record['group_id'])
        datasets['sft_' + lane].append(record['sft'])
        datasets['dpo_' + lane].extend(record['dpo'])
        provenance.append({k: v for k, v in record.items() if k not in ('sft', 'dpo')})
    if groups['train'] & groups['development']:
        raise ValueError('Task groups overlap training/development')
    info, hashes = {}, {}
    for name, rows in datasets.items():
        text = json.dumps(rows, ensure_ascii=False)
        (output / (name + '.json')).write_text(text)
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()
        columns = {'messages': 'messages', 'images': 'images'}
        if name.startswith('dpo'):
            columns.update(chosen='chosen', rejected='rejected')
        info[name] = {'file_name': name + '.json', 'formatting': 'sharegpt', 'columns': columns,
                      'tags': {'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user',
                               'assistant_tag': 'assistant', 'system_tag': 'system'}}
        if name.startswith('dpo'):
            info[name]['ranking'] = True
    (output / 'dataset_info.json').write_text(json.dumps(info, indent=2))
    (output / 'provenance.json').write_text(json.dumps({'records': provenance, 'sha256': hashes,
        'counts': {k: len(v) for k, v in datasets.items()},
        'group_counts': {k: len(v) for k, v in groups.items()}}, indent=2))
    return {k: len(v) for k, v in datasets.items()}
