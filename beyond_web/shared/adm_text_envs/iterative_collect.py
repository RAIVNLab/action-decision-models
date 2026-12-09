"""Collect teacher-labelled states on frozen-actor trajectories inside Slurm."""
from adm_text_envs.config import load_config
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import yaml

from .core import Observation, append_jsonl, json_hash, stable_seed
from .environments import alf_task_manifest, make_environment
from .iterative_data import partition, require_data_plan
from .actors import Actor, qwen35, qwen35_seeds
from .providers import GPTSelector, LocalSelector, ContextWindowExceeded
from .reference import validate_method
from .collection_policy import admission_reason, ordered_tasks

ROOT = Path(__file__).resolve().parents[1]
STOP_REQUESTED = False


def request_stop(number, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def preserve_observation(obs, destination):
    images = []
    destination.mkdir(parents=True, exist_ok=True)
    for original in obs.images:
        source = Path(original)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        target = destination / (digest + source.suffix.lower())
        if not target.exists():
            temp = target.with_suffix(target.suffix + '.tmp')
            shutil.copyfile(source, temp)
            temp.replace(target)
        images.append(str(target))
    return Observation(obs.task, obs.text, images, list(obs.actions), obs.url)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=ROOT / 'configs/iterative_adm.yaml')
    p.add_argument('--benchmark', required=True, choices=['alfworld_text', 'webshop'])
    p.add_argument('--round', type=int, required=True)
    p.add_argument('--endpoint', required=True)
    p.add_argument('--selector-endpoint')
    p.add_argument('--selector-model', default='arm-selector')
    p.add_argument('--lane', choices=['train', 'development'], default='train')
    p.add_argument('--probe', action='store_true', help='Reach one native, informative state; excluded from research data')
    p.add_argument('--additional-states', type=int)
    p.add_argument('--deadline', type=float, default=float('inf'))
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Collection requires a Slurm compute allocation')
    study = load_config(args.config.read_text())
    if study.get('collection_admission'):
        signal.signal(signal.SIGUSR1, request_stop)
    require_data_plan(study)
    if args.benchmark not in study['benchmarks']:
        p.error('Benchmark is outside the selected training study')
    if args.round not in study['rounds']:
        p.error('Round is outside the authorized three-version study')
    if args.round and args.lane == 'development':
        p.error('Development panels are fixed at round zero')
    if args.round and not args.selector_endpoint:
        p.error('Refresh collection requires the previous student selector')
    cfg = load_config((ROOT / study['base_experiment']).read_text())
    validate_method(cfg)
    durable = Path(study['artifact_root']) / study['study_id']
    cfg['storage'] = str(durable)
    if study.get('actor_token_logging'):
        cfg['actor_token_logging'] = study['actor_token_logging']
    run = durable / ('probes' if args.probe else 'collection') / f'round{args.round}' / args.benchmark / args.lane
    run.mkdir(parents=True, exist_ok=True)
    spec = cfg['benchmarks'][args.benchmark]
    env = make_environment(args.benchmark, ROOT, Path(study['asset_root']), spec['max_steps'])
    try:
        manifest_path = durable / 'manifests' / (args.benchmark + '.json')
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['study_config_hash'] != json_hash(study):
                raise ValueError('Study configuration changed; create a new study ID')
            records = manifest['tasks']
        else:
            records = (env.manifest('train') if args.benchmark == 'webshop'
                       else alf_task_manifest(ROOT, args.benchmark, 'train'))
            save_json(manifest_path, {'study_config_hash': json_hash(study), 'tasks': records})
        records = [r for r in records if partition(r['group_id'], study) == args.lane]
        if study.get('collection_admission'):
            records = ordered_tasks(records, study['seed'], args.round)
        else:
            records.sort(key=lambda r: stable_seed(study['seed'], args.round, r['task_id'], 'collection-order'))
        records = records[:study['maximum_collection_tasks_per_environment']]
        actor = Actor(qwen35(cfg, cfg['models'][study['actor']]['id'], args.benchmark), args.endpoint)
        teacher = GPTSelector(cfg)
        student = LocalSelector(args.selector_model, args.selector_endpoint) if args.round else None
        target = (1 if args.probe else study['development_states_per_environment'] if args.lane == 'development'
                  else study['initial_states_per_environment'] if args.round == 0
                  else study['refresh_states_per_environment'])
        if args.additional_states is not None:
            if not study.get('collection_admission') or args.additional_states < 0:
                raise ValueError('Additional-state collection requires the versioned collection policy')
            target = args.additional_states + sum(json.loads(p.read_text()).get('eligible_states', 0)
                for p in run.glob('*.summary.json')
                if json.loads(p.read_text())['status'] in ('completed', 'context_exhausted'))
        accepted = 0
        episodes = 0
        total_cost, total_steps = 0.0, 0
        paused = False
        for record in records:
            stem = json_hash(record['task_id'])[:20]
            summary_file = run / (stem + '.summary.json')
            if summary_file.exists():
                result = json.loads(summary_file.read_text())
                if result['status'] in ('completed', 'context_exhausted'):
                    accepted += result['eligible_states']
                    episodes += 1
                    total_cost += result['charged_usd']
                    total_steps += result['steps']
                    if accepted >= target:
                        break
                    continue
            if STOP_REQUESTED or time.time() >= args.deadline - study.get('collection_no_new_episode_margin', 0):
                paused = True
                break
            attempt = str(time.time_ns())
            trace = run / (stem + '.' + attempt + '.jsonl')
            history, states, cost = [], [], 0.0
            started = time.monotonic()
            result = {'task_id': record['task_id'], 'group_id': record['group_id'],
                      'benchmark': args.benchmark, 'round': args.round, 'training_partition': args.lane,
                      'split': 'train', 'actor': study['actor'], 'seed': study['seed'],
                      'probe': args.probe, 'trajectory': str(trace), 'slurm_job_id': os.environ['SLURM_JOB_ID']}
            try:
                obs = preserve_observation(env.reset(record, study['seed']), durable / 'images')
                # A bounded job may pause mid-episode. Replay only recorded native
                # actions to reconstruct it, checking every pre-action observation.
                old = json.loads(summary_file.read_text()) if summary_file.exists() else None
                if old and old['status'] == 'paused':
                    for line in Path(old['trajectory']).read_text().splitlines():
                        row = json.loads(line)
                        if json_hash(obs.to_dict()) != json_hash(row['observation']):
                            raise ValueError('Native replay observation diverged')
                        chosen = row['candidates'][row['executed_selection'] - 1]
                        previous = obs
                        obs, reward, done, info = env.step(chosen['action'])
                        if (float(reward), bool(done)) != (float(row['reward']), bool(row['done'])):
                            raise ValueError('Native replay outcome diverged')
                        append_jsonl(trace, row)
                        states.append(row)
                        history.append({'text': previous.text, 'action': chosen['action'], 'thought': chosen['thought']})
                        obs = preserve_observation(obs, durable / 'images')
                    cost = old.get('charged_usd', 0)
                    result['resumed_from'] = old['trajectory']
                for step in range(len(states), spec['max_steps']):
                    if STOP_REQUESTED or time.time() >= args.deadline:
                        paused = True
                        break
                    if study.get('collection_admission') and len(obs.images) > 10:
                        raise ValueError('Native observation exceeds image capacity; no images were dropped')
                    seed = stable_seed(study['seed'], args.round, record['task_id'], step)
                    candidates, actor_meta = actor.generate(obs, history, 5, qwen35_seeds(seed, obs, history, 5),
                                                           return_token_ids=cfg.get('actor_token_logging') == 'vllm-exact-ids-v1')
                    if student:
                        choice, student_meta = student.select(obs, history, candidates)
                    teacher_choice, teacher_meta = teacher.select(obs, history, candidates)
                    if not student:
                        choice, student_meta = teacher_choice, {}
                    cost += teacher_meta.get('charged_usd', 0)
                    row = {**result, 'step': step, 'observation': obs.to_dict(), 'history': copy.deepcopy(history),
                           'candidates': candidates, 'actor_meta': actor_meta,
                           'executed_selection': choice + 1, 'student_meta': student_meta,
                           'teacher_selection': teacher_choice + 1, 'teacher_meta': teacher_meta}
                    distinct = len({c['action'].strip() for c in candidates})
                    row['eligible_for_label'] = not teacher_meta.get('fallback') and distinct >= 2
                    if study.get('collection_admission'):
                        row['eligible_for_label'] = admission_reason(row) is None
                    if args.probe and args.benchmark != 'alfworld_text':
                        row['eligible_for_label'] &= bool(obs.images)
                    previous = obs
                    obs, reward, done, info = env.step(candidates[choice]['action'])
                    row.update(reward=reward, done=done, diagnostics=info)
                    append_jsonl(trace, row)
                    states.append(row)
                    history.append({'text': previous.text, 'action': candidates[choice]['action'],
                                    'thought': candidates[choice]['thought']})
                    if done or (args.probe and row['eligible_for_label']):
                        break
                    obs = preserve_observation(obs, durable / 'images')
                valid_states = min(sum(r['eligible_for_label'] for r in states), study['maximum_states_per_task'])
                result.update(status='paused' if paused else 'completed', steps=len(states),
                              reward=states[-1]['reward'] if states else 0,
                              success=bool(states and states[-1]['diagnostics']['success']) and not paused,
                              eligible_states=valid_states, charged_usd=cost,
                              image_counts=[len(r['observation']['images']) for r in states],
                              episode_finished=bool(states and states[-1]['done']), reached_step_limit=len(states) == spec['max_steps'])
            except ContextWindowExceeded as exc:
                # Preserve valid prior labels; this is a terminal trajectory failure,
                # not a reason to retry the same long actor history indefinitely.
                valid_states = min(sum(r['eligible_for_label'] for r in states), study['maximum_states_per_task'])
                result.update(status='context_exhausted', context_error=exc.details,
                              success=False, reward=states[-1]['reward'] if states else 0,
                              eligible_states=valid_states, steps=len(states), charged_usd=cost,
                              episode_finished=False, reached_step_limit=False,
                              image_counts=[len(r['observation']['images']) for r in states])
            except Exception as exc:
                result.update(status='infrastructure_error', error_type=type(exc).__name__,
                              error=str(exc)[:300], charged_usd=cost, steps=len(states))
                save_json(summary_file, result)
                append_jsonl(run / 'infrastructure_events.jsonl', result)
                raise
            result['wall_seconds'] = time.monotonic() - started
            save_json(summary_file, result)
            if paused:
                break
            accepted += valid_states
            episodes += 1
            total_cost += cost
            total_steps += result['steps']
            save_json(run / 'progress.json', {'status': 'completed' if accepted >= target else 'collecting',
                'eligible_states': accepted, 'target': target, 'episodes': episodes, 'updated_at': time.time(),
                'steps': total_steps, 'attributed_usd': total_cost,
                'projected_target_usd': total_cost * target / accepted if accepted else None})
            print(json.dumps({'benchmark': args.benchmark, 'round': args.round, 'lane': args.lane,
                              'episodes': episodes, 'eligible_states': accepted, 'target': target,
                              'last_success': result['success'], 'last_steps': result['steps']}), flush=True)
            if accepted >= target:
                break
        if paused:
            save_json(run / 'batch-paused.json', {'status': 'paused', 'at': time.time(), 'eligible_states': accepted,
                                                'target': target, 'job_id': os.environ['SLURM_JOB_ID']})
        elif accepted < target:
            raise RuntimeError(f'Insufficient independent states: {accepted}/{target}; do not train silently')
    finally:
        env.close()


if __name__ == '__main__':
    main()
