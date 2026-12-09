"""Durable Slurm job chain: collect on GPU, audit on CPU, stop at round zero.

Each successor is a normal Slurm dependency, not a login-node daemon. Errors
break the chain. No training or later-round collection is submitted here.
"""
from adm_text_envs.config import load_config
from adm_text_envs.runtime import BIND, SLURM_PARTITION, resolve_path, slurm_account_args, slurm_partition_args
import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adm_text_envs.core import json_hash, stable_seed
from adm_text_envs.collection_policy import admission_reason, content_state_id, next_targets
from adm_text_envs.iterative_collect import save_json
from adm_text_envs.iterative_data import convert, partition, require_data_plan, write_datasets
from adm_text_envs.reference import validate_method
from adm_text_envs.jobs.iterative_job import serve, container_env, CONTAINER
from adm_text_envs.jobs.output_length_job import start, stop, CHILDREN


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sources():
    paths = [p for folder in ['adm_text_envs', 'adm_text_envs/jobs'] for p in (ROOT / folder).glob('*.py')]
    paths.append(ROOT / 'scripts/runtime.sh')
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def update_status(root, **updates):
    path = root / 'status.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(updates, updated_at=time.time())
    save_json(path, state)
    lines = ['# Round-zero selector data collection', '',
             f"Status: **{state.get('status', 'initializing')}**", '',
             'Target: 5,000 training + 500 development examples per environment.',
             'Frozen Qwen3.5-4B actor; Sol selects among five; seed 42; native images retained.', '',
             '| Environment | Audited train | Audited development |', '|---|---:|---:|']
    for env in ['alfworld_text', 'webshop']:
        counts = state.get('counts', {}).get(env, {})
        lines.append(f"| {env} | {counts.get('train', 0)} | {counts.get('development', 0)} |")
    lines += ['', f"Current job: {state.get('job_id', 'none')}",
              f"Next job: {state.get('next_job_id', 'none')}",
              f"Last update (Unix seconds): {state['updated_at']:.0f}", '',
              'Collection counts before CPU auditing are provisional. No training or DPO is submitted by this workflow.']
    if state.get('error'):
        lines += ['', 'Stopped: ' + state['error']]
    (root / 'STATUS.md').write_text('\n'.join(lines) + '\n')
    return state


def scheduler_snapshot(logs):
    queries = {
        'partitions': ['sinfo', '-s'],
        'partition': ['scontrol', 'show', 'partition', *([SLURM_PARTITION] if SLURM_PARTITION else [])],
        'qos': ['sacctmgr', '-nP', 'show', 'qos', 'format=Name,MaxWall,MaxTRESPerUser,MaxJobsPU'],
        'account': ['sacctmgr', '-nP', 'show', 'assoc', 'where', 'user=' + os.environ['USER'], 'format=Account,QOS'],
    }
    snapshot = {k: subprocess.check_output(v, text=True, timeout=30) for k, v in queries.items()}
    if 'State=UP' not in snapshot['partition']:
        raise RuntimeError('Slurm partition is not up')
    save_json(logs / 'scheduler.json', snapshot)


def submit(phase, config_path, root, logs):
    scheduler_snapshot(logs)
    gpu = phase == 'collect'
    study = load_config(Path(config_path).read_text())
    command = ['sbatch', '--parsable', *slurm_account_args(), *slurm_partition_args(),
               '--gpus=' + ('1' if gpu else '0'), '--cpus-per-task=' + ('4' if gpu else '2'),
               '--mem=' + ('120G' if gpu else '60G'), '--time=' + ('08:00:00' if gpu else '04:00:00'),
               '--job-name=adm-v6-' + phase, '--dependency=afterok:' + os.environ['SLURM_JOB_ID'],
               '--kill-on-invalid-dep=yes', '--output=' + str(ROOT / 'reports' / ('collection-' + phase + '-%j.out')),
               str(ROOT / 'adm_text_envs/jobs/collection_workflow.sbatch'), phase, '--config', str(config_path)]
    job_id = subprocess.check_output(command, text=True, timeout=30).strip().split(';')[0]
    if not job_id.isdigit():
        raise RuntimeError('Unexpected sbatch output')
    save_json(logs / ('submitted-' + phase + '.json'), {'job_id': job_id, 'command': command})
    update_status(root, next_job_id=job_id, next_phase=phase)
    print(json.dumps({'next_job_id': job_id, 'phase': phase}), flush=True)
    return job_id


def validate_source_protocol(previous_base, base, study):
    """Allow only an explicitly versioned change of episode horizon."""
    if previous_base == base:
        return {}
    changes = study.get('source_horizon_migration')
    if not changes:
        raise ValueError('Actor/teacher/native benchmark settings changed')
    expected = copy.deepcopy(previous_base)
    for benchmark, change in changes.items():
        if benchmark not in study['benchmarks'] or set(change) != {'from', 'to'}:
            raise ValueError('Invalid source horizon migration')
        before, after = change['from'], change['to']
        if (type(before) is not int or type(after) is not int or after <= 0
                or after >= before
                or previous_base['benchmarks'][benchmark]['max_steps'] != before):
            raise ValueError('Source horizon migration must explicitly reduce the previous cap')
        expected['benchmarks'][benchmark]['max_steps'] = after
    if expected != base:
        raise ValueError('Source migration changed settings beyond the declared episode horizon')
    return copy.deepcopy(changes)


def initialize(study, base, root):
    source = Path(study['artifact_root']) / study['source_study_id']
    evidence = source / 'preflight-passed.json'
    if not evidence.exists():
        # Recovery studies inherit only the original, hash-verified functional
        # preflight; their new transport/collection code is tested separately.
        previous = json.loads((source / 'study.json').read_text())
        evidence = Path(previous['functional_preflight_source'])
        if digest(evidence) != previous['functional_preflight_sha256']:
            raise ValueError('Inherited functional preflight changed')
    if not json.loads(evidence.read_text()).get('passed'):
        raise RuntimeError('Native functional preflight is missing')
    old = json.loads((source / 'study.json').read_text())
    horizon_changes = validate_source_protocol(old['base_experiment'], base, study)
    for key in ['seed', 'development_group_modulus', 'development_group_bucket', 'student_revision',
                'llamafactory_commit', 'training_cutoff_len', 'maximum_states_per_task']:
        if old['study'][key] != study[key]:
            raise ValueError('Source-study compatibility mismatch: ' + key)
    freeze = {'study': study, 'base_experiment': base, 'source_hashes': sources(),
              'functional_preflight_source': str(evidence), 'functional_preflight_sha256': digest(evidence),
              'reference_locks': {n: json.loads((ROOT / 'configs' / n).read_text())
                  for n in ['method.lock.json', 'models.lock.json', 'teacher.lock.json', 'training-repos.lock.json']}}
    path = root / 'study.json'
    if path.exists() and json.loads(path.read_text()) != freeze:
        raise ValueError('Frozen collection implementation changed')
    save_json(path, freeze)
    save_json(root / 'source-protocol.json', {
        'source_study_id': study['source_study_id'],
        'horizon_changes': horizon_changes,
        'new_collection_max_steps': {env: base['benchmarks'][env]['max_steps'] for env in study['benchmarks']},
        'import_policy': 'Preserve completed historical episodes and their original horizon; restart incomplete tasks under the new horizon.',
        'historical_states_are_not_relabelled_as_new_horizon': True})
    prior_selection = source / 'selected-ids.json'
    if prior_selection.exists() and not (root / 'selected-ids.json').exists():
        # The next audit must retain every previously accepted record, in order.
        # It fails explicitly if any imported record can no longer be recovered.
        shutil.copy2(prior_selection, root / 'selected-ids.json')
    if study.get('actor_token_logging'):
        for name in freeze['source_hashes']:
            target = root / 'source-snapshot' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
    imported = []
    for env in study['benchmarks']:
        manifest = json.loads((source / 'manifests' / (env + '.json')).read_text())
        tasks = manifest['tasks']
        pilot = json.loads((source / 'manifests' / (env + '-evaluation.json')).read_text())
        groups = {row['group_id'] for row in tasks}
        if groups & {row['group_id'] for row in pilot['tasks']} or any(partition(g, study) == 'pilot' for g in groups):
            raise ValueError('Manifest overlaps pilot reserve')
        for lane in ['train', 'development']:
            pool = [t for t in tasks if partition(t['group_id'], study) == lane]
            target = study['initial_states_per_environment'] if lane == 'train' else study['development_states_per_environment']
            if len(pool) * study['maximum_states_per_task'] < target:
                raise ValueError('Task pool cannot support requested target')
        save_json(root / 'manifests' / (env + '.json'), {'study_config_hash': json_hash(study), 'tasks': tasks,
                   'source': str(source / 'manifests' / (env + '.json'))})
        save_json(root / 'manifests' / (env + '-evaluation.json'), pilot)
        for p in sorted((source / 'collection/round0' / env).glob('*/*.summary.json')):
            row = json.loads(p.read_text())
            if row['status'] not in ('completed', 'context_exhausted'):
                continue
            rows = [json.loads(line) for line in Path(row['trajectory']).read_text().splitlines()]
            if any(r['group_id'] not in groups or r.get('probe') for r in rows):
                raise ValueError('Invalid imported trajectory')
            row.update(imported_from=str(p), source_summary_sha256=digest(p),
                       source_trajectory_sha256=digest(row['trajectory']),
                       eligible_states=min(sum(admission_reason(r) is None for r in rows), study['maximum_states_per_task']))
            row.setdefault('collection_max_steps', old['base_experiment']['benchmarks'][env]['max_steps'])
            row.setdefault('collection_origin_study', study['source_study_id'])
            destination = root / 'collection/round0' / env / row['training_partition'] / p.name
            if not destination.exists():
                save_json(destination, row)
            imported.append({'source': str(p), 'destination': str(destination), 'sha256': digest(p)})
    save_json(root / 'imported-sources.json', imported)
    save_json(root / 'preflight-reuse.json', {'passed': True, 'source': str(evidence),
              'requires_new_training_smoke': bool(study.get('image_processing_policy')),
              'scope': 'Historical installation/actor-serving evidence only. A new image-processing policy needs its own encoding and optimizer/deployment validation.'})


def validate_frozen(study, base, root):
    frozen = json.loads((root / 'study.json').read_text())
    if frozen['study'] != study or frozen['base_experiment'] != base or frozen['source_hashes'] != sources():
        raise ValueError('Frozen configuration or code changed; do not resume this study silently')


def encode_job(config_path, root, logs):
    env = container_env()
    # This job requests no GPU. No CUDA bindings, no model weights loaded.
    command = ['apptainer', 'exec', '--cleanenv', '--bind', BIND, CONTAINER,
               resolve_path('${ADM_ASSETS}/train-env/bin/python'), '-u',
               str(ROOT / 'adm_text_envs/jobs/collection_workflow.py'), 'encode', '--config', str(config_path)]
    with (logs / 'encoding.log').open('w') as output:
        subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)


def collect_job(study, base, root, logs, config_path):
    if study.get('actor_token_logging'):
        gate = json.loads((root / 'validation' / 'token-logging-passed.json').read_text())
        if not gate.get('passed') or gate.get('policy') != study['actor_token_logging']:
            raise RuntimeError('Exact token logging has not passed live validation')
        if any(digest(ROOT/name) != sha for name,sha in gate['source_hashes'].items()):
            raise RuntimeError('Token logging implementation changed after live validation')
    plan = json.loads((root / 'next-batch.json').read_text())
    if not any(n for lanes in plan.values() for n in lanes.values()):
        return
    server, endpoint = serve(base, logs,
        startup_timeout_seconds=study.get('server_startup_timeout_seconds', 300),
        startup_stall_seconds=study.get('server_startup_stall_seconds'))
    deadline = time.time() + study['collection_gpu_seconds']
    for lane in ['train', 'development']:
        workers = {}
        for benchmark in study['benchmarks']:
            count = plan[benchmark][lane]
            if not count:
                continue
            python = Path(study['asset_root']) / ('webshop-env/bin/python' if benchmark == 'webshop' else 'env/bin/python')
            command = [str(python), '-u', '-m', 'adm_text_envs.iterative_collect', '--config', str(config_path),
                       '--benchmark', benchmark, '--round', '0', '--endpoint', endpoint, '--lane', lane,
                       '--additional-states', str(count), '--deadline', str(deadline)]
            workers[benchmark] = start(command, logs / (benchmark + '-' + lane + '.log'), dict(os.environ, ADM_STORAGE=str(root)))
        last_update = 0
        while any(p.poll() is None for p in workers.values()):
            if server.poll() is not None or any(p.poll() not in (None, 0) for p in workers.values()):
                raise RuntimeError('Collection worker or model server failed; inspect logs')
            if time.time() >= deadline:
                for p in workers.values():
                    if p.poll() is None:
                        p.send_signal(signal.SIGUSR1)
            if time.time() - last_update >= 60:
                progress = {}
                for benchmark in study['benchmarks']:
                    p = root / 'collection/round0' / benchmark / lane / 'progress.json'
                    if p.exists():
                        progress[benchmark] = json.loads(p.read_text())
                update_status(root, provisional_progress=progress, active_lane=lane)
                usage = subprocess.run(['nvidia-smi', '--id=' + os.environ['CUDA_VISIBLE_DEVICES'],
                     '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader'],
                     capture_output=True, text=True, timeout=10)
                with (logs / 'allocated-gpu-utilization.csv').open('a') as out:
                    out.write(usage.stdout)
                last_update = time.time()
            time.sleep(20)
        if any(p.returncode for p in workers.values()):
            raise RuntimeError('Collection worker failed')
        if time.time() >= deadline - study['collection_no_new_episode_margin']:
            break
    stop(server)


def cpu_encode(study, root, config_path):
    from adm_text_envs.jobs.collection_encoding import audit_collection
    audit_collection(study, root)
    final = root / 'datasets/round0-5000'
    if study.get('actor_token_logging') and (final/'ready.json').exists() and not (final/'training-readiness.json').exists():
        from adm_text_envs.jobs.audit_selection_readiness import main as audit_head_inputs
        audit_head_inputs(['--config', str(config_path), '--dataset', 'round0-5000'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['bootstrap', 'collect', 'audit', 'encode'])
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Collection workflow requires Slurm')
    config_path = args.config.resolve()
    study = load_config(config_path.read_text())
    require_data_plan(study)
    if study['autonomous_rounds'] != [0] or study['autonomous_training']:
        raise ValueError('This workflow is limited to round-zero data collection')
    base = load_config((ROOT / study['base_experiment']).read_text())
    validate_method(base)
    root = Path(study['artifact_root']) / study['study_id']
    root.mkdir(parents=True, exist_ok=True)
    logs = root / 'jobs' / os.environ['SLURM_JOB_ID']
    logs.mkdir(parents=True, exist_ok=True)
    if args.phase == 'encode':
        validate_frozen(study, base, root)
        cpu_encode(study, root, config_path)
        return
    receipt = {'phase': args.phase, 'job_id': os.environ['SLURM_JOB_ID'], 'started_at': time.time()}
    def interrupted(number, frame):
        raise RuntimeError('Slurm signal ' + str(number))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        update_status(root, status=args.phase, job_id=receipt['job_id'], next_job_id=None, error=None)
        if args.phase == 'bootstrap':
            initialize(study, base, root)
        else:
            validate_frozen(study, base, root)
        if args.phase == 'collect':
            if not os.environ.get('CUDA_VISIBLE_DEVICES') or int(os.environ.get('SLURM_CPUS_PER_TASK', '1')) < 4:
                raise RuntimeError('Collection requires one GPU and four CPUs')
            # Dependency releases the CPU successor only after GPU cleanup/exit.
            submit('audit', config_path, root, logs)
            collect_job(study, base, root, logs, config_path)
            update_status(root, status='awaiting_cpu_audit')
        else:
            encode_job(config_path, root, logs)
            state = json.loads((root / 'status.json').read_text())
            plan = next_targets(state['counts'], study)
            save_json(root / 'next-batch.json', plan)
            if any(n for lanes in plan.values() for n in lanes.values()):
                if study.get('collection_autocontinue', True):
                    submit('collect', config_path, root, logs)
                    update_status(root, status='awaiting_gpu_collection')
                else:
                    update_status(root, status='audited_collection_paused', next_job_id=None,
                                  pause_reason='Paper Table 1(c) prioritized; iterative training deferred')
            else:
                update_status(root, status='complete', next_job_id=None, completed_at=time.time())
        receipt['status'] = 'completed'
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        update_status(root, status='failed', error=receipt['error'])
        raise
    finally:
        for child in reversed(CHILDREN):
            stop(child)
        receipt['finished_at'] = time.time()
        save_json(logs / 'execution.json', receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
