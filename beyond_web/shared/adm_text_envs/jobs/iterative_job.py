"""Bounded collection/training/evaluation jobs; never leave an idle GPU server."""
from adm_text_envs.config import load_config
from adm_text_envs.runtime import BIND, resolve_path
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adm_text_envs.core import Observation, json_hash
from adm_text_envs.iterative_collect import save_json
from adm_text_envs.iterative_data import require_data_plan
from adm_text_envs.providers import LocalSelector, loopback_http_options
from adm_text_envs.gate import audit_run
from adm_text_envs.jobs.output_length_job import CHILDREN, start, stop

CONTAINER = resolve_path('${ADM_CONTAINER}')


class ServerStartupTimeout(RuntimeError):
    """Bounded readiness timeout while the live server still makes progress."""


class ServerStartupStalled(RuntimeError):
    """No log growth and no readiness; requires review rather than blind retry."""


def wait_for_server(server, endpoint, expected_models, logs, *, timeout_seconds=300,
                    stall_seconds=None):
    if not 1 <= timeout_seconds <= 900:
        raise ValueError('Server startup deadline must be between 1 and 900 seconds')
    if stall_seconds is not None and not 1 <= stall_seconds <= timeout_seconds:
        raise ValueError('Invalid startup stall bound')
    started = time.monotonic()
    progress_at, log_bytes, last_written = started, 0, float('-inf')
    last_error, observed = None, set()
    def record(status):
        now = time.monotonic()
        save_json(logs/'server-startup.json', {
            'status': status, 'elapsed_seconds': now-started,
            'timeout_seconds': timeout_seconds, 'stall_seconds': stall_seconds,
            'seconds_since_log_growth': now-progress_at, 'log_bytes': log_bytes,
            'server_process_alive': server.poll() is None,
            'expected_models': sorted(expected_models), 'observed_models': sorted(observed),
            'last_probe_error_type': last_error, 'at': time.time(),
        })
    while True:
        now = time.monotonic()
        if server.poll() is not None:
            record('exited')
            raise RuntimeError('Server exited; inspect ' + str(logs/'server.log'))
        size = (logs/'server.log').stat().st_size if (logs/'server.log').exists() else 0
        if size != log_bytes:
            log_bytes, progress_at = size, now
        try:
            response = requests.get(endpoint+'/models', timeout=3, **loopback_http_options(endpoint))
            observed = {m['id'] for m in response.json()['data']} if response.ok else set()
            if expected_models <= observed:
                record('ready')
                return
            last_error = 'UnexpectedModelIds' if observed else 'ModelsNotReady'
        except (requests.RequestException, ValueError) as exc:
            last_error = type(exc).__name__
        now = time.monotonic()
        if stall_seconds is not None and now-progress_at >= stall_seconds:
            record('stalled')
            raise ServerStartupStalled(f'ServerStartupStalled: no startup log progress for {stall_seconds} seconds')
        if now-started >= timeout_seconds:
            record('timeout')
            if observed:
                raise ValueError('Server exposes unexpected model IDs; do not retry unchanged configuration')
            raise ServerStartupTimeout(f'ServerStartupTimeout: readiness exceeded {timeout_seconds} seconds with a live process')
        if now-last_written >= 15:
            record('starting')
            last_written = now
        time.sleep(min(5, timeout_seconds-(now-started)))


def container_env():
    env = os.environ.copy()
    for key, value in os.environ.items():
        if key.startswith('ADM_'):
            env['APPTAINERENV_' + key] = value
    for key in ('HF_HOME', 'XDG_CACHE_HOME', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE',
                'TRITON_CACHE_DIR', 'TILELANG_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH',
                'TORCH_EXTENSIONS_DIR', 'MAX_JOBS', 'TORCHINDUCTOR_COMPILE_THREADS'):
        if key in env:
            env['APPTAINERENV_' + key] = env[key]
    env.update(APPTAINERENV_HF_HUB_OFFLINE='1', APPTAINERENV_TOKENIZERS_PARALLELISM='false',
               APPTAINERENV_PYTHONPATH=str(ROOT / 'vendor/LLaMA-Factory/src') + ':' + str(ROOT))
    return env


def serve(base, logs, adapter=None, *, startup_timeout_seconds=300, startup_stall_seconds=None):
    from adm_text_envs.runtime import configure_base
    base = configure_base(__import__('copy').deepcopy(base))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    endpoint = f'http://127.0.0.1:{port}/v1'
    command = ['apptainer', 'exec', '--nv', '--cleanenv', '--bind', BIND, CONTAINER,
               '/usr/local/bin/vllm', 'serve', base['models']['qwen35']['path'],
               '--served-model-name', base['models']['qwen35']['id'], '--host', '127.0.0.1',
               '--port', str(port), '--tensor-parallel-size', '1',
               '--max-model-len', str(base['actor_context_tokens']), '--max-num-seqs', '16',
               '--gpu-memory-utilization', '0.75', '--dtype', 'bfloat16',
               '--mm-processor-kwargs', '{"min_pixels":65536,"max_pixels":262144}',
               '--limit-mm-per-prompt', '{"image":10,"video":0}']
    if adapter:
        if not (adapter / 'adapter_model.safetensors').is_file():
            raise ValueError('Missing accepted selector adapter')
        command += ['--enable-lora', '--max-lora-rank', '32', '--lora-modules', 'arm-selector=' + str(adapter)]
    save_json(logs / 'server-command.json', {'command': command})
    server = start(command, logs / 'server.log', container_env())
    expected = {base['models']['qwen35']['id']}
    if adapter:
        expected.add('arm-selector')
    try:
        wait_for_server(server, endpoint, expected, logs,
            timeout_seconds=startup_timeout_seconds, stall_seconds=startup_stall_seconds)
    except BaseException:
        stop(server)
        raise
    return server, endpoint


def supervise(workers, logs, server=None):
    while True:
        for name, worker in workers.items():
            if worker.poll() not in (None, 0):
                raise RuntimeError(name + ' failed; inspect job logs')
        if all(p.poll() is not None for p in workers.values()):
            return
        if server is not None and server.poll() is not None:
            raise RuntimeError('Server exited before workers completed')
        r = subprocess.run(['nvidia-smi', '--id=' + os.environ['CUDA_VISIBLE_DEVICES'],
                            '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            with (logs / 'allocated-gpu-utilization.csv').open('a') as out:
                out.write(r.stdout)
        time.sleep(20)


def collect(study, dest, logs, round_index, endpoint, probe=False):
    for lane in (['train'] if probe or round_index else ['train', 'development']):
        workers = {}
        for benchmark in study['benchmarks']:
            python = Path(study['asset_root']) / ('webshop-env/bin/python' if benchmark == 'webshop' else 'env/bin/python')
            command = [str(python), '-u', '-m', 'adm_text_envs.iterative_collect', '--benchmark', benchmark,
                       '--round', str(round_index), '--endpoint', endpoint, '--lane', lane]
            if round_index:
                command += ['--selector-endpoint', endpoint, '--selector-model', 'arm-selector']
            if probe:
                command += ['--probe']
            env = dict(os.environ, ADM_STORAGE=str(dest))
            workers[benchmark] = start(command, logs / (benchmark + '-' + lane + '.log'), env)
        supervise(workers, logs, server=CHILDREN[0])


def train(study, logs, command, round_index=0, stage='sft', previous=None):
    python = str(Path(study['asset_root']) / 'train-env/bin/python')
    cmd = ['apptainer', 'exec', '--nv', '--cleanenv', '--bind', BIND, CONTAINER,
           python, '-u', str(ROOT / 'adm_text_envs/jobs/iterative_training.py'), command,
           '--round', str(round_index), '--stage', stage]
    if previous:
        cmd += ['--previous', str(previous)]
    worker = start(cmd, logs / ('training-' + command + '-' + stage + '.log'), container_env())
    supervise({'training': worker}, logs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['preflight', 'collect', 'fit', 'evaluate'])
    parser.add_argument('--round', type=int, default=0)
    parser.add_argument('--stage', choices=['sft', 'dpo'], default='sft')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Explicit GPU Slurm allocation required')
    if int(os.environ.get('SLURM_CPUS_PER_TASK', '1')) < 4:
        raise RuntimeError('Allocate four CPUs for this bounded runner')
    study = load_config((ROOT / 'configs/iterative_adm.yaml').read_text())
    require_data_plan(study)
    if args.round not in study['rounds']:
        raise ValueError('Round outside the three-version study')
    base = load_config((ROOT / study['base_experiment']).read_text())
    dest = Path(study['artifact_root']) / study['study_id']
    logs = dest / 'jobs' / os.environ['SLURM_JOB_ID']
    logs.mkdir(parents=True, exist_ok=True)
    provenance = {'study': study, 'base_experiment': base,
                  'reference_locks': {n: json.loads((ROOT / 'configs' / n).read_text())
                                      for n in ['method.lock.json', 'models.lock.json', 'teacher.lock.json', 'training-repos.lock.json']}}
    frozen = dest / 'study.json'
    if frozen.exists() and json_hash(json.loads(frozen.read_text())) != json_hash(provenance):
        raise ValueError('Frozen study configuration changed')
    save_json(frozen, provenance)
    receipt = {'job_id': os.environ['SLURM_JOB_ID'], 'phase': args.phase, 'round': args.round,
               'stage': args.stage, 'started_at': time.time(), 'status': 'running', 'logs': str(logs)}
    save_json(logs / 'execution.json', receipt)
    save_json(logs / 'source-hashes.json', {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for folder in ['adm_text_envs', 'adm_text_envs/jobs'] for p in (ROOT / folder).glob('*.py')})
    def interrupted(number, frame):
        raise RuntimeError('Slurm signal ' + str(number))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    previous = dest / 'checkpoints' / ('round0-sft' if args.round == 1 else f'round{args.round-1}-dpo') if args.round else None
    try:
        if args.phase == 'preflight':
            probed = set()
            for summary in (dest / 'probes/round0').glob('*/*/*.summary.json'):
                row = json.loads(summary.read_text())
                if row['status'] == 'completed' and row['eligible_states']:
                    probed.add(row['benchmark'])
            if probed != set(study['benchmarks']):
                server, endpoint = serve(base, logs)
                collect(study, dest, logs, 0, endpoint, probe=True)
                stop(server)
            train(study, logs, 'smoke')
            deploy_logs = logs / 'deployment'
            deploy_logs.mkdir(exist_ok=True)
            server, endpoint = serve(base, deploy_logs, dest / 'training-smoke/sft')
            selector = LocalSelector('arm-selector', endpoint)
            checks = []
            for summary in (dest / 'probes/round0').glob('*/*/*.summary.json'):
                saved = json.loads(summary.read_text())
                for line in Path(saved['trajectory']).read_text().splitlines():
                    row = json.loads(line)
                    if not row['eligible_for_label']:
                        continue
                    choice, meta = selector.select(Observation(**row['observation']), row['history'], row['candidates'])
                    if meta['fallback'] or not 0 <= choice < 5:
                        raise RuntimeError('Trained selector deployment failed')
                    checks.append({'benchmark': row['benchmark'], 'images': len(row['observation']['images']),
                                   'choice': choice + 1, 'metadata': meta})
            if {r['benchmark'] for r in checks} != set(study['benchmarks']):
                raise RuntimeError('Deployment coverage incomplete')
            stop(server)
            save_json(dest / 'preflight-passed.json', {'passed': True, 'job_id': os.environ['SLURM_JOB_ID'], 'deployment': checks})
        else:
            if not (dest / 'preflight-passed.json').exists():
                raise RuntimeError('Full native collection/SFT/DPO/deployment preflight has not passed')
            if args.phase == 'collect':
                server, endpoint = serve(base, logs, previous)
                collect(study, dest, logs, args.round, endpoint)
                stop(server)
            elif args.phase == 'fit':
                train(study, logs, 'fit', args.round, args.stage, previous)
            else:
                checkpoint = dest / 'checkpoints' / f'round{args.round}-{args.stage}'
                server, endpoint = serve(base, logs, checkpoint)
                workers = {}
                for benchmark in study['benchmarks']:
                    python = Path(study['asset_root']) / ('webshop-env/bin/python' if benchmark == 'webshop' else 'env/bin/python')
                    command = [str(python), '-u', '-m', 'adm_text_envs.run', '--benchmark', benchmark,
                        '--actor', study['actor'], '--endpoint', endpoint, '--selector-endpoint', endpoint,
                        '--selector-model', 'arm-selector', '--phase', 'pilot', '--split', 'pilot',
                        '--strategies', 'arm5', '--seed', '42', '--limit', str(study['evaluation_tasks_per_environment']),
                        '--selector-study', str(ROOT / 'configs/iterative_adm.yaml'), '--selector-checkpoint', str(checkpoint)]
                    workers[benchmark] = start(command, logs / (benchmark + '-evaluation.log'), dict(os.environ, ADM_STORAGE=str(dest)))
                supervise(workers, logs, server)
                stop(server)
                for benchmark in study['benchmarks']:
                    run = dest / 'runs' / ('selector-' + checkpoint.name) / benchmark / study['actor'] / 'pilot/42'
                    manifest = json.loads((run / 'manifest.json').read_text())
                    audit = audit_run(run, benchmark, study['actor'], 42, study['evaluation_tasks_per_environment'], manifest['config'], ['arm5'])
                    save_json(run / 'audit.json', audit)
        receipt.update(status='completed', completed_at=time.time())
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:500])
        raise
    finally:
        for process in reversed(CHILDREN):
            stop(process)
        receipt['finished_at'] = time.time()
        save_json(logs / 'execution.json', receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
