"""Bounded same-node actor + native environments; no persistent server."""
from adm_text_envs.runtime import BIND, resolve_path
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from adm_text_envs.output_length import load_study, source_tasks
from adm_text_envs.providers import loopback_http_options
from adm_text_envs.context_limit import CONTEXT_POLICY

CHILDREN = []


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)


def start(command, log_path, env=None):
    with log_path.open('w') as output:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                stdout=output, stderr=subprocess.STDOUT)
    CHILDREN.append(proc)
    return proc


def interrupted(number, frame):
    raise RuntimeError('Slurm job interrupted by signal ' + str(number))


def main():
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('An explicit Slurm GPU allocation is required')
    if int(os.environ.get('SLURM_CPUS_PER_TASK', '1')) < 4:
        raise RuntimeError('This bounded runner requires four allocated CPUs')
    study_path = ROOT / 'configs/output_length_2048.yaml'
    study, base, cfg = load_study(ROOT, study_path)
    for benchmark in study['benchmarks']:
        source_tasks(study, base, benchmark)
    dest = Path(cfg['storage']) / study['study_id']
    dest.mkdir(parents=True, exist_ok=True)
    logs = dest / ('job-' + os.environ['SLURM_JOB_ID'])
    logs.mkdir(exist_ok=True)
    previous_receipt = dest / 'execution.json'
    if previous_receipt.exists():
        previous = json.loads(previous_receipt.read_text())
        previous_log = Path(previous['logs']) / 'execution.json'
        if previous['job_id'] != os.environ['SLURM_JOB_ID'] and not previous_log.exists():
            previous_log.write_text(json.dumps(previous, indent=2))
    receipt = {'job_id': os.environ['SLURM_JOB_ID'], 'study': study,
               'context_accounting_policy': CONTEXT_POLICY,
               'status': 'validating', 'started_at': time.time(), 'logs': str(logs)}

    def save():
        receipt['updated_at'] = time.time()
        (dest / 'execution.json').write_text(json.dumps(receipt, indent=2))
        (logs / 'execution.json').write_text(json.dumps(receipt, indent=2))

    save()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        receipt['status'] = 'starting_actor'
        save()
        print(json.dumps({'status': receipt['status']}), flush=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        endpoint = f'http://127.0.0.1:{port}/v1'
        server_env = os.environ.copy()
        for key in ('HF_HOME', 'XDG_CACHE_HOME', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                    'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            server_env['APPTAINERENV_' + key] = os.environ[key]
        server_env['APPTAINERENV_HF_HUB_OFFLINE'] = '1'
        server_env['APPTAINERENV_TOKENIZERS_PARALLELISM'] = 'false'
        command = ['apptainer', 'exec', '--nv', '--cleanenv', '--bind', BIND,
            resolve_path('${ADM_CONTAINER}'), '/usr/local/bin/vllm',
            'serve', cfg['models']['qwen35']['path'], '--served-model-name', cfg['models']['qwen35']['id'],
            '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', '1',
            '--max-model-len', str(cfg['actor_context_tokens']), '--max-num-seqs', '16',
            '--gpu-memory-utilization', '0.75', '--dtype', 'bfloat16',
            '--mm-processor-kwargs', '{"min_pixels":65536,"max_pixels":262144}',
            '--limit-mm-per-prompt', '{"image":10,"video":0}']
        receipt['server_command'] = command
        server = start(command, logs / 'actor.log', server_env)
        deadline = time.monotonic() + 300
        last_probe = None
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError('Actor exited during startup; inspect actor.log')
            try:
                response = requests.get(endpoint + '/models', timeout=3, **loopback_http_options(endpoint))
                probe = {'http_status': response.status_code}
                if response.ok and cfg['models']['qwen35']['id'] in [m['id'] for m in response.json()['data']]:
                    receipt['readiness_probe'] = dict(probe, expected_model=True)
                    break
                if response.ok:
                    raise RuntimeError('A different model is listening on the selected loopback port')
            except requests.RequestException as exc:
                probe = {'error_type': type(exc).__name__}
            if probe != last_probe:
                receipt['readiness_probe'] = probe
                save()
                print(json.dumps({'status': 'starting_actor', 'probe': probe}), flush=True)
                last_probe = probe
            time.sleep(5)
        else:
            raise RuntimeError('Actor readiness exceeded 5 minutes: ' + json.dumps(last_probe))
        receipt.update(status='running', endpoint=endpoint)
        save()
        workers = {}
        worker_env = os.environ.copy()
        worker_env['ADM_STORAGE'] = cfg['storage']
        assets = Path(base['storage'])
        for benchmark in study['benchmarks']:
            python = assets / ('webshop-env/bin/python' if benchmark == 'webshop' else 'env/bin/python')
            workers[benchmark] = start([str(python), '-u', '-m', 'adm_text_envs.run',
                '--benchmark', benchmark, '--actor', study['actor'], '--endpoint', endpoint,
                '--phase', 'pilot', '--split', 'pilot', '--limit', str(study['tasks_per_environment']),
                '--seed', '42', '--strategies', *study['strategies'],
                '--output-length-study', str(study_path)], logs / (benchmark + '.log'), worker_env)
        print(json.dumps({'status': 'running', 'workers': list(workers), 'episodes': 40}), flush=True)
        while any(p.poll() is None for p in workers.values()):
            if server.poll() is not None:
                raise RuntimeError('Actor exited before environment workers finished')
            for benchmark, proc in workers.items():
                if proc.poll() not in (None, 0):
                    raise RuntimeError(benchmark + ' worker failed; inspect its log')
            utilization = subprocess.run(['nvidia-smi', '--id=' + os.environ['CUDA_VISIBLE_DEVICES'],
                '--query-gpu=timestamp,utilization.gpu,memory.used', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10)
            if utilization.returncode == 0:
                with (logs / 'allocated-gpu-utilization.csv').open('a') as log:
                    log.write(utilization.stdout)
            time.sleep(30)
        if any(p.returncode != 0 for p in workers.values()):
            raise RuntimeError('Environment worker failed')
        stop(server)
        receipt['status'] = 'auditing'
        save()
        subprocess.run([sys.executable, str(ROOT / 'adm_text_envs/jobs/report_output_length.py')], cwd=ROOT, check=True)
        receipt['status'] = 'completed'
        receipt['completed_at'] = time.time()
        save()
        print(json.dumps({'status': 'completed', 'report': str(dest / 'comparison.md')}), flush=True)
    except Exception as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:300])
        save()
        raise
    finally:
        for proc in reversed(CHILDREN):
            stop(proc)


if __name__ == '__main__':
    main()
