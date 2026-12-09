"""Shared helpers for jobs that run inside an existing Slurm allocation.

- allocation, validate_source, source_command, clean_environment, write_json: checks and commands for running a
  preserved OpenWebRL source tree (from scripts/resume_baseline.py, whose resume launcher is not in this release);
- lease_ports, patch_rollout_ports: node-local port-block leases for concurrent model servers (was runtime_ports.py).
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import time


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def allocation(info, job_id, now=None, uid=None, requested_gpus=2, maximum_hours=8):
    """Validate ownership, capacity, state and the existing paid time boundary."""
    if requested_gpus not in (1, 2, 4, 8):
        raise ValueError('Supported profiles use 1, 2, 4 or 8 H200 GPUs.')
    fields = dict(re.findall(r'(\w+)=(\S+)', info))
    uid = os.getuid() if uid is None else uid
    now = time.time() if now is None else now
    if fields.get('JobId') != job_id or fields.get('JobState') != 'RUNNING':
        raise ValueError('The specified allocation is not RUNNING.')
    if not fields.get('UserId', '').endswith(f'({uid})'):
        raise ValueError('The allocation belongs to another user.')
    if fields.get('NumNodes') != '1':
        raise ValueError('This tested workflow requires a single-node allocation.')
    tres = dict(part.split('=', 1) for part in fields['AllocTRES'].split(','))
    cpus, gpus = int(fields['NumCPUs']), int(tres.get('gres/gpu', '0'))
    memory = re.fullmatch(r'([\d.]+)([KMGT])', tres.get('mem', ''))
    gib = float(memory[1]) * {'K': 2**-20, 'M': 2**-10, 'G': 1, 'T': 1024}[memory[2]] if memory else 0
    if cpus < 4 * requested_gpus or gpus < requested_gpus or gib < 120 * requested_gpus:
        raise ValueError(f'This profile needs {requested_gpus} GPUs, {4 * requested_gpus} CPUs and {120 * requested_gpus} GiB in the existing allocation.')
    if int(tres.get('gres/gpu:h200', '0')) < requested_gpus:
        raise ValueError(f'This profile requires {requested_gpus} allocated H200 GPUs.')
    end = datetime.strptime(fields['EndTime'], '%Y-%m-%dT%H:%M:%S').timestamp()
    seconds = min(maximum_hours * 3600, int(end - now) - 180)
    if seconds < 600:
        raise ValueError('Less than 10 minutes remain after the three-minute shutdown margin.')
    return {'job_id': job_id, 'host': fields['NodeList'], 'cpus': cpus,
            'gpus': requested_gpus, 'tensor_parallel_size': requested_gpus, 'allocated_memory_gib': gib, 'end_time': fields['EndTime'],
            'maximum_seconds': seconds, 'shutdown_margin_seconds': 180}


def validate_source(source):
    manifest = read_json(source / 'reference_manifest.json')
    hashes = manifest['recipe_files_sha256']
    if not hashes:
        raise ValueError('Reference source has no recipe hash manifest.')
    for relative, expected in hashes.items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError('Recipe file escapes the preserved source.')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Reference recipe changed: {relative}')
    launcher = source / 'scripts/run_small_baseline.py'
    text = launcher.read_text()
    for required in ['OPENWEBRL_MULTIMODAL_STORAGE_DIR', '--save-debug-rollout-data',
                     '--skip-eval-before-train', "'shutdown_margin_seconds'", "'durable_optimizer_updates_at_start'"]:
        if required not in text:
            raise ValueError(f'Preserved launcher lacks required resume support: {required}')
    collector = (source / 'slime/rollout/sglang_rollout.py').read_text()
    transport = (source / 'slime/utils/rollout_transport.py').read_text()
    if 'await asyncio.to_thread(file_back_completed_group, group)' not in collector or 'malloc_trim' not in transport:
        raise ValueError('Preserved source lacks collection-time image mapping and allocator trim required for 240 GiB.')
    return hashlib.sha256(launcher.read_bytes()).hexdigest()


def source_command(source, argv):
    # shlex.join quotes literal paths; no shell interpolation of credentials.
    return ['bash', '-c', f'set -euo pipefail\nsource {shlex.quote(str(source / "scripts/h200_env.sh"))}\nexec {shlex.join(argv)}']


def clean_environment():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('OPENWEBRL_REPLAY_') or key in {
            'OPENWEBRL_VERIFY_RESUME_ONLY', 'OPENWEBRL_STOP_AFTER_SAVED_ROLLOUT',
            'WANDB_RUN_ID', 'WANDB_SERVICE', 'DRY_RUN', 'SLIME_LOAD_CHECKPOINT', 'SLIME_CKPT_STEP',
            'OVERRIDE_OPT_PARAM_SCHEDULER', 'OPENWEBRL_PENDING_EVAL_ITERATION'}:
            env.pop(key, None)
    return env


# --- port-block leases -----------------------------------------------------------------------------------------
PORT_ENV = 'OPENWEBRL_ROLLOUT_PORT_BASE'
OLD_BASE = 'base_port = max(port_cursors.values()) if port_cursors else 15000'
NEW_BASE = ('base_port = max(port_cursors.values()) if port_cursors else '
            'int(os.environ.get("OPENWEBRL_ROLLOUT_PORT_BASE", "15000"))')


def patch_rollout_ports(text):
    if text.count(OLD_BASE) != 1:
        raise ValueError('Unexpected source for native engine port isolation')
    return text.replace(OLD_BASE, NEW_BASE)


def lease_ports(job, *, directory=None, bases=None, size=256):
    """Return (open lock file, base); keep the file open until workers exit.

    Local file locks isolate cooperating jobs. Probe the entire block to avoid
    pre-existing listeners from jobs using an older launcher. Uncooperative
    processes can still bind later; the native allocator also checks each port.
    """
    directory = Path(directory or f'/tmp/openwebrl-model-ports-{os.getuid()}')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    bases = list(bases if bases is not None else range(20000, 28000, 256))
    offset = int(job) % len(bases)
    for base in bases[offset:]+bases[:offset]:
        handle = (directory/f'{base}.lock').open('a+')
        probes = []
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for port in range(base, base+size):
                probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                probes.append(probe)
                probe.bind(('0.0.0.0', port))
            handle.seek(0); handle.truncate()
            handle.write(str(job)+'\n'); handle.flush()
            return handle, base
        except (BlockingIOError, OSError):
            handle.close()
        finally:
            for probe in probes:
                probe.close()
    raise RuntimeError('No free isolated model-server port block')
