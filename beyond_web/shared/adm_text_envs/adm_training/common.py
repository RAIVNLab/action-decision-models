"""Small shared utilities. Heavy work must run inside Slurm."""
from adm_text_envs.runtime import resolve_path, ADM_TRAINING_RUN, ASSETS
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = ROOT / 'configs/iterative_adm_v6i.yaml'   # the collection study whose records are reused


def _source():
    import yaml
    study = yaml.safe_load(SOURCE_CONFIG.read_text())
    return Path(resolve_path(study['artifact_root'])) / study['study_id']


SOURCE = _source()
RUN = ADM_TRAINING_RUN
SCRATCH = ASSETS / 'adm-training'
ENVS = ('alfworld_text', 'webshop')
MODEL = resolve_path('${ADM_QWEN35_MODEL}')
LF_REV = 'ce9dc9e072f80fa3abe0989d4ab90da25f083438'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def compute_only():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use the CPU/GPU Slurm entry points; no processing on login nodes')


def check_freeze():
    frozen = read(SOURCE / 'study.json')
    for name, sha in frozen['source_hashes'].items():
        if digest(ROOT / name) != sha:
            raise RuntimeError('Collection source changed: ' + name)
    from adm_text_envs.jobs.iterative_training import git_revision
    assert git_revision(ROOT / 'vendor/LLaMA-Factory') == LF_REV
    lock = RUN / 'framework-lock.json'
    if lock.exists():
        for name, sha in read(lock)['source_hashes'].items():
            if digest(ROOT / name) != sha:
                raise RuntimeError('Training framework source changed: ' + name)


def validate_shared(records, expected_train, expected_dev):
    ids, states, groups, tasks = set(), set(), {}, {}
    for row in records:
        assert row['id'] not in ids and row['state_id'] not in states
        ids.add(row['id']); states.add(row['state_id'])
        lane = row['partition']
        assert lane in ('train', 'development')
        groups.setdefault(lane, set()).add(row['group_id'])
        tasks[row['task_id']] = tasks.get(row['task_id'], 0) + 1
    assert not groups.get('train', set()) & groups.get('development', set())
    assert max(tasks.values(), default=0) <= 10
    assert sum(x['partition'] == 'train' for x in records) == expected_train
    assert sum(x['partition'] == 'development' for x in records) == expected_dev


def verify_prepared(mode):
    check_freeze()
    directory = RUN / mode
    receipt = read(directory / 'prepared.json')
    assert receipt['passed'] and receipt['mode'] == mode
    for name, sha in receipt['files'].items():
        if digest(directory / name) != sha:
            raise RuntimeError('Prepared cohort/config changed: ' + name)
    return receipt


def choose_records(records, train=32, dev=8):
    """Deterministic split-preserving subset, covering each native image count."""
    chosen = []
    for lane, count in [('train', train), ('development', dev)]:
        pool = sorted((x for x in records if x['partition'] == lane), key=lambda x: x['id'])
        selected = {}
        for n in sorted({len(x['sft']['images']) for x in pool}):
            row = next(x for x in pool if len(x['sft']['images']) == n)
            selected[row['id']] = row
        for row in pool:
            if len(selected) >= count:
                break
            selected[row['id']] = row
        assert len(selected) == count
        chosen.extend(selected.values())
    validate_shared(chosen, train, dev)
    return chosen
