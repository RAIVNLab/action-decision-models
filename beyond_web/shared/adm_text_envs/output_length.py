"""One-factor output-length sensitivity on an immutable pilot prefix."""
from adm_text_envs.config import load_config
import copy
import json
from pathlib import Path

import yaml

from .core import json_hash
from .environments import reserved_for_pilot
from .reference import validate_method


def load_study(root, path):
    study = load_config(Path(path).read_text())
    if (study['actor'] != 'qwen35' or study['seed'] != 42 or
        study['strategies'] != ['greedy', 'gpt5'] or study['actor_max_tokens'] != 2048 or
        study['benchmarks'] != ['alfworld_text', 'webshop'] or
        study['tasks_per_environment'] != 10 or study['automatic_expansion'] is not False or
        study['task_selection'] != 'fixed_prefix_of_original_pilot'):
        raise ValueError('Outside the bounded output-length diagnostic')
    base = load_config((Path(root) / study['base_experiment']).read_text())
    validate_method(base)
    cfg = copy.deepcopy(base)
    cfg.update(protocol_version=4, actor_output_limit_variant='output2048-v1',
               actor_max_tokens=study['actor_max_tokens'], storage=study['output_storage'],
               run_tag_suffix=study['study_id'], seeds=[42], strategies=study['strategies'])
    cfg['output_length_study'] = study
    validate_method(cfg)
    return study, base, cfg


def source_tasks(study, base, benchmark):
    if benchmark not in study['benchmarks']:
        raise ValueError('Environment outside this diagnostic')
    source = Path(base['storage']) / 'runs' / study['source_tag'] / benchmark / 'qwen35/pilot/42'
    manifest = json.loads((source / 'manifest.json').read_text())
    audit = json.loads((source / 'audit.json').read_text())
    if manifest['config'] != base or manifest['seed'] != 42 or manifest['phase'] != 'pilot':
        raise ValueError('Source pilot configuration has changed')
    if not audit.get('passed') or audit.get('manifest_hash') != json_hash(manifest):
        raise ValueError('Source pilot is not audited')
    records = manifest['tasks'][:study['tasks_per_environment']]
    if len(records) != study['tasks_per_environment']:
        raise ValueError('Missing source pilot tasks')
    if any(r['split'] != 'pilot' or not reserved_for_pilot(r['group_id']) for r in records):
        raise ValueError('Only reserved pilot tasks may enter this diagnostic')
    return records, {'source_manifest': str(source / 'manifest.json'),
                     'source_manifest_hash': json_hash(manifest), 'ordered_task_hash': json_hash(records)}
