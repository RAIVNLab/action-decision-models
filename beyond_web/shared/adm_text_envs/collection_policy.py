"""Versioned collection admission and task ordering; no environment changes."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re

from .core import json_hash, stable_seed

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def alf_patterns():
    grammar = (ROOT / 'vendor/alfworld/alfworld/data/alfred.twl2').read_text()
    templates = re.findall(r'template\s*::\s*"([^"]+)"', grammar)
    patterns = []
    for template in templates:
        # TextWorld renders a bracketed generator expression to the entity
        # name; the square brackets are grammar metadata, not action syntax.
        template = re.sub(r'\[\{([^}]+)\}\]', r'{\1}', template)
        parts = re.split(r'(\{[^}]+\})', template)
        patterns.append(re.compile(''.join(r'.+?' if p.startswith('{') else re.escape(p) for p in parts)))
    return patterns


def syntax_valid(action, benchmark):
    if not isinstance(action, str) or not action.strip() or '\n' in action.strip():
        return False
    action = action.strip()
    if benchmark == 'webshop':
        return re.fullmatch(r'(search|click)\[([^\n]+)\]', action) is not None
    return action in ('look', 'inventory', 'help') or any(p.fullmatch(action) for p in alf_patterns())


def admission_reason(row):
    candidates, choice = row['candidates'], row['teacher_selection']
    if row.get('probe'):
        return 'probe'
    if row['teacher_meta'].get('fallback'):
        return 'teacher_fallback'
    if len(candidates) != 5 or type(choice) is not int or not 1 <= choice <= 5:
        return 'teacher_index'
    if any(a.get('finish_reason') == 'length' for a in row['teacher_meta'].get('attempts', [])):
        return 'teacher_truncated'
    if len({c['action'].strip() for c in candidates}) < 2:
        return 'identical_actions'
    if not syntax_valid(candidates[choice - 1]['action'], row['benchmark']):
        return 'selected_action_syntax'
    return None


def content_state_id(row):
    obs = dict(row['observation'])
    # All collector images have content-addressed names. The CPU audit checks
    # each filename against its bytes before these identities are trusted.
    images = [Path(p).stem for p in obs['images']]
    if any(not re.fullmatch(r'[a-f0-9]{64}', p) for p in images):
        raise ValueError('State images must be content addressed')
    obs['images'] = images
    return json_hash([row['task_id'], obs, row['history']])


def ordered_tasks(records, seed, round_index):
    """Group-first, task-type-proportional order with deterministic tie breaks."""
    groups = defaultdict(list)
    for row in records:
        groups[row['group_id']].append(row)
    by_type = defaultdict(list)
    for group, rows in groups.items():
        rows.sort(key=lambda r: stable_seed(seed, round_index, r['task_id'], 'collection-order'))
        by_type[rows[0].get('task_type', 'webshop')].append((group, rows))
    for pools in by_type.values():
        pools.sort(key=lambda x: stable_seed(seed, round_index, x[0], 'group-order'))
    result = []
    depth = 0
    while True:
        layer = {kind: [rows[depth] for _, rows in pools if len(rows) > depth]
                 for kind, pools in by_type.items()}
        weights = {k: len(v) for k, v in layer.items() if v}
        if not weights:
            break
        used = Counter()
        while any(layer.values()):
            kind = min((k for k in weights if layer[k]),
                       key=lambda k: ((used[k] + 1) / weights[k], k))
            result.append(layer[kind].pop(0))
            used[kind] += 1
        depth += 1
    return result


def next_targets(counts, config):
    """Only round zero is authorized for autonomous collection."""
    targets = {}
    for benchmark in config['benchmarks']:
        train = counts.get(benchmark, {}).get('train', 0)
        dev = counts.get(benchmark, {}).get('development', 0)
        final = config['initial_states_per_environment']
        milestone = next((n for n in config['collection_milestones'] if n > train), final)
        targets[benchmark] = {
            'train': min(final - train, config['collection_batch_states'], max(0, milestone - train)),
            'development': min(config['development_states_per_environment'] - dev,
                               50 if train < config['collection_milestones'][0] else 250),
        }
        targets[benchmark] = {k: max(0, v) for k, v in targets[benchmark].items()}
    return targets
