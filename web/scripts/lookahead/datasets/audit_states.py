#!/usr/bin/env python3
"""Independent audit of Piotr-matched branch states (old shards + fast1k). Read-only.

For every released state: completeness (40 crossed records), validity under the
shared rule (openwebrl.outcome_validity.classify_branch), usability (every action
>= --min-valid valid draws), uniqueness under three keys, and distributions.

Uniqueness keys (duplicates keep the earliest release):
  native   task group + visible browser snapshot (url, title, text, scroll, history
           length, forms, focus); the conservative key of the 2026-10-11 inventory audit
  input    exact pre-action model input (pre_action_input_sha256)
  page     task group + active-tab URL + title (loose near-duplicate signal; reported only)
"""
import argparse
import collections
import copy
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path
LOOKAHEAD = Path(__file__).resolve().parents[1]  # scripts/lookahead/: fast1k_lib.py, datasets/
sys.path[:0] = [str(LOOKAHEAD), str(LOOKAHEAD / 'datasets')]

WEB = Path(__file__).resolve().parents[3]  # web/
sys.path.insert(0, str(WEB))
from openwebrl.outcome_validity import classify_branch  # noqa: E402

from openwebrl.paths import collection_path  # noqa: E402

BASE = str(collection_path()) + '/'
RELEASES = (BASE + 'parallel10/shards/shard*/states/*/release.json',
            BASE + 'fast1k/jobs/job[0-9][0-9]/seg*/states/*/release.json')
# Separate cohort (OpenWebRL RL tasks from WebGym); never counted toward the matched totals.
WEBGYM_RELEASES = (BASE + 'fast1k/jobs/jobwg*/seg*/states/*/release.json',)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def visible(snapshot):
    value = copy.deepcopy(snapshot)
    value.pop('storage', None)
    for page in value.get('pages', []):
        page.pop('session', None)
    return value


def last_rollout(directory):
    files = sorted(glob.glob(os.path.join(directory, 'rollouts', 'turn', '*', '*.json')))
    if not files:
        return None
    value = json.loads(Path(files[-1]).read_text())
    return dict(status=value.get('status'), terminate_reason=value.get('terminate_reason'))


def nonweb_page(url):
    """Chrome's own error page or a blank/new tab: not a real website state (excluded from counts)."""
    url = (url or '').strip().lower()
    return not url.startswith(('http://', 'https://')) or 'chromewebdata' in url


def load_state(release_path):
    state_dir = os.path.dirname(release_path)
    release = json.loads(Path(release_path).read_text())
    anchor_path = json.loads(Path(state_dir, 'anchor-reference.json').read_text())['path']
    anchor = json.loads(Path(anchor_path).read_text())
    rows = []
    for directory in release['attempt_directories']:
        path = os.path.join(directory, 'result.json')
        if os.path.exists(path):
            result = json.loads(Path(path).read_text())
            rows.append((result, classify_branch(result, last_rollout(directory))))
    meta = anchor.get('state_metadata') or {}
    snap = anchor['before_observation']['branch_snapshot']
    pages = snap.get('pages') or [{}]
    page = pages[snap.get('active_tab', 0)] if pages else {}
    group = meta.get('task_group')
    return dict(
        state=os.path.basename(state_dir), source='fast1k' if '/fast1k-' in release_path else 'old',
        url=anchor['before_observation'].get('active_tab_url') or page.get('url'),
        nonweb=nonweb_page(anchor['before_observation'].get('active_tab_url') or page.get('url')),
        released=release.get('released_unix'), task_id=anchor.get('task_id'), task_group=group,
        split=meta.get('split'), decision_position=meta.get('decision_position'), depth_band=meta.get('depth_band'),
        seed_pass=meta.get('seed_pass', 2),
        keys=dict(native=digest([group, visible(snap)]), input=anchor.get('pre_action_input_sha256'),
                  page=digest([group, page.get('url'), page.get('title')])),
        cells={(r['candidate'], r['repeat']) for r, _ in rows},
        valid_per_action=[sum(o.valid for r, o in rows if r['candidate'] == c) for c in range(5)],
        native_valid=sum(r.get('valid') is True for r, _ in rows))


def webgym_summary(min_valid):
    states = []
    for pattern in WEBGYM_RELEASES:
        for path in glob.glob(pattern):
            try:
                states.append(load_state(path))
            except Exception:
                pass
    states.sort(key=lambda s: s['released'] or 0)
    seen, out = set(), collections.Counter()
    tasks, groups = set(), set()
    for s in states:
        if len(s['cells']) != 40:
            continue
        out['complete'] += 1
        if s['nonweb']:
            out['nonweb_excluded'] += 1; continue
        if s['keys']['native'] in seen or s['keys']['input'] in seen:
            out['duplicates'] += 1; continue
        seen.update((s['keys']['native'], s['keys']['input']))
        out['unique'] += 1
        if min(s['valid_per_action']) >= min_valid:
            out['usable'] += 1; tasks.add(s['task_id'])
        out['all_8_valid_every_action'] += min(s['valid_per_action']) == 8
    return dict(out, released=len(states), usable_tasks=len(tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-valid', type=int, default=5)
    parser.add_argument('--out')
    args = parser.parse_args()
    states, errors = [], collections.Counter()
    for pattern in RELEASES:
        for path in glob.glob(pattern):
            try:
                states.append(load_state(path))
            except Exception as exc:  # incomplete or in-progress artifacts
                errors[type(exc).__name__] += 1
    states.sort(key=lambda s: s['released'] or 0)
    complete = [s for s in states if len(s['cells']) == 40 and all(n is not None for n in s['valid_per_action'])]
    seen = {k: {} for k in ('native', 'input', 'page')}
    for s in complete:
        s['dup_of'] = {}
        for k in seen:
            first = seen[k].setdefault(s['keys'][k], s['state'])
            if first != s['state']:
                s['dup_of'][k] = first
    nonweb = [s for s in complete if s['nonweb']]
    unique = [s for s in complete if 'native' not in s['dup_of'] and 'input' not in s['dup_of'] and not s['nonweb']]
    usable = [s for s in unique if min(s['valid_per_action']) >= args.min_valid]

    def dist(rows, key):
        return dict(sorted(collections.Counter(str(r[key]) for r in rows).items()))

    report = dict(
        schema='piotr-matched-state-audit-v1', epoch=time.time(), min_valid_per_action=args.min_valid,
        released=len(states), unreadable=dict(errors),
        complete_panels=len(complete),
        nonweb_excluded=dict(total=len(nonweb), chrome_error=sum('chromewebdata' in str(s.get('url', '')) for s in nonweb)),
        duplicates=dict(native=sum('native' in s['dup_of'] for s in complete),
                        exact_model_input=sum('input' in s['dup_of'] for s in complete),
                        same_task_url_title_reported_only=sum('page' in s['dup_of'] for s in complete)),
        unique_complete=len(unique), unique_usable=len(usable),
        unique_all40_valid=sum(sum(s['valid_per_action']) == 40 for s in unique),
        by_source={src: dict(complete=sum(s['source'] == src for s in complete),
                             unique=sum(s['source'] == src for s in unique),
                             usable=sum(s['source'] == src for s in usable),
                             all_8_valid_every_action=sum(s['source'] == src and min(s['valid_per_action']) == 8 for s in unique))
                    for src in ('old', 'fast1k')},
        usable_distribution=dict(decision_position=dist(usable, 'decision_position'), depth_band=dist(usable, 'depth_band'),
                                 split=dist(usable, 'split'), seed_pass=dist(usable, 'seed_pass')),
        usable_tasks=len({s['task_id'] for s in usable}), usable_task_groups=len({s['task_group'] for s in usable}),
        usable_states_per_task_group=dict(sorted(collections.Counter(
            collections.Counter(s['task_group'] for s in usable).values()).items())),
        duplicate_examples=[dict(state=s['state'], source=s['source'], dup_of=s['dup_of']) for s in complete if s['dup_of']][:20])
    report['webgym'] = webgym_summary(args.min_valid)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != 'duplicate_examples'}, indent=1))


if __name__ == '__main__':
    main()
