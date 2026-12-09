#!/usr/bin/env python3
"""ADM training data: five-action sets and their GPT-5.5 H = 4 labelling plan (no GPU needed; the labelling itself is
../label_lookahead.py).

Each accepted state of a p16 collection job (../lookahead/, generation p16) keeps the actor's 80 proposals (T = 1.0)
in sampling order. Set k is draws 5k..5k+4, k = 0..15. A set is skipped if its five actions are all the same string,
and dropped if its actions (as a multiset) equal an earlier set's of the same state. A set is kept only if every
draw's (type, target) key was executed with a 3-step lookahead (the first 10 distinct keys, minus failed
executions), and it has at least MIN_TARGETS distinct executed keys.

  panels  -> <batch>/panels.jsonl (state, panel, draws, texts, executed candidate per draw) + panels-summary.json
  plan    -> <batch>/k3/plan.json: one GPT-5.5 call per set (effort high, 16,384 output tokens), showing the set's
             five draws (their own texts), each with the immediate result and the next 3 actor steps of the executed
             draw of the same key: screenshots only (no page text), no past steps, final answer hidden, one seeded
             random candidate order. With the candidate step this is the paper's H = 4.
             Also <batch>/k3/approval.json, which label_lookahead.py requires (plan sha256 and USD cap).
  reuse   -> copy finished judgments of identical sets (same label id) from REUSE_BATCHES instead of calling again

Batches of the paper's data (all with the defaults below unless named):
  p16a  LABELS_JOBS=p16s00,p16s01 MAX_STATES=50 (pilot, MIN_TARGETS=1)
  p16d  LABELS_JOBS=p16s00..p16s06 MIN_TARGETS=2 MAX_PANELS=8 EXCLUDE_BATCHES=p16a REUSE_BATCHES=p16b,p16c
  p16e  LABELS_JOBS=p16s00..p16s06 MIN_TARGETS=2 SKIP_PANELS=8 EXCLUDE_BATCHES=p16a REUSE_BATCHES=p16b,p16c
  p16f  LABELS_JOBS=p16s07..p16s10 MIN_TARGETS=2
  p16g  LABELS_JOBS=p16s11..p16s16 MIN_TARGETS=2
(p16b and p16c were pilot batches whose labels p16d/p16e reuse; they are not used directly.)

Then, per batch: label_lookahead.py dry-run | register --job ID | execute --job ID, with --root <batch>/k3.

Ported from the collection's p16_labels.py. Changes: paths come from ADM_DATA_ROOT; the base request settings,
read there from the GPT-5.5 labelling plan, are written out below (BASE_PLAN); the plan's worker source is this release; the pre-execution arm (`pre`) is left out.
Usage: LABELS_BATCH=p16g LABELS_JOBS=... LABELS_APPROVAL='...' label_panels.py panels | plan | reuse
"""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WEB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WEB))
from openwebrl.lookahead.branch_protocol import _target, action_key  # noqa: E402
from openwebrl.paths import collection_path  # noqa: E402

P16 = Path(os.environ.get('ADM_DATA_ROOT') or collection_path('recollect/p16'))
LABELS = Path(os.environ.get('ADM_DATA_LABELS') or P16/'labels')
BATCH = os.environ.get('LABELS_BATCH', 'p16a')
D = LABELS/BATCH
JOBS = os.environ.get('LABELS_JOBS', 'p16s00').split(',')
# the 86 task ids of the controlled rollout subset's test split (HF zixianma/ADM-Web-Data, controlled-rollouts/, split test, column task_id)
def collection_task_ids(ids):
    """Task ids from a released file, in the collection's form. The released data drops the `piotr_release/` prefix
    of the earlier release's tasks (bare 24-hex ids); lists that keep it pass through unchanged."""
    return {t if '/' in t else 'piotr_release/' + t for t in ids}


TEST_TASKS = collection_task_ids(json.loads(Path(os.environ.get('ADM_DATA_TEST_TASKS') or P16/'collector/head_test_tasks.json').read_text()))
NDRAWS, PANEL = 80, 5
K3_CAP_USD = float(os.environ.get('K3_CAP_USD', '105'))
APPROVAL = os.environ.get('LABELS_APPROVAL', '')
# keep sets with >= MIN_TARGETS distinct executed keys; skip states already labelled in EXCLUDE_BATCHES
MIN_TARGETS = int(os.environ.get('MIN_TARGETS') or 1)
# first MAX_PANELS kept sets per state in sampling order (0 = all)
MAX_PANELS = int(os.environ.get('MAX_PANELS') or 0)
# skip the first SKIP_PANELS kept sets per state (labelled in an earlier batch)
SKIP_PANELS = int(os.environ.get('SKIP_PANELS') or 0)
REUSE_BATCHES = [b for b in os.environ.get('REUSE_BATCHES', '').split(',') if b]
EXCLUDE_BATCHES = [b for b in os.environ.get('EXCLUDE_BATCHES', '').split(',') if b]

# The labeller settings (the GPT-5.5 labelling plan without its states and paths).
BASE_PLAN = dict(lookahead_steps=3, evidence_draw=0, hide_final_answer=True, conditions=['lookahead'], history_images=0,
                 history_format='steps', history_steps=0, action_chars=1500, lookahead_feedback=True, images='all',
                 state_text='none', model='gpt-5.5', effort='high', max_output_tokens=16384,
                 price_usd_per_million={'input_cache_write': 5.0, 'output': 30.0}, calls_per_state=1, orders='random:1')


def split(text):
    """openwebrl.adm.inference.split_response."""
    if '</think>' in text:
        thought, action = text.split('</think>', 1)
        return thought.rsplit('<think>', 1)[-1].strip(), action.strip()
    return '', text.strip()


def key(output, el):
    try:
        return json.dumps([_target(c, el) for c in json.loads(action_key(output))])
    except (ValueError, TypeError, KeyError, IndexError):
        return None


def replay_rule(release):
    """Loosest rule any released replay check needed: strict < r2 < r3 < r4 (r4 checks record passes_r2/passes_r3), so
    R4-collected states can be filtered back to r2 post hoc."""
    worst = 0
    for d in release['attempt_directories']:
        for c in json.loads((Path(d)/'ready.json').read_text())['checks']:
            lvl = {None: 0, 'r2': 1}.get(c.get('relaxed'))
            if lvl is None:
                lvl = 1 if c.get('passes_r2') else 2 if c.get('passes_r3') else 3
            worst = max(worst, lvl)
    return ['strict', 'r2', 'r3', 'r4'][worst]


def accepted():
    for j in JOBS:
        ev = P16/'jobs'/j/'events.jsonl'
        if not ev.exists():
            continue
        for line in open(ev):
            e = json.loads(line)
            if e['event'] != 'accepted':
                continue
            rel = next((P16/'jobs'/j).glob(f"seg*/states/{e['state']}/release.json"))
            ref = json.loads((rel.parent/'anchor-reference.json').read_text())
            an = json.loads(Path(ref['path']).read_text())
            # window discovery: the 80 draws of this anchor are those journaled just before its window_anchor_saved
            draws, batch, last = None, {}, None
            for f in sorted((Path(ref['path']).parent/'events').glob('*.json')):
                x = json.loads(f.read_text())
                r = x.get('record')
                r = r if isinstance(r, dict) or r is None else json.loads(r)
                if x.get('event') == 'candidate_draw':
                    batch[int(r['index'])] = r['output']
                elif x.get('event') == 'proposal_rounds':
                    last, batch = batch, {}
                elif x.get('event') == 'window_anchor_saved' and r['path'] == ref['path']:
                    draws = last
                    break
            assert draws is not None and sorted(draws) == list(range(NDRAWS)), e['state']
            assert all(c['output'][0] == draws[c['draw']][0] for c in an['candidates']), e['state']
            assert an['task_id'] not in TEST_TASKS
            yield dict(job=j, state=e['state'], root=str(rel.parent.parent.parent), anchor_path=ref['path'], anchor=an,
                       texts=[draws[i][0] for i in range(NDRAWS)], outputs=[draws[i] for i in range(NDRAWS)],
                       release=json.loads(rel.read_text()))


def panels():
    D.mkdir(parents=True, exist_ok=True)
    rows, stats = [], collections.Counter()
    states = list(accepted())
    limit = int(os.environ.get('MAX_STATES') or 0)
    done = {json.loads(l)['state'] for b in EXCLUDE_BATCHES for l in open(LABELS/b/'panels.jsonl')}
    stats['excluded_already_labelled'] = sum(s['state'] in done for s in states)
    states = [s for s in states if s['state'] not in done]
    if limit:
        states = sorted(states, key=lambda s: hashlib.sha256(s['state'].encode()).hexdigest())[:limit]
    for s in states:
        an = s['anchor']; sid = s['state']
        el = ((an.get('evidence') or {}).get('page') or {}).get('interactive_elements') or []
        executed = {c['diversity_key']: i for i, c in enumerate(an['candidates']) if not c.get('filler')}
        rel = s['release']   # partial release: planned_candidates = all executed targets, executed_candidates = released subset
        assert sorted(executed.values()) == rel.get('planned_candidates', rel['executed_candidates']), sid
        executed = {k: c for k, c in executed.items() if c in rel['executed_candidates']}
        evidenced = {json.loads((Path(d)/'immediate.json').read_text())['candidate'] for d in s['release']['attempt_directories']
                     if (Path(d)/'immediate.json').exists()}
        executed = {k: c for k, c in executed.items() if c in evidenced}   # failed executions have no lookahead
        seen, kept, seen_ok = set(), 0, 0
        for k in range(NDRAWS // PANEL):
            idx = list(range(PANEL * k, PANEL * k + PANEL))
            acts = [split(s['texts'][i])[1] for i in idx]
            stats['panels'] += 1
            if len(set(acts)) == 1:
                stats['skip_all_same_action'] += 1; continue
            sig = tuple(sorted(acts))
            if sig in seen:
                stats['drop_duplicate_set'] += 1; continue
            seen.add(sig)
            ex = [executed.get(key(s['outputs'][i], el)) for i in idx]
            if any(c is None for c in ex):
                stats['drop_unexecuted_target'] += 1; continue
            if len(set(ex)) < MIN_TARGETS:
                stats['drop_few_targets'] += 1; continue
            if MAX_PANELS and kept >= MAX_PANELS:
                stats['drop_over_state_cap'] += 1; continue
            if seen_ok < SKIP_PANELS:
                seen_ok += 1; stats['skip_labelled_earlier'] += 1; continue
            stats['kept'] += 1; kept += 1
            rows.append(dict(state=sid, job=s['job'], root=s['root'], anchor=s['anchor_path'], task_id=an['task_id'],
                             depth=an['depth'], panel=k, draws=idx, texts=[s['texts'][i] for i in idx], executed=ex,
                             distinct_targets=len(set(ex)), replay_rule=replay_rule(s['release'])))
        stats['states_with_panel'] += kept > 0
    with open(D/'panels.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = dict(accepted=len(states), **stats, panels_per_state=round(stats['kept'] / max(1, stats['states_with_panel']), 2),
                   distinct_targets_hist=dict(sorted(collections.Counter(r['distinct_targets'] for r in rows).items())))
    (D/'panels-summary.json').write_text(json.dumps(summary, indent=1)); print(json.dumps(summary))


def plan():
    if not APPROVAL:
        raise SystemExit('set LABELS_APPROVAL to a record of who approved the GPT-5.5 spend (K3_CAP_USD)')
    rows = [json.loads(l) for l in open(D/'panels.jsonl')]
    root = D/'k3'; root.mkdir(parents=True, exist_ok=True)
    entries = [dict(state=r['state'], collection='p16_k3_sft_windows', root=r['root'], label_id=f"{r['state']}-p{r['panel']:02d}",
                    candidates=r['executed'], texts=r['texts'], done_responses=[None] * PANEL) for r in rows]
    p = dict(BASE_PLAN, root=str(root), source=str(WEB), states=entries, state_list=None, collection=None, states_from=None,
             note='p16 (Recipe 3): one GPT-5.5 H=4 call per five-action set (5 draws with their own texts, each shown '
                  'with the lookahead of the executed draw of its target)')
    (root/'plan.json').write_text(json.dumps(p, ensure_ascii=False, indent=1))
    sha = hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/'approval.json').write_text(json.dumps(dict(approved=True, plan_sha256=sha, caps=dict(calls=len(entries) + 40, usd=K3_CAP_USD),
        approved_by_user=APPROVAL, batch=BATCH, created_unix=time.time()), indent=1))
    print(json.dumps(dict(k3_calls=len(entries), cap_usd=K3_CAP_USD)))


def reuse():
    import shutil
    ids = {f"{r['state']}-p{r['panel']:02d}" for r in map(json.loads, open(D/'panels.jsonl'))}
    n = collections.Counter()
    dst = D/'k3'/'judgments'; dst.mkdir(parents=True, exist_ok=True)
    for b in REUSE_BATCHES:
        for f in (LABELS/b/'k3'/'judgments').glob('*.json'):
            if f.stem in ids and not (dst/f.name).exists() and json.loads(f.read_text()):
                shutil.copy2(f, dst/f.name); n['k3/judgments'] += 1
    print(json.dumps(dict(reused=n)))


if __name__ == '__main__':
    {'panels': panels, 'plan': plan, 'reuse': reuse}[sys.argv[1]]()
