#!/usr/bin/env python3
"""ADM training data job masters (generation p16; ../adm_training_data/ labels the states these jobs collect).

Each opportunity is one discovery trajectory (task, fresh seed) of the SFT actor that captures an anchor at every
window depth it reaches (prefix depths P16_WINDOWS) without stopping; each captured anchor is its own state
(fast1k_lib.window_children). At each anchor the actor proposes 80 actions (5 rounds of 16 on two SFT servers, T = 1.0,
all kept, so 16 five-action sets in sampling order); the first 10 distinct (type, target) keys are executed once and
followed for 3 actor steps, with no outcome judge; a state is kept if >= 2 keys replayed. The browser-operation cap
is 40 instead of 30, so late prefixes plus the lookahead fit.

Tasks: tasks on which an earlier collection's discovery captured an anchor, minus the controlled rollout subset's test tasks
(ADM_DATA_TEST_TASKS: the 86 task ids of the test split of HF zixianma/ADM-Web-Data, controlled-rollouts/), ordered by
that capture rate; each job gets the same order with its own seeds and ids, from opportunity P16_SKIP_OPPS on.
Prior inputs (cross-job deduplication): the labels3 prior plus every state released since.

Recorded invocations (template master rss14; collect with FAST1K_CANDIDATES=10 FAST1K_REPEATS=1
FAST1K_LOOKAHEAD_ONLY=3 BRANCH_REPLAY_RELAX=r4 PARTIAL_MIN_CANDIDATES=2; the pilot p16s00 ran with
BRANCH_REPLAY_RELAX=r2 and no partial release, and was cancelled after 27 minutes with 5 states):
  p16s00, p16s01 (skip 50), p16s02-05 (skip 450/850/1250/1650), p16s06 (2050):
      P16_PRIOR=prior-inputs-wave1.json P16_PRIOR_P16=0
  p16s07-10 (skip 2450/2850/3250/3650): defaults
  p16s11-13 (P16_TASKS=piotr, skip 0/400/800), p16s14-16 (P16_TASKS=rl, skip 3700/4100/4500):
      P16_WINDOWS=3,6,9,12,15,18,21,24,27
e.g. P16_JOB=p16s07 P16_SKIP_OPPS=2450 build_p16_masters.py

Ported from the collection's build_p16_masters_v5.py, which is the wave-1
build_p16_masters.py plus P16_WINDOWS, P16_TASKS and the p16 prior glob (v3). Changes: paths come from fast1k_lib;
the prior file and its p16 glob are set by P16_PRIOR and P16_PRIOR_P16 so one script covers every wave.
Usage: P16_JOB=... [P16_SKIP_OPPS=N] [P16_TASKS=piotr|rl] [P16_WINDOWS=...] build_p16_masters.py [--dry-run]
"""
import collections, glob, hashlib, json, os, random, sys, time
from pathlib import Path
LOOKAHEAD = Path(__file__).resolve().parents[1]  # scripts/lookahead/: fast1k_lib.py, datasets/
sys.path[:0] = [str(LOOKAHEAD), str(LOOKAHEAD / 'datasets')]
from fast1k_lib import FAST1K as F, RECOLLECT as X, native_key, sha, write  # noqa: E402
LATE = X/'p16'                             # p16 campaign root (jobs/ under it)
NS = 'p16-k3-windows-d0to18-s3-20261031'    # seed namespace: part of every opportunity id and seed, keep unchanged
BASE_PRIOR = X/'jobs/prior-inputs-base.json'
PRIOR = LATE/'jobs'/(os.environ.get('P16_PRIOR') or 'prior-inputs.json')
PRIOR_P16 = os.environ.get('P16_PRIOR_P16', '1') != '0'   # v3: the prior also holds states of earlier p16 jobs
def collection_task_ids(ids):
    """Task ids from a released file, in the collection's form. The released data drops the `piotr_release/` prefix
    of the earlier release's tasks (bare 24-hex ids); lists that keep it pass through unchanged."""
    return {t if '/' in t else 'piotr_release/' + t for t in ids}


TEST_TASKS = collection_task_ids(json.loads(Path(os.environ.get('ADM_DATA_TEST_TASKS') or LATE/'collector/head_test_tasks.json').read_text()))
WINDOWS = [int(x) for x in (os.environ.get('P16_WINDOWS') or '0,3,6,9,12,15,18').split(',')]   # prefix depths; decision position = depth + 1. v4 (2026-11-01): wave 4 drops depth 0 (47% of p16 states were depth 0; user asked for a balanced spread over steps)
ACTION_LIMIT = 40
PER_JOB = int(os.environ.get("P16_PER_JOB") or 400)                           # 4-hour pilot jobs; more than can be used, the job stops at its deadline
JOBS = {os.environ.get('P16_JOB', 'p16s00'): 'rss14'}   # v2: P16_JOB=p16s01 (R4 replay + partial release)
DEDUP = 'p16s[0-9][0-9]/seg*/states/*/release.json'
REACH_MIN_POSITION = 1
SEED = 2026103101


def reached(sd):
    """Did discovery capture the anchor of this planned state? None = never attempted."""
    if (sd/'release.json').exists():
        return True
    if not (sd/'reject.json').exists():
        return None
    try:
        r = json.loads((sd/'reject.json').read_text())
    except ValueError:
        return None
    return not (r.get('stage') == 'discovery' and r.get('reason') in ('anchor_not_captured', 'worker_failed'))


def reach_evidence():
    att, got, meta = collections.Counter(), collections.Counter(), {}
    plans = glob.glob(f'{F}/jobs/job*/seg*/plan.json') + glob.glob(f'{X}/jobs/*/seg*/plan.json')
    for plan in plans:
        try:
            p = json.loads(Path(plan).read_text())
        except ValueError:
            continue
        for st in p.get('states', []):
            if int(st.get('decision_position') or 0) < REACH_MIN_POSITION:
                continue
            ok = reached(Path(plan).parent/'states'/st['id'])
            if ok is None:
                continue
            att[st['task_id']] += 1; got[st['task_id']] += ok
            meta.setdefault(st['task_id'], dict(task_group=st['task_group'], split=st.get('split', 'train')))
    return att, got, meta, len(plans)


def build_prior():
    base = json.loads(BASE_PRIOR.read_text())
    rows = list(base['states'])
    seen = {r['state_id'] for r in rows}
    built = time.mktime(time.strptime(base['built'], '%Y-%m-%d %H:%M:%S'))
    added, errors = 0, collections.Counter()
    for rel in (glob.glob(f'{X}/jobs/*/seg*/states/*/release.json') + glob.glob(f'{X}/late-k3/jobs/*/seg*/states/*/release.json')
                + (glob.glob(f'{LATE}/jobs/*/seg*/states/*/release.json') if PRIOR_P16 else [])):   # v3: also p16s00-06
        sd = Path(rel).parent
        if sd.name in seen or os.path.getmtime(rel) < built - 86400:
            continue
        try:
            ref = json.loads((sd/'anchor-reference.json').read_text()); anchor = json.loads(Path(ref['path']).read_text())
            md = anchor.get('state_metadata') or {}
            rows.append(dict(state_id=sd.name, split=md.get('split') or 'train', task_group=md.get('task_group'), discovery_seed=None,
                             pre_action_fingerprint=anchor['pre_action_input_sha256'],
                             native_key=native_key(anchor, md.get('task_group')), cohort='released_after_labels3_prior'))
            seen.add(sd.name); added += 1
        except Exception as exc:
            errors[type(exc).__name__] += 1
    return dict(schema='prior-inputs-v1', built=time.strftime('%F %T'), base=str(BASE_PRIOR), added_since_base=added,
                load_errors=dict(errors), states=rows)


def main():
    dry = '--dry-run' in sys.argv
    for job in JOBS:
        if any((LATE/'jobs'/job).glob('seg*/state.sqlite3')):
            raise SystemExit(f'{job} already has a ledger')
    att, got, meta, nplans = reach_evidence()
    rate = {t: (got[t] + 1) / (att[t] + 2) for t in att}
    tasks_ok = sorted((t for t in att if got[t] >= 1 and t not in TEST_TASKS), key=lambda t: (-rate[t], -got[t], t))
    print('plans scanned', nplans, 'tasks with attempts at position >=', REACH_MIN_POSITION, len(att),
          'with >=1 capture (non-test)', len(tasks_ok))
    records = {}
    for f in list(F.glob('jobs/jobwg*/data/tasks.jsonl')) + list(X.glob('jobs/*/data/tasks.jsonl')):
        for line in open(f):
            r = json.loads(line); records.setdefault(r['metadata']['task_id'], r)
    tasks_ok = [t for t in tasks_ok if t in records]
    # v5 (2026-11-01): user chose a 50/50 RL / Piotr-task wave 4: P16_TASKS=piotr keeps only Piotr's released (SFT-trajectory)
    # tasks, P16_TASKS=rl only the OpenWebRL RL-pool tasks; unset keeps both. Seeds and ids include the job name, so revisiting
    # a task with a new job gives a fresh discovery trajectory.
    which = os.environ.get('P16_TASKS')
    if which:
        tasks_ok = [t for t in tasks_ok if t.startswith('piotr_release/') == (which == 'piotr')]
    from urllib.parse import urlparse
    site = {t: (urlparse(records[t]['metadata'].get('start_url') or '').hostname or '').removeprefix('www.') for t in tasks_ok}
    evidence = dict(namespace=NS, built=time.strftime('%F %T'), min_position=REACH_MIN_POSITION, plans_scanned=nplans,
                    tasks=[dict(task_id=t, attempts=att[t], captured=got[t], rate=round(rate[t], 4), site=site[t]) for t in tasks_ok])
    write(LATE/'jobs/task-reach-evidence-p16.json', evidence)
    print('tasks used', len(tasks_ok), 'captures', sum(got[t] for t in tasks_ok), 'attempts', sum(att[t] for t in tasks_ok))
    print('top sites', collections.Counter(site[t] for t in tasks_ok).most_common(12))
    need = PER_JOB                       # each job gets the same task order with its own seeds and ids
    rng = random.Random(SEED)
    # higher-reach tasks first in each pass; fresh seed per pass
    ordered, p = [], 0
    skip = int(os.environ.get('P16_SKIP_OPPS') or 0)   # v2: opportunity offset per job (tasks x passes, fresh seeds per pass)
    while len(ordered) < need + skip:
        p += 1
        ordered += [(p, t) for t in tasks_ok]
    ordered = ordered[skip:skip + need]
    if dry:
        print('dry run: passes', p, 'opportunities', len(ordered)); return
    prior = build_prior()
    write(PRIOR, prior)
    print('prior states', len(prior['states']), 'added since labels3 prior', prior['added_since_base'], 'errors', prior['load_errors'])
    def opportunities(job):
        out = []
        for sp, t in ordered:
            oid = hashlib.sha256(json.dumps([NS, job, sp, t]).encode()).hexdigest()[:32]
            seed = int.from_bytes(hashlib.sha256(json.dumps([NS, job, sp, t, 'seed']).encode()).digest()[:8], 'big') % (2**31 - 1)
            out.append(dict(task_group=meta[t]['task_group'], task_id=t, decision_position=WINDOWS[-1] + 1, depth=WINDOWS[-1],
                            depth_band='1-19', split=meta[t]['split'], requires_distinct_native_pre_action_input=True,
                            schema='diverse2-opportunity-v1', namespace=NS, seed_pass=sp, opportunity_id=oid,
                            discovery_seed=seed, seed_collision_nonce=0, archived_teacher_labels_inherited=False, site=site[t],
                            window_depths=WINDOWS, prefix_seed_namespace=[NS, oid, 'prefix'],
                            candidate_seed_namespace=[NS, oid, 'candidate'], continuation_seed_namespace=[NS, oid, 'suffix']))
        return out
    for k, (job, tmpl) in enumerate(JOBS.items()):
        sft = job.startswith('p16s')
        template = json.loads((X/'jobs'/tmpl/'master.json').read_text())
        actor = template['science']['worker_config']['actor_checkpoint']
        assert ('OpenWebRL-4B-SFT' in actor) == sft
        cohort = 'p16_k3_sft_windows' if sft else 'p16_k3_rl_windows'
        sub = [dict(o, cohort=cohort) for o in opportunities(job)]   # same task order for both checkpoints, own seeds/ids
        for i, o in enumerate(sub):
            o['registry_index'] = i
        root = LATE/'jobs'/job
        tf = root/'data/tasks.jsonl'; tf.parent.mkdir(parents=True, exist_ok=True)
        tf.write_text(''.join(json.dumps(records[t]) + '\n' for t in sorted({o['task_id'] for o in sub})))
        name = 'sft' if sft else 'rl'
        write(root/'master.json', dict(template, cohort=cohort, job=job, root=str(root), task_file=str(tf), task_file_sha256=sha(tf),
              prior_inputs=str(PRIOR), dedup_glob=DEDUP, diverse_min_distinct=2, diverse_max_draws=80, diverse_all_draws=True, segment_states=40,
              second_proposer_checkpoint=actor, proposer_names=f'{name},{name}',
              anchor_windows=WINDOWS, controlled_action_limit=ACTION_LIMIT,
              **({'actor': actor} if not sft else {}),
              registry=dict(template['registry'], cohort=cohort, built=time.strftime('%F %T'), second_proposer=actor,
                            candidates=f'5 rounds of 16 proposals (80 = 16 panels x 5, all kept), all from the {name.upper()} ckpt (two servers, T1.0) -> first 10 distinct targets (rule v2) executed; keep if >=2 distinct; fillers not executed',
                            opportunities=f'tasks whose earlier discovery reached decision position >= {REACH_MIN_POSITION} (incl. Wikipedia) minus the 86 head test tasks; one discovery trajectory per (task, seed) captures anchors at decision positions {[d + 1 for d in WINDOWS]}',
                            mode='labels-only: 1 continuation per distinct candidate, 3 lookahead steps, no outcome judge; browser-operation cap 40'),
              opportunities=sub))
        knobs = json.loads((X/'jobs'/tmpl/'knobs.json').read_text())
        knobs.update(max_states_in_flight=8, max_probes=3, discovery_concurrency=8, lookahead_discovered=24)
        write(root/'knobs.json', knobs)
        print(job, cohort, len(sub), 'opps', len({o['task_id'] for o in sub}), 'tasks', 'passes', p)


if __name__ == '__main__':
    main()
