"""Shared helpers for the pipelined lookahead collector (no allocation, browser, model or judge calls).

From the diverse-generation collector's fast1k_lib.py. Changes: site paths come from openwebrl.paths
(ADM_COLLECTION_ROOT); the default worker source is this release; release_science() is new.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WEB = Path(__file__).resolve().parents[2]  # web/: the openwebrl package, prompts and scripts
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))
from openwebrl.paths import checkpoint_path, collection_path, runtime_path  # noqa: E402

RUNTIME = runtime_path()
FAST1K = collection_path('fast1k')                 # fast1k campaign: job*/jobwg* masters and ledgers
RECOLLECT = collection_path('recollect')           # recollect campaign: r* masters and ledgers
RR_JOBS = collection_path('record-replay/jobs')    # record-and-replay jobs (judge budget pool only)
OLD = collection_path('parallel10/shards')         # first collected states
TEMPLATE = OLD/'shard0/phases/fresh-seed-pass2-v1/plan.json'
REGISTRY = collection_path('registry/opportunities.proposed.private.jsonl')
# The frozen masters name the browser server openwebrl.arm_branch_browser and pin its source sha256. It is now
# openwebrl.lookahead.branch_browser, changed only in the import path of controlled_browser_server (same package now).
SERVER_MODULE = 'openwebrl.lookahead.branch_browser'
SERVER_IMPORT = (b'from openwebrl.lookahead import controlled_browser_server', b'from openwebrl import controlled_browser_server')
REGISTRY_SHA256 = '99f67cb396e469e6487f02c23356efd50ed020462a21b27e3229baa083e8c76b'
SOURCE = Path(os.environ.get('FAST1K_SOURCE') or WEB)  # source tree the workers run from (default: this release)
# p16 (ADM training data): FAST1K_CANDIDATES=10 distinct actions executed, FAST1K_REPEATS=1 execution each, FAST1K_LOOKAHEAD_ONLY=3
# (candidate + 3 actor steps, no judge). Unset, every earlier generation keeps 5 x 8 with judged continuations.
CANDIDATES, REPEATS = int(os.environ.get('FAST1K_CANDIDATES', '5')), int(os.environ.get('FAST1K_REPEATS', '8'))
LOOKAHEAD_ONLY = int(os.environ.get('FAST1K_LOOKAHEAD_ONLY', '0'))
HARD_BROWSER_CAP = 96  # per segment ledger; the controller's live soft cap is lower


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(value, f, indent=1); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def seed_context(o):
    ns, sid = o['namespace'], o['opportunity_id']
    return json.dumps(dict(candidate=[ns, sid, 'candidate'], discovery_seed=o['discovery_seed'], namespace=ns,
                           prefix=[ns, sid, 'prefix'], state=sid, suffix=[ns, sid, 'suffix']),
                      sort_keys=True, separators=(',', ':'))


def state_metadata(o):
    return dict(candidate_seed_namespace=o['candidate_seed_namespace'], continuation_seed_namespace=o['continuation_seed_namespace'],
                decision_position=o['decision_position'], depth_band=o['depth_band'], discovery_seed=o['discovery_seed'],
                origin_slot_id=o['opportunity_id'], prefix_seed_namespace=o['prefix_seed_namespace'],
                seen_validation_requires_accepted_train_state=o['split'] == 'validation_seen_task',
                slot_id=o['opportunity_id'], split=o['split'], task_group=o['task_group'], seed_pass=o['seed_pass'])


def window_child_id(opportunity_id, depth):
    """late-k3: state id of the anchor captured at prefix depth `depth` of one discovery trajectory."""
    return hashlib.sha256(json.dumps([opportunity_id, 'window', int(depth)]).encode()).hexdigest()[:32]


def window_children(master, o):
    """late-k3: one child state per window depth; children share the parent's seed context (one discovery episode)."""
    return [dict(id=window_child_id(o['opportunity_id'], d), depth=int(d), decision_position=int(d) + 1)
            for d in master.get('anchor_windows') or []]


def segment_bounds(master, index):
    """[start, end) opportunity indices of a segment. Each appended registry starts a
    fresh segment, so segments created before an extension keep their exact contents."""
    n, total = master['segment_states'], len(master['opportunities'])
    starts = [0] + [r['appended_from_index'] for r in master.get('extra_registries', [])] + [total]
    first = 0
    for lo, hi in zip(starts, starts[1:]):
        count = -(-(hi - lo) // n)
        if index < first + count:
            start = lo + (index - first)*n
            return start, min(start + n, hi)
        first += count
    return total, total


def segment_index(master, position):
    index = 0
    while True:
        lo, hi = segment_bounds(master, index)
        if lo >= hi:
            raise IndexError(position)
        if position < hi:
            return index
        index += 1


def segment_states(master, index):
    lo, hi = segment_bounds(master, index)
    return master['opportunities'][lo:hi]


def make_segment(master, index, job, limits_left, deadline_unix):
    """Create (or re-bind to this job) one ledger segment. Returns its root."""
    root = Path(master['root'])/f'seg{index:03d}'
    opps = segment_states(master, index)
    if not opps:
        return None
    plan_path = root/'plan.json'
    if not plan_path.exists():
        science = master['science']
        states, schedule = [], []
        for o in opps:
            sid, ctx, meta = o['opportunity_id'], seed_context(o), state_metadata(o)
            states.append(dict(id=sid, task_id=o['task_id'], depth=o['depth'], decision_position=o['decision_position'],
                               depth_band=o['depth_band'], discovery_seed=o['discovery_seed'], split=o['split'],
                               task_group=o['task_group'], seed_pass=o['seed_pass'], registry_index=o['registry_index'],
                               seed_context=ctx))
            common = dict(category='primary', condition='L01', depth=o['depth'], state=sid, task_id=o['task_id'],
                          seed_context=ctx, state_metadata=meta)
            schedule.append(dict(common, item_id=f'{sid}-discover', mode='discover'))
            # late-k3: with master['anchor_windows'] the opportunity is a discovery-only parent; each window depth is a
            # child state (own id, depth and branch items) sharing the parent's seed context and split.
            children = window_children(master, o)
            parent = states[-1]
            if children:
                parent['window_children'] = [ch['id'] for ch in children]
            for ch in children or [dict(id=sid, depth=o['depth'], decision_position=o['decision_position'])]:
                cmeta = meta
                if ch['id'] != sid:
                    cmeta = dict(meta, decision_position=ch['decision_position'], window_parent_slot_id=sid)
                    child = {k: v for k, v in parent.items() if k != 'window_children'}
                    states.append(dict(child, id=ch['id'], depth=ch['depth'], decision_position=ch['decision_position'],
                                       window_parent=sid))
                ccommon = dict(common, depth=ch['depth'], state=ch['id'], state_metadata=cmeta)
                for c in range(CANDIDATES):
                    for r in range(REPEATS):
                        schedule.append(dict(ccommon, item_id=f"{ch['id']}-c{c}-r{r}", mode='branch', candidate=c, repeat=r))
        wc = json.loads(json.dumps(science['worker_config']))
        wc['tasks_path'] = master['task_file']
        wc['browser_env_config']['path_to_task_file'] = master['task_file']
        wc['browser_manifest']['artifact_directory'] = str(root/'browser-template')
        limits = dict(science['limits'], browser_sessions=int(limits_left['browser_sessions']),
                      browser_sessions_per_condition=int(limits_left['browser_sessions']),
                      canonical_judge_http_attempts=int(limits_left['canonical_judge_http_attempts']),
                      canonical_judge_usd=round(float(limits_left['canonical_judge_usd']), 6),
                      local_sft_generations=int(limits_left['local_sft_generations']),
                      concurrent_browsers=HARD_BROWSER_CAP)
        resources = dict(master['resources'], collectors=HARD_BROWSER_CAP)
        plan = dict(schema_version='fast1k-pipelined-segment-v1', experiment_id='lookahead-fast1k',
                    root=str(root), segment=index, job_master=str(Path(master['root'])/'master.json'),
                    source=science['source'], worker_config=wc, conditions=science['conditions'],
                    candidate_count=CANDIDATES, candidate_draws=CANDIDATES, continuation_repetitions=REPEATS,
                    retain_duplicate_candidates=True, frozen_science=science['frozen_science'],
                    depth_policy=science['depth_policy'], actor_files=science['actor_files'],
                    resources=resources, limits=limits, task_file=master['task_file'],
                    task_file_sha256=master['task_file_sha256'], registry=master['registry'], teacher_calls=0,
                    states=states, schedule=schedule)
        write(plan_path, plan)
    plan = read(plan_path)
    from openwebrl.lookahead.controlled_state import digest
    plan_hash = digest(plan)
    approval_path = root/'approval.json'
    approval = read(approval_path) if approval_path.exists() else dict(
        approved=True, plan_sha256=plan_hash, resources=plan['resources'], limits=plan['limits'], attempts=[],
        user_approval=str(FAST1K/'user-approval.json'))
    if not any(str(a['job_id']) == str(job) for a in approval['attempts']):
        approval['attempts'].append(dict(job_id=str(job), bound_unix=time.time()))
    write(approval_path, approval)
    write(root/'scheduler-attempts'/str(job)/'allocation-validated.json', dict(
        job_id=str(job), plan_sha256=plan_hash, resources=plan['resources'], limits=plan['limits'],
        prior_actual_seconds=0, current_attempt_limit=0, work_deadline_unix=deadline_unix))
    return root


def executed_candidates(anchor):
    """Candidate indices that are executed. p16 (lookahead-only): the first draw of each distinct action, not fillers
    (repeats of an already chosen action). Earlier generations execute every candidate, fillers included."""
    if not LOOKAHEAD_ONLY:
        return list(range(len(anchor['candidates'])))
    return [c for c, v in enumerate(anchor['candidates']) if not v.get('filler')]


def fast_state_class():
    from openwebrl.lookahead.branch_state import BranchState
    from openwebrl.lookahead.branch_worker import sha as wsha, write as wwrite

    class FastState(BranchState):
        """BranchState whose release barrier is per state, so several states can be in flight.

        Identical to BranchState.release except the global active_browsers==40 test,
        which assumed exactly one state per ledger, is replaced by requiring that
        exactly the 40 crossed attempts of this state are live and each owns one
        reserved browser.
        """

        def release(self, state_id, anchor, attempts):
            self.require_approved_allocation()
            ref = json.loads((self.root/'states'/state_id/'anchor-reference.json').read_text())
            if ref['sha256'] != anchor or sha(ref['path']) != anchor:
                raise ValueError('Anchor reference does not match the released anchor')
            planned = executed_candidates(json.loads(Path(ref['path']).read_text()))
            # p16 v2 (2026-10-31): PARTIAL_MIN_CANDIDATES=m releases the candidates whose replay reached the barrier when
            # at least m did (the others are excluded and their workers exit at the barrier); unset = all required
            partial = int(os.environ.get('PARTIAL_MIN_CANDIDATES') or 0)
            if len(set(attempts)) != len(attempts) or (not partial and len(attempts) != len(planned)*self.plan['continuation_repetitions']):
                raise ValueError('Every candidate and repetition must reach the barrier')
            with self.connect() as db:
                for directory in attempts:
                    row = db.execute("SELECT a.*,q.task_id FROM attempts a JOIN queue q USING(item_id) WHERE a.artifact_directory=?", (str(directory),)).fetchone()
                    if row is None or row['status'] != 'active':
                        raise ValueError('Every ready context requires a live active attempt')
                    item = next(v for v in self.plan['schedule'] if v['item_id'] == row['item_id'])
                    if item['state'] != state_id or item['mode'] != 'branch':
                        raise ValueError('Ready context belongs to a different state or mode')
                    live = db.execute("SELECT COUNT(*) AS n FROM reservations WHERE attempt_id=? AND kind='browser_sessions' AND status='reserved'", (row['attempt_id'],)).fetchone()['n']
                    if live != 1:
                        raise ValueError('Every ready attempt requires its one owned live browser')
            identities, proofs = set(), []
            for directory in map(Path, attempts):
                value = json.loads((directory/'ready.json').read_text())
                if (value['anchor_sha256'] != anchor or value['attempt_directory'] != str(directory)
                        or not value['checks'] or not all(c['passed'] for c in value['checks'])):
                    raise ValueError('Invalid reconstruction receipt')
                identities.add((value['candidate'], value['repeat']))
                proofs.append(dict(path=str(directory/'ready.json'), sha256=wsha(directory/'ready.json')))
            executed = sorted({c for c, _ in identities})
            if partial:
                if not ({c for c, _ in identities} <= set(planned) and len(executed) >= partial
                        and identities == {(c, r) for c in executed for r in range(self.plan['continuation_repetitions'])}):
                    raise ValueError('Partial release needs every repetition of at least PARTIAL_MIN_CANDIDATES planned candidates')
            elif identities != {(c, r) for c in planned for r in range(self.plan['continuation_repetitions'])}:
                raise ValueError('Every executed (non-filler) candidate x repetition is required')
            target = self.root/'states'/state_id/'release.json'
            wwrite(target, dict(anchor_sha256=anchor, attempt_directories=attempts, ready_receipts=proofs,
                                released_unix=time.time(), cohort_committed_before_candidate_dispatch=True,
                                barrier=('per_state_partial_executed' if partial else 'per_state_strict_executed' if LOOKAHEAD_ONLY else 'per_state_strict40'),
                                executed_candidates=executed, planned_candidates=planned))
            return wsha(target)

    return FastState


def native_key(anchor, task_group):
    """Task group + visible browser snapshot: the conservative identity used by
    audit_states.py and the 2026-10-11 inventory audit (storage and session removed)."""
    import copy
    snap = copy.deepcopy(anchor['before_observation']['branch_snapshot'])
    snap.pop('storage', None)
    for page in snap.get('pages', []):
        page.pop('session', None)
    return hashlib.sha256(json.dumps([task_group, snap], sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def release_science(science):
    """Point a frozen science block (copied from the phase-2 template plan) at this source tree.

    Only file locations and the derived reward-module hash change; every scientific setting is kept.
    The prompt, tool list and browser-server module must hash exactly as recorded. The canonical
    OM2W reward module of this release differs from the original only by opt-in environment
    switches (unset during collection), so its hash is recomputed; the original is kept alongside.
    """
    s = json.loads(json.dumps(science))
    s['source'] = str(SOURCE)
    wc = s['worker_config']
    env = wc['browser_env_config']
    prompts = SOURCE/'openwebrl/env/prompts'
    for key in ('prompt', 'tool_list'):
        new = prompts/Path(wc[key + '_path']).name
        if sha(new) != wc[key + '_sha256']:
            raise ValueError(f'{new} differs from the frozen {key}')
        wc[key + '_path'] = str(new)
    env['path_to_policy'] = str(prompts/Path(env['path_to_policy']).name)
    env['path_to_tool_list'] = str(prompts/Path(env['path_to_tool_list']).name)
    local = env['local_process']
    server = SOURCE/(SERVER_MODULE.replace('.', '/') + '.py')
    code = server.read_bytes()
    if (local['server_module'] != 'openwebrl.arm_branch_browser' or code.count(SERVER_IMPORT[0]) != 1
            or hashlib.sha256(code.replace(*SERVER_IMPORT)).hexdigest() != local['server_module_sha256']):
        raise ValueError('Browser server module differs from the frozen one')
    local['original_server_module'], local['original_server_module_sha256'] = local['server_module'], local['server_module_sha256']
    local['server_module'], local['server_module_sha256'] = SERVER_MODULE, sha(server)  # checked again at browser launch
    s['original_canonical_reward_sha256'] = wc['canonical_reward_sha256']
    wc['canonical_reward_sha256'] = sha(SOURCE/'openwebrl/eval/reward_online_mind2web.py')
    wc['actor_checkpoint'] = str(checkpoint_path(Path(wc['actor_checkpoint']).name))
    binary = Path(wc['browser_manifest']['binary_path'])
    wc['browser_manifest']['binary_path'] = os.environ.get('ADM_CHROMIUM') or str(
        RUNTIME/'browsers'/binary.parent.parent.name/binary.parent.name/binary.name)  # sha256 still checked by the worker
    return s
