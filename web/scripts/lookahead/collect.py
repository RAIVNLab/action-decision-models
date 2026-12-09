#!/usr/bin/env python3
"""Pipelined lookahead branch collection: several states in flight on one H200.

One collector for every cohort of the ADM lookahead SFT data. A job master selects the generation:

* fast1k masters (job*, jobwg*): one SFT actor server, fixed 5 candidates, 180 s actor timeout;
* recollect masters (rld*, rdf*, rss*, rfs*, ...): a second proposer server (second_proposer_checkpoint,
  or rl_proposer_checkpoint in the earlier diverse generation), oversampled diverse candidates, 360 s.

Ported from the diverse-generation collector (rl_collect.py); the single-server branch and the per-generation
defaults reproduce the fast1k collector (fast_collect.py) and the diverse generation's rl_collect.py.

Per state the science is the frozen pilot protocol: discovery captures an anchor
with 5 fixed candidates; replay reconstructs the anchor with strict
observation/screenshot checks; all 40 (candidate x draw) contexts must be live
and ready simultaneously before release; each then executes its candidate and
continuation and is judged by canonical OM2W o4-mini. The workers are
openwebrl.lookahead.branch_worker. What changes is scheduling only:

* discoveries run ahead concurrently (lookahead) instead of one at a time;
* the first replay (probe) of the next states starts while earlier states'
  continuations are still running, and the 39-way expansion starts as soon as
  enough browser slots are free, without waiting for the previous state's tail;
* each 200-state ledger segment has its own durable ledger and caps.
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast1k_lib import window_child_id, executed_candidates, LOOKAHEAD_ONLY, CANDIDATES, REPEATS, SOURCE, OLD, FAST1K, RECOLLECT, RR_JOBS, RUNTIME, make_segment, native_key, read, segment_bounds, segment_index, sha, write, fast_state_class  # noqa: E402

sys.path.insert(0, str(SOURCE)); sys.path.insert(0, str(SOURCE/'scripts'))
from job_runtime import lease_ports, source_command  # noqa: E402

PY = str(RUNTIME/'venv/bin/python')
FAST1K_JOBS = FAST1K/'jobs'
from openwebrl.lookahead.branch_contracts import validate_new_anchor  # noqa: E402  (same function as the shard controller's fresh_contract)

PARTIAL_MIN = int(os.environ.get('PARTIAL_MIN_CANDIDATES') or 0)  # p16 v2 (2026-10-31): partial release
GROUP = CANDIDATES*REPEATS  # upper bound; labels2 (2026-10-26): a state runs only its distinct candidates (len(st['branch_items']))
DRAIN_SECONDS = 600 if LOOKAHEAD_ONLY else 2400  # stop admission this long before the deadline (2400 s sized for 8 judged draws)
AGGREGATE_JUDGE_USD = float(os.environ.get('ADM_JUDGE_USD_CAP', '2630'))  # pooled judge cap over every job (campaign's final value: $2630)
JUDGE_MARGIN_USD = 8.0        # headroom for in-flight states across jobs


def eligibility(anchor, g, accepted, inflight):
    """Frozen validation_state_eligibility, split into duplicate and role checks.

    Duplicates are checked against accepted and in-flight anchors; the role rules
    use accepted states only. Returns (reject_reason_dict|None, defer:bool).
    """
    dup = validate_new_anchor(anchor, g, accepted + inflight)
    if dup:
        return dup, False
    if g['split'] == 'validation_seen_task':
        if not any(v['task_group'] == g['task_group'] and v['split'] == 'train' for v in accepted):
            # A same-group train state may still be in flight; decide once it resolves.
            pending = any(v['task_group'] == g['task_group'] and v['split'] == 'train' for v in inflight)
            return (None, True) if pending else (dict(reason='no_accepted_training_state_same_task'), False)
        if any(v.get('discovery_seed') == g['discovery_seed'] for v in accepted):
            return dict(reason='reused_discovery_seed'), False
    if g['split'] == 'validation_unseen_task' and any(v['task_group'] == g['task_group'] and v['split'] != 'validation_unseen_task' for v in accepted + inflight):
        return dict(reason='unseen_task_overlaps_training_or_seen'), False
    if g['split'] != 'validation_unseen_task' and any(v['task_group'] == g['task_group'] and v['split'] == 'validation_unseen_task' for v in accepted + inflight):
        return dict(reason='training_or_seen_overlaps_unseen_task'), False
    return None, False


def transient_halt(halt):
    if (halt.get('reason') == 'provider_http_error' and halt.get('provider') == 'om2w_judge' and halt.get('status') == 404
            and 'o4-mini' in Path(halt.get('evidence_path') or '/nonexistent').read_text(errors='ignore') if Path(halt.get('evidence_path') or '/nonexistent').exists() else False):
        return True  # o4-mini retired (2026-10-23): close that segment; the relaunch judges with gpt-5.6-terra
    return halt.get('reason') == 'actor_provider_failure' and halt.get('error_type') == 'TimeoutError'


def second_proposer(master):
    """Checkpoint of the second proposer server: diverse2 key, earlier diverse key, or None (fast1k)."""
    return master.get('second_proposer_checkpoint') or master.get('rl_proposer_checkpoint')


def dedup_globs(master, root):
    """Absolute release.json globs whose states this job must not duplicate.

    diverse2 masters set dedup_glob (relative to the jobs folder); diverse re-panel masters deduplicated
    within rld0*; fast1k masters against the old shards and every fast1k job.
    """
    jobs = str(root.parent)
    if master.get('dedup_glob'):
        globs = master['dedup_glob'] if isinstance(master['dedup_glob'], list) else [master['dedup_glob']]
        return [f'{jobs}/{g}' for g in globs]
    if master.get('rl_proposer_checkpoint'):
        return [f'{jobs}/rld0*/seg*/states/*/release.json']
    return [str(OLD/'shard*/states/*/release.json'), f'{jobs}/job*/seg*/states/*/release.json']


class Collector:
    def __init__(self, job_root, job, deadline):
        self.root, self.job, self.deadline = Path(job_root), str(job), deadline
        self.master = read(self.root/'master.json')
        self.lookahead_only = bool(int(os.environ.get('FAST1K_LOOKAHEAD_ONLY', '0')))
        self.journal = self.root/'scheduler-attempts'/self.job
        self.journal.mkdir(parents=True, exist_ok=True)
        self.knobs_path = self.root/'knobs.json'
        self.FastState = fast_state_class()
        self.segments = {}          # index -> FastState
        self.children = []          # all Popen
        self.handles = []
        self.free_slots = None
        self.states = {}            # sid -> dict
        self.cursor = 0             # next master opportunity index to discover
        self.accepted = []          # fingerprint dicts
        self.prior = []
        self.counts = dict(accepted=0, rejected_discovery=0, rejected_eligibility=0, rejected_probe=0,
                           rejected_expanded=0, deferred=0, window_parents=0, window_anchors=0)
        self.events = (self.root/'events.jsonl').open('a')
        self.last_old_scan = 0
        self.closed_segments = set()

    # ---------- infrastructure ----------
    def log(self, event, **kw):
        self.events.write(json.dumps(dict(t=time.time(), event=event, **kw)) + '\n'); self.events.flush()

    def knobs(self):
        k = dict(browsers=64, max_states_in_flight=3, discovery_concurrency=8, lookahead_discovered=6,
                 reconstruct_seconds=600, stop_admission=False, max_seed_pass=16, max_probes=1)
        try:
            k.update(read(self.knobs_path))
        except Exception:
            pass
        k['browsers'] = min(int(k['browsers']), 96)
        return k

    def spawn(self, argv, name, extra=None):
        h = (self.journal/'logs'/(name + '.log'))
        h.parent.mkdir(parents=True, exist_ok=True)
        h = h.open('a'); self.handles.append(h)
        p = subprocess.Popen(source_command(SOURCE, ['/usr/bin/env', 'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', *argv]),
                             cwd=SOURCE, env=dict(self.env, **(extra or {})), stdout=h, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.children.append(p)
        return p

    def segment_of(self, index):
        seg = segment_index(self.master, index)
        if seg not in self.segments:
            left = self.limits_left()
            root = make_segment(self.master, seg, self.job, left, self.deadline)
            self.segments[seg] = self.FastState(root)
            self.log('segment_bound', segment=seg, root=str(root), limits_left=left)
        return self.segments[seg]

    def spent(self):
        tot = {}
        for seg in sorted(self.root.glob('seg*/state.sqlite3')):
            import sqlite3
            db = sqlite3.connect(seg, timeout=60)  # read-write so a hot journal from a killed writer can roll back
            for k, v in db.execute('SELECT key,value FROM counters'):
                tot[k] = tot.get(k, 0) + v
            db.close()
        return tot

    def global_judge_left(self):
        """Remaining aggregate judge budget across every fast1k job (pooled $250 cap), cached 60 s."""
        if time.time() - getattr(self, '_global_t', 0) > 60:
            import sqlite3
            total = 0.0
            # Every campaign shares the pool: recollect r*, fast1k job*, record-and-replay rr*.
            segs = {p.resolve() for p in (list(self.root.parent.glob('r*/seg*/state.sqlite3')) + list((RECOLLECT/'jobs').glob('r*/seg*/state.sqlite3'))
                                          + list(FAST1K_JOBS.glob('job*/seg*/state.sqlite3')) + list(RR_JOBS.glob('rr*/seg*/state.sqlite3')))}
            for seg in sorted(segs):
                db = sqlite3.connect(seg, timeout=60)
                try:
                    row = db.execute("SELECT value FROM counters WHERE key='canonical_judge_usd'").fetchone()
                except sqlite3.OperationalError:
                    row = None  # another job is creating this segment ledger right now (2026-10-17 rlf07 crash)
                db.close()
                total += row[0] if row else 0.0
            self._global_left, self._global_t = AGGREGATE_JUDGE_USD - total, time.time()
        return self._global_left

    def check_provider_spend_limit(self):
        """Stop the job when the provider rejects judge calls for an account spend limit (2026-10-25: run 9 kept
        running ~1.5 h with every judge call refused). Recent unknown-usage judge calls are inspected via the
        provider error journaled just before each; the reviewed worker transport is untouched."""
        import sqlite3
        recent = []
        for seg in self.segments.values():
            db = sqlite3.connect(f'file:{seg.root}/state.sqlite3?mode=ro', uri=True, timeout=60)
            try:
                recent += [r[0] for r in db.execute("SELECT usage_json FROM reservations WHERE kind='om2w_judge_http_attempts' "
                                                    "AND status='charged_unknown' AND created > ?", (time.time() - 600,))]
            except sqlite3.OperationalError:
                pass
            db.close()
        hits = 0
        for usage in recent[-20:]:
            try:
                ev = Path(json.loads(usage)['evidence_path'])
                text = ev.with_name(f'{int(ev.stem) - 1:08d}.json').read_text()
            except (OSError, ValueError, KeyError, TypeError):
                continue
            hits += 'organization_spend_limit_exceeded' in text or 'insufficient_quota' in text
        if hits >= 3:
            self.log('provider_spend_limit_stop', recent_unknown=len(recent), spend_limit_errors=hits)
            raise RuntimeError('OpenAI organization spend limit reached: judge calls are refused; stopping the job')

    def limits_left(self):
        s, lim = self.spent(), self.master['job_limits']
        if self.lookahead_only:  # late-k3: no judge calls, so segment judge caps are 0 (any reservation fails closed)
            return dict(browser_sessions=lim['browser_sessions'] - s.get('browser_sessions', 0),
                        canonical_judge_http_attempts=0, canonical_judge_usd=0.0,
                        local_sft_generations=lim['local_sft_generations'] - s.get('local_sft_generations', 0))
        return dict(browser_sessions=lim['browser_sessions'] - s.get('browser_sessions', 0),
                    canonical_judge_http_attempts=lim['canonical_judge_http_attempts'] - s.get('om2w_judge_http_attempts', 0),
                    canonical_judge_usd=min(lim['canonical_judge_usd'] - s.get('canonical_judge_usd', 0),
                                            self.global_judge_left() - JUDGE_MARGIN_USD),
                    local_sft_generations=lim['local_sft_generations'] - s.get('local_sft_generations', 0))

    def start_worker(self, sid, item_id):
        st = self.states[sid]
        slot = self.free_slots.pop()
        extra = dict(CUDA_VISIBLE_DEVICES='', OPENWEBRL_ROLLOUT_PORT_BASE=str(self.port_base + 64 + slot*12),
                     ADM_INFERENCE_TIMEOUT_SECS=str(self.inference_timeout))
        if self.rl_url:
            extra['RL_ACTOR_URL'] = self.rl_url
        p = self.spawn([PY, str(HERE/'worker_entrypoint.py'), '--root', str(st['seg'].root), '--item', item_id,
                        '--actor-url', self.actor_url], f"{item_id}", extra)
        st['workers'][item_id] = (p, slot)
        return p

    def reap(self, sid):
        """Return slots of exited workers; return {item_id: returncode} of newly exited."""
        st, done = self.states[sid], {}
        for item_id, (p, slot) in list(st['workers'].items()):
            if p.poll() is not None and slot is not None:
                self.free_slots.append(slot)
                st['workers'][item_id] = (p, None)
                done[item_id] = p.returncode
                if p.returncode != 0:
                    self.close_dead_attempt(st['seg'], item_id)
        return done

    def close_dead_attempt(self, seg, item_id):
        """A worker that exited without finishing (e.g. its env server never became healthy, so browser
        closure could not be verified) leaves its attempt 'active' and holds a collector-cap slot forever;
        2026-10-16 rle00 on g013 leaked 75 such attempts until every claim failed. Its process is gone, so
        close only that attempt the way mark_interrupted_after_teardown closes all of them on resume."""
        import sqlite3
        db = sqlite3.connect(seg.root/'state.sqlite3', timeout=60); db.row_factory = sqlite3.Row
        try:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("SELECT attempt_id FROM attempts WHERE item_id=? AND status='active'", (item_id,)).fetchall()
            for r in rows:
                aid = r['attempt_id']
                n = db.execute("SELECT COUNT(*) AS n FROM reservations WHERE attempt_id=? AND kind='browser_sessions' AND status='reserved'", (aid,)).fetchone()['n']
                db.execute("UPDATE counters SET value=value-? WHERE key='active_browsers'", (n,))
                db.execute("UPDATE reservations SET status='closed_by_owner',usage_json=? WHERE attempt_id=? AND kind='browser_sessions' AND status='reserved'",
                           (json.dumps({'closed': True, 'owner_verified': True, 'worker_exited': True}), aid))
                db.execute("UPDATE attempts SET status='interrupted',ended=? WHERE attempt_id=?", (time.time(), aid))
                db.execute("UPDATE queue SET status='interrupted' WHERE item_id=?", (item_id,))
            db.commit()
            if rows:
                self.log('dead_attempt_closed', item=item_id, attempts=[r['attempt_id'] for r in rows])
        finally:
            db.close()

    def busy(self):
        return sum(1 for st in self.states.values() for p, slot in st['workers'].values() if slot is not None)

    def item_result(self, seg, item_id):
        row, attempts = seg.item(item_id)
        if row['status'] != 'finished' or not attempts or attempts[-1]['status'] != 'finished':
            return None
        out = json.loads(attempts[-1]['result_json'])
        if sha(out['result_path']) != out['result_sha256']:
            raise ValueError('Durable result changed: ' + item_id)
        return out

    # ---------- prior / cross-ledger fingerprints ----------
    def load_prior(self):
        self.prior = [dict(state=v['state_id'], split=v['split'], task_group=v['task_group'], discovery_seed=v.get('discovery_seed'),
                           pre_action_input_sha256=v['pre_action_fingerprint'], native=v.get('native_key'))
                      for v in read(self.master['prior_inputs'])['states']]   # native_key: cross-cohort prior file (run 5, 2026-10-19)

    def scan_old_and_siblings(self):
        """Fingerprints of every released state in old shards and sibling fast1k jobs (read-only)."""
        out, seen = [], {v['state'] for v in self.prior}
        # RL-actor cohort: duplicates are checked only within this cohort (the same states exist with SFT panels).
        roots = [Path(p) for pattern in dedup_globs(self.master, self.root) for p in glob.glob(pattern)]
        for rel in roots:
            sd = rel.parent
            if sd.name in seen or sd.name in self.states:
                continue
            try:
                ref = read(sd/'anchor-reference.json'); anchor = read(ref['path'])
                md = anchor.get('state_metadata') or {}
                out.append(dict(state=sd.name, split=md.get('split', 'train'), task_group=md.get('task_group'),
                                discovery_seed=md.get('discovery_seed'), pre_action_input_sha256=anchor['pre_action_input_sha256'],
                                native=native_key(anchor, md.get('task_group'))))
            except Exception as exc:
                self.log('scan_skip', path=str(sd), error=type(exc).__name__)
        self.external = out
        self.last_old_scan = time.time()

    def previous(self):
        return self.prior + self.external + self.accepted

    # ---------- per-state machine ----------
    def reject(self, sid, stage, kind, **kw):
        st = self.states[sid]
        write(st['dir']/'reject.json', dict(stage=stage, **kw))
        st['phase'] = 'closing'; st['outcome'] = kind
        self.counts[kind] += 1
        self.log('reject', state=sid, stage=stage, **kw)

    def admit_discovery(self, k):
        if self.cursor >= len(self.master['opportunities']):
            return False
        o = self.master['opportunities'][self.cursor]
        if o['seed_pass'] > int(k.get('max_seed_pass', 16)):
            return False
        seg = self.segment_of(self.cursor)
        n = self.master['segment_states']
        if self.cursor // n in self.closed_segments:
            self.cursor = (self.cursor // n + 1) * n
            return True
        cap = None if self.lookahead_only else seg.plan['limits'].get('canonical_judge_usd')
        used = (seg.snapshot().get('counters') or {}).get('canonical_judge_usd', 0) if cap is not None else 0
        if cap is not None and cap - used < 1.0:
            # This segment's frozen judge cap is spent; continue in the next segment (fresh cap).
            n = self.master['segment_states']
            self.log('segment_budget_skip', segment=self.cursor // n, from_cursor=self.cursor)
            self.cursor = (self.cursor // n + 1) * n
            return True
        if not self.in_segment(seg, o['opportunity_id']):
            # The segment's frozen plan predates the master extension; this slot has no ledger row.
            self.cursor += 1; self.log('skipped_outside_segment', opportunity=o['opportunity_id'])
            return True
        g = next(v for v in seg.plan['states'] if v['id'] == o['opportunity_id'])
        sid = g['id']
        row, _ = seg.item(f'{sid}-discover')
        if row['status'] != 'pending':
            # Already tried by an earlier controller (e.g. after skipping a budget-spent segment
            # on resume): move on rather than stopping the job.
            self.cursor += 1; self.log('skipped_already_tried', state=sid, status=row['status'])
            return True
        sd = seg.root/'states'/sid; sd.mkdir(parents=True, exist_ok=True)
        self.states[sid] = dict(sid=sid, g=g, seg=seg, dir=sd, phase='discovering', workers={}, t0=time.time(),
                                index=self.cursor)
        self.cursor += 1
        self.start_worker(sid, f'{sid}-discover')
        return True

    def step_state(self, sid, k):
        st = self.states[sid]; seg = st['seg']; g = st['g']
        done = self.reap(sid)
        ph = st['phase']
        if ph == 'discovering':
            if not done:
                return
            res = self.item_result(seg, f'{sid}-discover')
            if res is None or not res.get('captured'):
                self.reject(sid, 'discovery', 'rejected_discovery', reason=(res or {}).get('reason', 'worker_failed'),
                            **({'anchor_rejections': res.get('anchor_rejections'), 'actor_decisions': res.get('actor_decisions')}
                               if res and g.get('window_children') else {}))
                return
            if g.get('window_children'):
                self.spawn_window_children(sid, res)
                return
            anchor_path = Path(res['result_path']).parent/'anchor.json'
            st['anchor_path'], st['anchor'] = anchor_path, read(anchor_path)
            st['fp'] = dict(state=sid, split=g['split'], task_group=g['task_group'], discovery_seed=g['discovery_seed'],
                            pre_action_input_sha256=st['anchor']['pre_action_input_sha256'],
                            native=native_key(st['anchor'], g['task_group']))
            st['phase'] = 'discovered'
        if st['phase'] == 'discovered':
            ahead = [v['fp'] for x, v in self.states.items() if x != sid and v.get('fp') and v['index'] < st['index']
                     and v['phase'] in ('ready_to_probe', 'probing', 'probe_ready', 'expanding', 'released')]
            same = next((v for v in self.previous() + ahead if v.get('native') == st['fp']['native']), None)
            if same is not None:
                self.reject(sid, 'state_eligibility', 'rejected_eligibility', reason='duplicate_native_state',
                            original_state=same['state'])
                return
            inflight = [v['fp'] for x, v in self.states.items() if x != sid and v.get('fp') and v['phase'] in ('probing', 'expanding', 'released')]
            why, defer = eligibility(st['anchor'], g, self.previous(), inflight)
            if defer:
                if not st.get('deferred'):
                    st['deferred'] = True; self.counts['deferred'] += 1
                return
            if why:
                self.reject(sid, 'state_eligibility', 'rejected_eligibility', **why)
                return
            st['phase'] = 'ready_to_probe'
            return
        if ph == 'probing':
            first = f'{sid}-c0-r0'
            if first in done:
                self.reject(sid, 'reconstruction', 'rejected_probe', expanded=False,
                            reason='A reconstruction failed or timed out before simultaneous40-ready release')
                return
            _, attempts = seg.item(first)
            if attempts and (Path(attempts[-1]['artifact_directory'])/'ready.json').exists():
                st['phase'] = 'probe_ready'; st['probe_ready_t'] = time.time()
                self.log('probe_ready', state=sid, seconds=time.time() - st['probe_t'])
            elif time.time() - st['probe_t'] > k['reconstruct_seconds']:
                self.reject(sid, 'reconstruction', 'rejected_probe', expanded=False, reason='probe timeout')
            return
        if ph == 'probe_ready':
            if done:
                self.reject(sid, 'reconstruction', 'rejected_probe', expanded=False, reason='probe exited at barrier')
            elif time.time() - st['probe_ready_t'] > 240:
                # The worker's own barrier gives up 600s after ready; leave margin for expansion.
                self.reject(sid, 'reconstruction', 'rejected_probe', expanded=False, reason='no slots before probe barrier timeout')
            return
        if ph == 'expanding' and PARTIAL_MIN:
            # p16 v2 (2026-10-31): wait until every candidate is ready or has exited (or the deadline), then release the
            # ready ones if at least PARTIAL_MIN candidates replayed; workers left out exit at the barrier
            ready, pending = [], False
            for item_id in st['branch_items']:
                _, attempts = seg.item(item_id)
                w = st['workers'].get(item_id)
                alive = w is not None and w[0].poll() is None
                d = attempts[-1]['artifact_directory'] if attempts else None
                if alive and d and (Path(d)/'ready.json').exists():
                    ready.append(d)
                elif alive:
                    pending = True
            if pending and time.time() <= st['expand_deadline']:
                return
            if len(ready) >= PARTIAL_MIN:
                seg.release(sid, sha(st['anchor_path']), ready)
                st['phase'] = 'released'; st['release_t'] = time.time()
                self.log('released', state=sid, reconstruct_seconds=time.time() - st['expand_t'], ready=len(ready),
                         planned=len(st['branch_items']))
            else:
                self.reject(sid, 'reconstruction', 'rejected_expanded', expanded=True, ready=len(ready),
                            reason=f'fewer than {PARTIAL_MIN} candidates reached the barrier')
            return
        if ph == 'expanding':
            if done or time.time() > st['expand_deadline']:
                self.reject(sid, 'reconstruction', 'rejected_expanded', expanded=True,
                            reason='A reconstruction failed or timed out before simultaneous40-ready release')
                return
            dirs = []
            for item_id in st['branch_items']:
                _, attempts = seg.item(item_id)
                if not attempts:
                    return
                dirs.append(attempts[-1]['artifact_directory'])
            branch = [st['workers'][i][0] for i in st['branch_items'] if i in st['workers']]
            n = len(st['branch_items'])
            if (len(branch) == n and all(p.poll() is None for p in branch)
                    and all((Path(d)/'ready.json').exists() for d in dirs) and len(set(dirs)) == n):
                seg.release(sid, sha(st['anchor_path']), dirs)
                st['phase'] = 'released'; st['release_t'] = time.time()
                self.log('released', state=sid, reconstruct_seconds=time.time() - st['expand_t'])
            return
        if ph == 'released':
            if any(slot is not None for _, slot in st['workers'].values()):
                return
            for item_id in st['branch_items']:
                if self.item_result(seg, item_id) is None:
                    self.log('released_item_unfinished', state=sid, item=item_id)
            self.accepted.append(st['fp'])
            write(self.root/'accepted.json', dict(states=[v['state'] for v in self.accepted], updated=time.time()))
            st['phase'] = 'done'; st['outcome'] = 'accepted'; self.counts['accepted'] += 1
            self.log('accepted', state=sid, total_seconds=time.time() - st['t0'], continuation_seconds=time.time() - st['release_t'])
            return
        if ph == 'closing':
            if not any(slot is not None for _, slot in st['workers'].values()):
                st['phase'] = 'done'

    def spawn_window_children(self, sid, res):
        """late-k3: one discovery trajectory -> one 'discovered' child state per captured window anchor."""
        st = self.states[sid]; seg = st['seg']
        by_id = {v['id']: v for v in seg.plan['states']}
        made = []
        for k, a in enumerate(sorted(res.get('anchors') or [], key=lambda a: a['depth'])):
            cid = window_child_id(sid, a['depth'])
            g = by_id[cid]
            anchor_path = Path(a['path'])
            if sha(anchor_path) != a['sha256']:
                raise ValueError('Window anchor changed: ' + str(anchor_path))
            anchor = read(anchor_path)
            cd = seg.root/'states'/cid; cd.mkdir(parents=True, exist_ok=True)
            self.states[cid] = dict(sid=cid, g=g, seg=seg, dir=cd, phase='discovered', workers={}, t0=time.time(),
                                    index=st['index'] + (k + 1)/100, anchor_path=anchor_path, anchor=anchor, parent=sid,
                                    fp=dict(state=cid, split=g['split'], task_group=g['task_group'], discovery_seed=g['discovery_seed'],
                                            pre_action_input_sha256=anchor['pre_action_input_sha256'],
                                            native=native_key(anchor, g['task_group'])))
            made.append(dict(state=cid, depth=a['depth'], decision_position=a['decision_position']))
        write(st['dir']/'windows.json', dict(parent=sid, children=made, anchor_rejections=res.get('anchor_rejections'),
                                             actor_decisions=res.get('actor_decisions'),
                                             browser_terminal_reason=res.get('browser_terminal_reason'),
                                             policy_boundary_reason=res.get('policy_boundary_reason')))
        self.counts['window_parents'] += 1; self.counts['window_anchors'] += len(made)
        self.log('window_children', parent=sid, children=made, rejections=res.get('anchor_rejections'))
        st['phase'] = 'done'; st['outcome'] = 'window_parent'

    def start_probe(self, sid):
        st = self.states[sid]
        ref = st['dir']/'anchor-reference.json'
        write(ref, dict(path=str(st['anchor_path']), sha256=sha(st['anchor_path'])))
        # labels2: filler candidates (repeats of an already chosen action) are never executed
        st['branch_items'] = [f'{sid}-c{c}-r{r}' for c in executed_candidates(st['anchor']) for r in range(REPEATS)]
        self.start_worker(sid, st['branch_items'][0])
        st['phase'] = 'probing'; st['probe_t'] = time.time()

    def expand(self, sid):
        st = self.states[sid]
        for item_id in st['branch_items'][1:]:
            self.start_worker(sid, item_id)
        # The probe's own barrier wait ends 600s after it became ready.
        st['phase'] = 'expanding'; st['expand_t'] = time.time(); st['expand_deadline'] = st['probe_ready_t'] + 570

    # ---------- scheduling ----------
    def schedule(self, k):
        cap = k['browsers']
        free = lambda: cap - self.busy()
        # 1. Expansions first: oldest probe_ready state gets the 39 slots.
        for sid in sorted((s for s, v in self.states.items() if v['phase'] == 'probe_ready'), key=lambda s: self.states[s]['probe_ready_t']):
            need = len(self.states[sid]['branch_items']) - 1
            if free() >= need and len(self.free_slots) >= need:
                self.expand(sid)
            else:
                break
        if k['stop_admission'] or time.time() > self.deadline - DRAIN_SECONDS:
            return
        # Slots committed to probes that will need 39 more.
        waiting = sum(1 for v in self.states.values() if v['phase'] in ('probing', 'probe_ready'))
        groups = sum(1 for v in self.states.values() if v['phase'] in ('probing', 'probe_ready', 'expanding', 'released'))
        # 2. Probes: keep up to two probes running/waiting so one is usually ready when slots free.
        for sid in sorted((s for s, v in self.states.items() if v['phase'] == 'ready_to_probe'), key=lambda s: self.states[s]['index']):
            if waiting >= int(k.get('max_probes', 1)) or groups >= k['max_states_in_flight'] or free() < GROUP:
                break
            self.start_probe(sid); waiting += 1; groups += 1
        # 3. Discoveries: keep a lookahead of discovered/discovering states.
        ahead = sum(1 for v in self.states.values() if v['phase'] in ('discovering', 'discovered', 'ready_to_probe'))
        disc = sum(1 for v in self.states.values() if v['phase'] == 'discovering')
        reserve = sum(len(v['branch_items']) - 1 for v in self.states.values() if v['phase'] in ('probing', 'probe_ready'))
        while (ahead < k['lookahead_discovered'] and disc < k['discovery_concurrency']
               and free() - reserve > 1 and self.limits_ok()):
            if not self.admit_discovery(k):
                break
            ahead += 1; disc += 1

    def resume(self):
        """Close out a previous controller's interrupted attempts and skip tried opportunities."""
        n = self.master['segment_states']
        existing = sorted(int(p.parent.name[3:]) for p in self.root.glob('seg*/plan.json'))
        for index in existing:
            seg = self.segment_of(segment_bounds(self.master, index)[0])
            previous = [str(a['job_id']) for a in read(seg.root/'approval.json')['attempts'] if str(a['job_id']) != self.job]
            for job in previous:
                state = subprocess.run(['sacct', '-X', '-n', '-j', job, '-o', 'State'], capture_output=True, text=True).stdout.split()
                if not state or state[0] in ('RUNNING', 'PENDING', 'COMPLETING', 'CONFIGURING', 'SUSPENDED'):
                    raise RuntimeError(f'Previous controller job {job} may still own {seg.root}: {state}')
            seg.mark_interrupted_after_teardown(teardown_verified=True,
                                                reason=f'previous controller jobs {previous} ended (Slurm job cgroups gone)')
            self.log('resume_closeout', segment=index, previous_jobs=previous)
        while self.cursor < len(self.master['opportunities']):
            seg = self.segment_of(self.cursor)
            oid = self.master['opportunities'][self.cursor]['opportunity_id']
            if self.in_segment(seg, oid) and seg.item(oid + '-discover')[0]['status'] == 'pending':
                break
            self.cursor += 1
        self.log('resume_cursor', cursor=self.cursor)

    @staticmethod
    def in_segment(seg, opportunity_id):
        ids = getattr(seg, '_fast1k_ids', None)
        if ids is None:
            ids = seg._fast1k_ids = {v['id'] for v in seg.plan['states']}
        return opportunity_id in ids

    def limits_ok(self):
        left = self.limits_left()
        ok = ((self.lookahead_only or (left['canonical_judge_usd'] > 1.0 and left['canonical_judge_http_attempts'] > 200))
              and left['browser_sessions'] > 200 and left['local_sft_generations'] > 10000)
        if not ok and not getattr(self, '_limit_logged', False):
            self._limit_logged = True; self.log('budget_stop', left=left)
        return ok

    def status(self, stage):
        phases = {}
        for v in self.states.values():
            phases[v['phase']] = phases.get(v['phase'], 0) + 1
        write(self.root/'current.json', dict(stage=stage, job_id=self.job, updated_unix=time.time(), counts=self.counts,
                                            considered=self.cursor, phases=phases, busy_browsers=self.busy(),
                                            knobs=self.knobs(), limits_left=self.limits_left(),
                                            deadline_unix=self.deadline))

    def run(self):
        env = dict(os.environ)
        from dotenv import dotenv_values
        for key, value in dotenv_values(os.environ.get('ADM_DOTENV') or str(SOURCE/'.env')).items():
            if value and key.startswith(('OPENAI_', 'JUDGE_')):
                env.setdefault(key, value)
        if not (env.get('JUDGE_API_KEY') or env.get('OPENAI_API_KEY')):
            raise ValueError('Missing canonical judge credential')
        hub = str(RUNTIME/'hf-cache/hub')
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_CACHE=hub, HUGGINGFACE_HUB_CACHE=hub,
                   TRANSFORMERS_CACHE=hub, WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
        self.env = env
        self.lease, self.port_base = lease_ports(self.job, bases=range(10000, 31400, 1408), size=1400)  # below the 32768+ ephemeral range
        self.free_slots = list(range(96))[::-1]
        # Actor: same frozen checkpoint and server arguments as the pilot, TP1.
        actor_root = self.root/'actor'
        write(actor_root/'plan.json', dict(resources=self.master['resources']))
        (actor_root/'scheduler-attempts'/self.job).mkdir(parents=True, exist_ok=True)
        ckpt = self.master['science']['worker_config']['actor_checkpoint']
        # fast1k: one server at .65. Two servers: SGLang sizes its pool from free memory, so the second starts
        # only after the first holds its .40; .85 of the total then leaves it roughly the remaining memory.
        self.rl_ckpt = second_proposer(self.master)
        self.rl_url = None
        self.inference_timeout = int(self.master.get('inference_timeout_secs') or (360 if self.rl_ckpt else 180))
        self.actor_url = f'http://127.0.0.1:{self.port_base}'
        self.actor = self.spawn([PY, str(HERE/'actor_entrypoint.py'), '--skip-server-warmup', '--model-path', ckpt,
                                 '--host', '127.0.0.1', '--port', str(self.port_base), '--dtype', 'bfloat16', '--tp', '1',
                                 '--mem-fraction-static', '.40' if self.rl_ckpt else '.65', '--context-length', '32768',
                                 '--max-running-requests', '48', '--chunked-prefill-size', '4096', '--disable-cuda-graph'], 'actor',
                                dict(FAST1K_JOB_ROOT=str(actor_root), ADM_ACTOR_REPLICA='0'))
        self.spawn(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw', '--format=csv', '-l', '30'], 'gpu')
        self.spawn(['bash', '-c', 'while true; do echo "$(date +%s) $(cat /proc/loadavg) $(free -g | awk \'/Mem/{print $3}\')"; sleep 30; done'], 'load')
        t = time.time()
        while True:
            self.status('model_startup')
            if self.actor.poll() is not None:
                raise RuntimeError('Actor server exited during startup')
            try:
                with urllib.request.urlopen(self.actor_url + '/get_model_info', timeout=2) as r:
                    card = json.load(r)
                if card.get('model_path') != ckpt:
                    raise ValueError('Wrong actor model')
                break
            except OSError:
                pass
            if time.time() - t > 900:
                raise TimeoutError('Actor startup failed')
            time.sleep(3)
        self.rl_actor = None
        if self.rl_ckpt:
            # A second server with another checkpoint proposes half of the candidate draws.
            rl_root = self.root/'actor-rl'
            write(rl_root/'plan.json', dict(resources=self.master['resources']))
            (rl_root/'scheduler-attempts'/self.job).mkdir(parents=True, exist_ok=True)
            self.rl_url = f'http://127.0.0.1:{self.port_base + 1}'
            self.rl_actor = self.spawn([PY, str(HERE/'actor_entrypoint.py'), '--skip-server-warmup', '--model-path', self.rl_ckpt,
                                     '--host', '127.0.0.1', '--port', str(self.port_base + 1), '--dtype', 'bfloat16', '--tp', '1',
                                     '--mem-fraction-static', '.85', '--context-length', '32768', '--max-running-requests', '48',
                                     '--chunked-prefill-size', '4096', '--disable-cuda-graph'], 'actor-rl',
                                    dict(FAST1K_JOB_ROOT=str(rl_root), ADM_ACTOR_REPLICA='0'))  # own root and plan, so replica 0 of 1
            while True:
                self.status('model_startup')
                if self.rl_actor.poll() is not None or self.actor.poll() is not None:
                    raise RuntimeError('Actor server exited during startup')
                try:
                    with urllib.request.urlopen(self.rl_url + '/get_model_info', timeout=2) as r:
                        rl_card = json.load(r)
                    if rl_card.get('model_path') != self.rl_ckpt:
                        raise ValueError('Wrong RL proposer model')
                    break
                except OSError:
                    pass
                if time.time() - t > 1500:
                    raise TimeoutError('RL proposer startup failed')
                time.sleep(3)
            write(self.journal/'rl-actor-identity.json', rl_card)
        write(self.journal/'actor-identity.json', card)
        self.log('actor_ready', seconds=time.time() - t)
        self.load_prior(); self.resume(); self.scan_old_and_siblings()
        last_status = 0
        while True:
            k = self.knobs()
            if self.actor.poll() is not None or (self.rl_actor is not None and self.rl_actor.poll() is not None):
                raise RuntimeError('Actor server failed')
            if time.time() - self.last_old_scan > 600:
                self.scan_old_and_siblings()
            if time.time() - getattr(self, '_spend_check_t', 0) > 120:
                self._spend_check_t = time.time(); self.check_provider_spend_limit()
            for index, seg in list(self.segments.items()):
                halt = seg.snapshot()['halt']
                if halt and index not in self.closed_segments:
                    if not transient_halt(halt):
                        raise RuntimeError(f'Ledger halt in {seg.root}: {halt}')
                    # A model call timed out (e.g. the 2026-10-13 cluster-wide file-system stall). The halt
                    # record is preserved; this segment takes no new work and collection moves on.
                    self.closed_segments.add(index)
                    self.log('segment_halted_closed', segment=index, halt=halt)
            for sid in list(self.states):
                if self.states[sid]['phase'] != 'done':
                    self.step_state(sid, k)
            self.schedule(k)
            if k['stop_admission']:
                # Draining: states not yet replayed would wait forever; drop them (their
                # discovery stays recorded and a restarted controller skips them).
                for sid, v in self.states.items():
                    if v['phase'] in ('discovered', 'ready_to_probe'):
                        v['phase'] = 'done'; self.log('dropped_on_drain', state=sid)
            for sid in [s for s, v in self.states.items() if v['phase'] == 'done']:
                del self.states[sid]
            if time.time() - last_status > 10:
                self.status('collecting'); last_status = time.time()
            if not self.states and (self.cursor >= len(self.master['opportunities']) or k['stop_admission']
                                    or time.time() > self.deadline - DRAIN_SECONDS or not self.limits_ok()):
                self.status('finished'); self.log('finished', counts=self.counts)
                return
            if time.time() > self.deadline:
                raise TimeoutError('Work deadline reached with states in flight')
            time.sleep(1)

    def teardown(self):
        for p in self.children:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        t = time.time()
        while time.time() - t < 30 and any(p.poll() is None for p in self.children):
            time.sleep(1)
        for p in self.children:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job-root', required=True)
    a = ap.parse_args()
    job = os.environ['SLURM_JOB_ID']
    if f'/job_{job}/' not in Path('/proc/self/cgroup').read_text():
        raise ValueError('Run inside the Slurm allocation')
    end = subprocess.run(['squeue', '-h', '-j', job, '-o', '%e'], capture_output=True, text=True, check=True).stdout.strip()
    from datetime import datetime
    deadline = datetime.fromisoformat(end).timestamp() - 300
    c = Collector(a.job_root, job, deadline)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    try:
        c.run()
    except BaseException as exc:
        c.log('controller_exit', error=f'{type(exc).__name__}: {exc}')
        c.status('failed')
        raise
    finally:
        c.teardown()


if __name__ == '__main__':
    main()
