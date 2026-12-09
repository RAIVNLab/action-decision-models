"""Fresh fixed-SFT prefixes, outcome-blind replay barriers and continuations.

One process owns one episode. All network work needs a registered allocation
and the shared all-attempt ledger; importing this module starts no work.
"""
from __future__ import annotations
import argparse
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from urllib.parse import urlparse

# Actor-call timeout: 360 s for the recollect cohorts (two co-located proposer servers);
# the fast1k cohorts ran with 180 s. The collector sets ADM_INFERENCE_TIMEOUT_SECS per job;
# set before controlled_worker is imported, which reads the same value.
os.environ.setdefault('ADM_INFERENCE_TIMEOUT_SECS', '360')
INFERENCE_TIMEOUT_SECS = int(os.environ['ADM_INFERENCE_TIMEOUT_SECS'])

from openwebrl.lookahead.branch_protocol import (
    SAMPLING, choose_distinct, fixed_candidates, compare_observations, observation_evidence, seed,
)
from openwebrl.lookahead.controlled_eval import (
    ScopedBudget, HTTPTransports, generation_bindings, normalized_task,
)
from openwebrl.lookahead.controlled_worker import (
    AttemptJournal, ControlledSFTPolicy, ControlledClient, CanonicalOM2WReward,
    judge_terminal, validate_actor_environment_config,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers treat existence as readiness. Publish only complete, fsynced JSON;
    # link preserves exclusive creation without overwriting earlier receipts.
    staged = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.staged')
    with staged.open('x') as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.link(staged, path)
    # Keep the staged inode as a private write receipt; it shares the data blocks.
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def save_observation(journal, observation, name):
    result = deepcopy(observation)
    result['screenshot'] = journal.blob(name + '.png', result['screenshot'])
    return result


def load_image(observation):
    receipt = observation['screenshot']
    raw = Path(receipt['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt['sha256']:
        raise ValueError('Preserved screenshot changed')
    return raw


class Captured(RuntimeError):
    pass


class ReplayRejected(RuntimeError):
    pass


class BranchPolicy(ControlledSFTPolicy):
    def __init__(self, *, mode, directory, anchor=None, candidate=None, repeat=None,
                 state_directory=None, anchor_depth=None, candidate_count=3, candidate_draws=9,
                 retain_duplicate_candidates=False, seed_context=None, state_metadata=None, **kwargs):
        super().__init__('L01', **kwargs)
        self.mode, self.directory = mode, Path(directory)
        self.seed_context = seed_context if seed_context is not None else self.task_id
        self.state_metadata = state_metadata or {}
        self.pre_action_input_sha256 = None
        if not 1 <= candidate_count <= candidate_draws:
            raise ValueError('Invalid candidate panel dimensions')
        self.candidate_count, self.candidate_draws = candidate_count, candidate_draws
        self.retain_duplicate_candidates = retain_duplicate_candidates
        if retain_duplicate_candidates and candidate_count != candidate_draws:
            raise ValueError('Fixed candidate panel cannot resample or filter proposals')
        self.anchor, self.candidate, self.repeat = anchor, candidate, repeat
        self.state_directory = Path(state_directory) if state_directory else None
        self.depth = anchor['depth'] if anchor else anchor_depth
        self.prefix, self.captured, self.released = [], False, False
        self.rejected, self.awaiting_candidate = None, False
        self.replay_checks = []
        self.anchor_budget_receipt = None
        # rl-actor re-collection: replay an existing state's saved prefix, then let this actor propose.
        source = os.environ.get('SOURCE_ANCHOR')
        self.source_anchor = json.loads(Path(source).read_text()) if (source and mode == 'discover') else None
        # late-k3 (2026-10-29). ANCHOR_WINDOWS: comma-separated prefix depths; one discovery episode captures an anchor
        # (with its own candidate panel) at every listed depth it reaches and keeps playing its own trajectory.
        windows = os.environ.get('ANCHOR_WINDOWS')
        self.windows = sorted({int(x) for x in windows.split(',')}) if (windows and mode == 'discover') else None
        if self.windows:
            self.depth = self.windows[-1]
        self.anchors, self.anchor_rejections = [], []

    def is_anchor_turn(self, turn):
        return turn in self.windows if self.windows else turn == self.depth

    def _select_panel(self, candidates, evidence):
        try:
            if os.environ.get('DIVERSE_DRAWS'):
                from openwebrl.lookahead.branch_protocol import diverse_candidates
                candidates, self.candidate_selection = diverse_candidates(candidates, self.candidate_count, evidence)
                for c in candidates:
                    c['proposer'] = self.proposers[c['draw']]
                self.candidate_selection['proposers'] = dict(sft=self.proposers.count('sft'), rl=self.proposers.count('rl'))
                need = int(os.environ.get('DIVERSE_MIN_DISTINCT') or 0)
                if need and self.candidate_selection['distinct'] < need:  # skip near-duplicate panels before any continuation
                    self.rejected = 'Too few distinct actions'
                    self.journal('candidate_panel_rejected', dict(reason=self.rejected, selection=self.candidate_selection))
                    raise ReplayRejected(self.rejected)
            else:
                choose = fixed_candidates if self.retain_duplicate_candidates else choose_distinct
                candidates = choose(candidates, self.candidate_count)
        except ValueError as exc:
            self.rejected = 'Malformed fixed candidate panel' if self.retain_duplicate_candidates else 'Insufficient distinct parseable candidates'
            self.journal('candidate_panel_rejected', dict(reason=str(exc)))
            raise ReplayRejected(self.rejected) from exc
        return candidates

    def _reserve(self, kind, count, **context):
        # Replayed responses never call the actor; do not fabricate generation cost.
        if kind == 'local_sft_generations' and self.mode == 'branch' and self.decisions <= self.depth:
            return None
        if kind == 'local_sft_generations' and self.source_anchor is not None and self.decisions < self.depth:
            return None
        return super()._reserve(kind, count, **context)

    async def _decide(self, **kwargs):
        turn, observation = kwargs['turn'], kwargs['observation']
        evidence = observation_evidence(observation)
        before = save_observation(self.journal, observation, f'before-{turn:03d}')
        if self.is_anchor_turn(turn):
            operations = (observation.get('controlled') or {}).get('action_attempts')
            self.anchor_budget_receipt = dict(candidate_decision=turn+1, prefix_depth=turn,
                prefix_browser_operations=operations,
                remaining_browser_operations=30-operations if type(operations) is int else None,
                remaining_actor_decisions=60-turn,
                prefix_elapsed_seconds=self.clock()-self.started,
                suffix_wall_seconds=1800, outer_task_timeout_seconds=3600)
        if self.source_anchor is not None and turn <= self.depth:
            expected = self.source_anchor['prefix'][turn] if turn < self.depth else self.source_anchor
            try:
                check = compare_observations(expected['evidence'], evidence,
                    load_image(expected['before_observation']), observation['screenshot'])
                self.replay_checks.append(dict(turn=turn, **check))
            except ValueError as exc:
                self.rejected = str(exc)
                self.journal('source_replay_rejected', dict(turn=turn, reason=str(exc)))
                raise ReplayRejected(str(exc)) from exc
        if self.mode == 'branch' and turn <= self.depth:
            expected = self.anchor['prefix'][turn] if turn < self.depth else self.anchor
            try:
                check = compare_observations(expected['evidence'], evidence,
                    load_image(expected['before_observation']), observation['screenshot'])
                self.replay_checks.append(dict(turn=turn, **check))
            except ValueError as exc:
                self.rejected = str(exc)
                self.journal('reconstruction_rejected', dict(turn=turn, reason=str(exc)))
                raise ReplayRejected(str(exc)) from exc
            if turn == self.depth:
                ready = dict(candidate=self.candidate, repeat=self.repeat,
                    attempt_directory=str(self.directory), checks=self.replay_checks,
                    before_observation=before, anchor_sha256=self.anchor['artifact_sha256'],
                    anchor_budget=self.anchor_budget_receipt)
                write(self.directory/'ready.json', ready)
                deadline = time.monotonic() + 600
                while not (self.state_directory/'release.json').exists():
                    if (self.state_directory/'reject.json').exists():
                        self.rejected = 'State group rejected before any candidate dispatch'
                        raise ReplayRejected(self.rejected)
                    if time.monotonic() > deadline:
                        self.rejected = 'Reconstruction barrier timeout'
                        raise ReplayRejected(self.rejected)
                    await asyncio.sleep(.5)
                release = json.loads((self.state_directory/'release.json').read_text())
                if release['anchor_sha256'] != self.anchor['artifact_sha256']:
                    raise ValueError('Barrier released a different anchor')
                if str(self.directory) not in release['attempt_directories']:
                    raise ValueError('Attempt is not in the accepted branch cohort')
                # Every branch gets the same remaining operation and wall-time budget.
                self.started, self.released, self.awaiting_candidate = self.clock(), True, True

        original_infer = kwargs['infer']
        candidates = None

        async def inference(url, text, sampling, images, timeout_secs=None):
            nonlocal candidates
            if self.mode == 'branch' and turn <= self.depth:
                output = (self.anchor['prefix'][turn]['output'] if turn < self.depth
                          else self.anchor['candidates'][self.candidate]['output'])
                self.journal('forced_response', dict(turn=turn, output=output,
                    role='prefix' if turn < self.depth else 'candidate'))
                return tuple(output)
            if self.source_anchor is not None and turn < self.depth:
                output = self.source_anchor['prefix'][turn]['output']
                self.journal('forced_response', dict(turn=turn, output=output, role='source_prefix'))
                return tuple(output)
            if self.mode == 'discover' and self.is_anchor_turn(turn):
                from openwebrl.lookahead.branch_contracts import prompt_input_fingerprint
                self.prompt_input_sha256 = prompt_input_fingerprint(text, images)
                # Fixed proposal count, first distinct parsed bundles. No
                # outcome, teacher or probability-based screening of candidates.
                draws = int(os.environ.get('DIVERSE_DRAWS') or self.candidate_draws)  # diverse re-paneling cohort: oversample
                super(BranchPolicy, self)._reserve('local_sft_generations', draws - 1)
                rl_url = os.environ.get('RL_ACTOR_URL')  # diverse cohort: odd draws come from the RL checkpoint (interleaved, so the in-order selector alternates)
                main_name, second_name = os.environ.get('PROPOSER_NAMES', 'sft,rl').split(',')  # main actor server, second server
                self.proposers = []
                max_draws = int(os.environ.get('DIVERSE_MAX_DRAWS') or draws)  # 2026-10-18: keep sampling rounds until 5 distinct targets

                async def rl_infer(index, params):
                    import httpx
                    from openwebrl import generate_browser as _gen
                    async with httpx.AsyncClient(trust_env=False, timeout=timeout_secs or 360) as client:
                        r = await client.post(rl_url + '/generate', json=dict(text=text, sampling_params=params,
                                              return_logprob=True, image_data=images))
                        r.raise_for_status(); raw = r.json()
                    pairs = raw['meta_info']['output_token_logprobs']
                    tokens, logprobs = [row[1] for row in pairs], [row[0] for row in pairs]
                    return (_gen._ensure_im_end_w_new_line(raw['text'], tokens, logprobs), tokens, logprobs,
                            raw['meta_info'].get('finish_reason', {}).get('type', 'stop'))

                async def proposal(index):
                    params = dict(json.loads(os.environ['CANDIDATE_SAMPLING']) if os.environ.get('CANDIDATE_SAMPLING') else sampling,
                                  sampling_seed=seed(self.seed_context, 'candidate', index) if not self.windows
                                  else seed(self.seed_context, 'candidate', turn, index))  # proposals keep T1.0; late-k3: per window depth
                    if rl_url and index % 2 == 1:
                        output = await rl_infer(index, params)
                    else:
                        output = await original_infer(url, text, params, images, timeout_secs=timeout_secs)
                    self.journal('candidate_draw', dict(index=index, output=output, proposer=self.proposers[index]))
                    return output
                from openwebrl.lookahead.branch_protocol import diverse_candidates as _diverse
                outputs = []
                while True:  # rounds of `draws` proposals (half from each server) until enough distinct targets or max_draws
                    start = len(outputs)
                    if start:
                        super(BranchPolicy, self)._reserve('local_sft_generations', draws)
                    self.proposers += [second_name if (rl_url and i % 2 == 1) else main_name for i in range(start, start + draws)]
                    batch = await asyncio.gather(*(proposal(i) for i in range(start, start + draws)), return_exceptions=True)
                    failures = [x for x in batch if isinstance(x, BaseException)]
                    if failures:
                        raise failures[0]
                    outputs += batch
                    try:
                        distinct = _diverse(outputs, self.candidate_count, evidence)[1]['distinct']
                    except ValueError:
                        distinct = 0
                    # p16 (2026-10-31): DIVERSE_ALL_DRAWS=1 keeps all max_draws proposals (16 panels x 5)
                    if (distinct >= self.candidate_count and not os.environ.get('DIVERSE_ALL_DRAWS')) or len(outputs) >= max_draws:
                        break
                self.journal('proposal_rounds', dict(draws=len(outputs), distinct=distinct))
                candidates = outputs
                return tuple(outputs[0])
            return await original_infer(url, text, dict(sampling,
                sampling_seed=seed(self.seed_context, self.repeat if self.released else 'prefix', turn)),
                images, timeout_secs=timeout_secs)

        kwargs['infer'] = inference
        output, metadata = await super()._decide(**kwargs)
        if self.mode == 'discover':
            entry = dict(evidence=evidence, before_observation=before, output=output)
            if not self.is_anchor_turn(turn):
                self.prefix.append(entry)
            else:
                try:
                    candidates = self._select_panel(candidates, evidence)
                except ReplayRejected as exc:
                    if not self.windows:
                        raise
                    # late-k3: a rejected panel at one window depth does not end the trajectory.
                    self.anchor_rejections.append(dict(depth=turn, reason=self.rejected or str(exc)))
                    self.rejected = None
                    self.prefix.append(entry)
                    if turn == self.windows[-1]:
                        raise Captured('Last window depth reached') from exc
                    return output, dict(metadata, branch_mode=self.mode, candidate=self.candidate, repeat=self.repeat)
                metadata_here = (dict(self.state_metadata, decision_position=turn+1, depth=turn,
                                      window_parent_slot_id=self.state_metadata.get('slot_id'))
                                 if self.windows else self.state_metadata)
                anchor = dict(task=kwargs['task'], task_id=self.task_id, depth=turn,
                    seed_context=self.seed_context, state_metadata=metadata_here,
                    pre_action_input_sha256=self.pre_action_input_sha256,
                    history=kwargs['history'], prefix=list(self.prefix), candidates=candidates,
                    evidence=evidence, before_observation=before,
                    anchor_budget=dict(self.anchor_budget_receipt, prompt_tokens=self.prompt_tokens))
                from openwebrl.lookahead.branch_contracts import pre_action_fingerprint
                self.pre_action_input_sha256 = pre_action_fingerprint(anchor)
                anchor['pre_action_input_sha256'] = self.pre_action_input_sha256
                anchor['prompt_input_sha256'] = self.prompt_input_sha256
                if getattr(self, 'candidate_selection', None):
                    anchor['candidate_selection'] = self.candidate_selection
                path = self.directory/(f'anchor-d{turn:03d}.json' if self.windows else 'anchor.json')
                write(path, anchor)
                self.captured = True
                if not self.windows:
                    raise Captured('Anchor saved before any proposed candidate was executed')
                self.anchors.append(dict(depth=turn, decision_position=turn+1, path=str(path), sha256=sha(path),
                                         pre_action_input_sha256=self.pre_action_input_sha256))
                self.journal('window_anchor_saved', dict(depth=turn, path=str(path)))
                # The trajectory continues with the actor's own sampled action (proposal draw 0).
                self.prefix.append(entry)
                if turn == self.windows[-1]:
                    raise Captured('Last window depth reached')
        return output, dict(metadata, branch_mode=self.mode, candidate=self.candidate, repeat=self.repeat)


@contextmanager
def branch_environment(generation, final_state, policy, budget):
    original = generation._create_env

    class RecordingClient:
        def __init__(self, client): self.client = client
        def __getattr__(self, name): return getattr(self.client, name)
        async def step(self, actions):
            if policy.awaiting_candidate:
                # Live pages can change while siblings reach the barrier. Check
                # again immediately before dispatch; retain a failed check as
                # an invalid accepted attempt, never silently substitute it.
                from openwebrl.lookahead.controlled_browser_server import fresh_observation
                current = await fresh_observation(self.client)
                saved = save_observation(policy.journal, current, 'pre-dispatch')
                compare_observations(policy.anchor['evidence'], observation_evidence(current),
                    load_image(policy.anchor['before_observation']), current['screenshot'])
                policy.journal('candidate_pre_dispatch_verified', dict(observation=saved))
            result = await self.client.step(actions)
            if policy.awaiting_candidate:
                policy.awaiting_candidate = False
                observation = save_observation(policy.journal, result[0], 'immediate')
                write(policy.directory/'immediate.json', dict(candidate=policy.candidate,
                    repeat=policy.repeat, observation=observation, tool_feedback=result[4],
                    terminated=bool(result[2]), truncated=bool(result[3])))
            return result

    async def create(*args, **kwargs):
        config = args[1] if len(args) > 1 else kwargs['env_config']
        validate_actor_environment_config(config)
        reservation = budget.reserve('browser_sessions', 1)
        # Own the child before initialization: reset may reject an unstable
        # observation before the native factory returns its client handle.
        from openwebrl.env import local_process_env
        transport_create = local_process_env.create_local_process_env

        def own(env):
            wrapped = ControlledClient(RecordingClient(env), final_state, budget=budget, reservation=reservation)
            final_state['client'] = wrapped
            return wrapped

        async def owned_create(local_config):
            return own(await transport_create(local_config))

        local_process_env.create_local_process_env = owned_create
        try:
            env, task = await original(*args, **kwargs)
        finally:
            local_process_env.create_local_process_env = transport_create
        return (env if isinstance(env, ControlledClient) else own(env)), task

    generation._create_env = create
    try:
        yield
    finally:
        generation._create_env = original


async def run(claim, state, actor_url):
    import httpx
    from openwebrl import generate_browser as generation, run_evaluate as evaluation
    from openwebrl.eval import reward_online_mind2web as reward
    config = deepcopy(state.plan['worker_config'])
    for key in ('prompt', 'tool_list'):
        if sha(config[key+'_path']) != config[key+'_sha256']:
            raise ValueError('Frozen prompt/tool file changed')
    task = normalized_task(claim['task'], claim['task_id'])
    config['episode_task'] = task
    directory = Path(claim['artifact_directory'])
    journal, budget = AttemptJournal(directory/'events'), ScopedBudget(state, claim)
    item = claim['item']
    state_dir = state.root/'states'/item['state']
    anchor = None
    if item['mode'] == 'branch':
        reference = json.loads((state_dir/'anchor-reference.json').read_text())
        if sha(reference['path']) != reference['sha256']:
            raise ValueError('Frozen anchor artifact changed')
        anchor = json.loads(Path(reference['path']).read_text())
        anchor['artifact_sha256'] = reference['sha256']
    policy = BranchPolicy(mode=item['mode'], directory=directory, anchor=anchor,
        state_directory=state_dir, candidate=item.get('candidate'), repeat=item.get('repeat'),
        candidate_count=state.plan['candidate_count'], candidate_draws=state.plan['candidate_draws'],
        retain_duplicate_candidates=state.plan.get('retain_duplicate_candidates', False),
        anchor_depth=item['depth'], task_id=claim['task_id'], budget=budget, journal=journal,
        seed_context=item.get('seed_context'), state_metadata=item.get('state_metadata'),
        selector_call=None, prompt_path=config['prompt_path'], prompt_sha256=config['prompt_sha256'])
    manifest = dict(config['browser_manifest'], artifact_directory=str(directory/'browser'))
    write(directory/'browser-manifest.json', manifest)
    os.environ.update(OPENWEBRL_CONTROLLED_BROWSER_MANIFEST=str(directory/'browser-manifest.json'),
        OPENWEBRL_CONTROLLED_BROWSER_MANIFEST_SHA256=sha(directory/'browser-manifest.json'),
        SLIME_BROWSER_ENV_MODE='local_process', SLIME_BROWSER_ROLLOUT_CONCURRENCY='1',
        SLIME_BROWSER_CHAT_TEMPLATE_ENABLE_THINKING='0', SLIME_BROWSER_APPEND_THINKING_PREFILL='1',
        SLIME_BROWSER_THINKING_OPEN_TAG='<think>', SLIME_BROWSER_THINKING_CLOSE_TAG='</think>')
    address = urlparse(actor_url)
    args = evaluation.EvalArgs(sglang_router_ip=address.hostname, sglang_router_port=address.port,
        hf_checkpoint=config['actor_checkpoint'], max_steps=60, max_consecutive_parse_failures=3,
        context_num_screenshots=1, judge_api_model='o4-mini-2025-04-16', judge_api_mode='served',
        judge_timeout_secs=120, browser_response_format_mode='browser_env', turn_history_reasoning_mode='full',
        browser_include_tool_response=1, inference_step_timeout_secs=INFERENCE_TIMEOUT_SECS, task_timeout_secs=3600,
        rollout_temperature=SAMPLING['temperature'], rollout_top_p=SAMPLING['top_p'], rollout_top_k=SAMPLING['top_k'], rollout_max_response_len=SAMPLING['max_new_tokens'],
        rollout_max_context_len=32768, path_to_save_generated_samples=str(directory/'rollouts'))
    args.browser_action_selector = policy
    # labels-only mode (2026-10-26): a branch runs the candidate plus K lookahead decisions, and one more decision whose
    # input is the screenshot after the K-th step (the K = 3 labeller reads it from the saved rollout); no judge
    lookahead_only = int(os.environ.get('FAST1K_LOOKAHEAD_ONLY', '0'))
    if lookahead_only and item['mode'] == 'branch':
        args.max_steps = item['depth'] + 2 + lookahead_only
    sample = reward.Sample(index=task['index'], prompt=task['intent'],
        metadata=dict(task, _browser_task_file=config['tasks_path']))
    final_state, started = {}, time.monotonic()
    async with httpx.AsyncClient(trust_env=False, timeout=180) as client:
        transport = HTTPTransports(client, actor_base_url=actor_url, kev_base_url=actor_url,
            openai_key=os.getenv('JUDGE_API_KEY') or os.getenv('OPENAI_API_KEY'), jev_key=None,
            journal=journal, normalize_actor=generation._ensure_im_end_w_new_line, on_failure=budget.halt)
        try:
            with generation_bindings(generation, config=config, policy=policy, actor_call=transport.actor_call):
                with branch_environment(generation, final_state, policy, budget):
                    samples = await generation.generate_turn_sample(args, sample, dict(SAMPLING))
            outcome = dict(valid=False, score=None, reason='anchor_not_captured', judge_http_attempts=0)
            if policy.released and lookahead_only:
                outcome = dict(valid=not policy.input_invalid, score=None, reason='lookahead_only', judge_http_attempts=0)
            elif policy.released:
                judge = CanonicalOM2WReward(reward, source_sha256=config['canonical_reward_sha256'],
                    chat_create=transport.judge, budget=budget, journal=journal, task_id=claim['task_id'])
                scored = samples if any('turn_index' in s.metadata for s in samples) else samples[-1]
                outcome = await judge_terminal(args=args, samples=scored, final_state=final_state,
                    policy=policy, canonical_reward=judge, journal=journal)
            elif policy.captured:
                outcome.update(valid=True, reason='anchor_captured')
            elif policy.rejected:
                outcome['reason'] = policy.rejected
            result = dict(task_id=claim['task_id'], condition='L01', attempt_id=claim['attempt_id'],
                state=item['state'], mode=item['mode'], candidate=item.get('candidate'), repeat=item.get('repeat'),
                seed_context=policy.seed_context, state_metadata=policy.state_metadata,
                pre_action_input_sha256=policy.pre_action_input_sha256 or (anchor or {}).get('pre_action_input_sha256'),
                target_prefix_depth=item['depth'], target_candidate_decision=item['depth']+1,
                anchor_budget=policy.anchor_budget_receipt,
                policy_boundary_reason=policy.boundary_reason, input_invalid=policy.input_invalid,
                browser_terminal_reason=(final_state.get('observation') or {}).get('controlled', {}).get('terminal_reason'),
                valid=outcome['valid'], reward=outcome['score'], reason=outcome['reason'],
                captured=policy.captured, released=policy.released, browser_closed=final_state.get('browser_closed', False),
                terminal_capture_seconds=final_state.get('terminal_capture_seconds'),
                terminal_capture_error_type=final_state.get('capture_error_type'),
                elapsed_seconds=time.monotonic()-started, actor_decisions=policy.decisions,
                browser_operations=(final_state.get('observation') or {}).get('controlled', {}).get('action_attempts'),
                judge_http_attempts=outcome['judge_http_attempts'],
                halt_required=bool(policy.provider_invalid or policy.contract_invalid or policy.budget_invalid),
                anchors=policy.anchors, anchor_rejections=policy.anchor_rejections)
            write(directory/'result.json', result)
            return dict(result, result_path=str(directory/'result.json'), result_sha256=sha(directory/'result.json'))
        finally:
            if final_state.get('client') is not None:
                await final_state['client'].exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True); parser.add_argument('--item', required=True)
    parser.add_argument('--actor-url', required=True)
    args = parser.parse_args()
    from openwebrl.lookahead.branch_state import BranchState
    state = BranchState(args.root)
    claim = state.claim_item(args.item, str(os.getpid()))
    result = asyncio.run(run(claim, state, args.actor_url))
    state.finish(claim['attempt_id'], result)
    if result['halt_required']:
        state.halt('Branch worker requires diagnosis', result=result)
        raise RuntimeError('Branch worker halted')


if __name__ == '__main__':
    main()
