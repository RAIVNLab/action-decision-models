"""Pure frozen pilot contracts: no allocation, browser, model, or judge calls."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

RESOURCES = dict(collectors=40, cpus=32, gpu_type='H200', gpus=4,
                 memory_gib=480, sft_replicas=4, total_seconds=43200)
LIMITS = dict(browser_sessions=5000, browser_sessions_per_condition=5000,
              canonical_judge_http_attempts=2000, canonical_judge_usd=25.,
              concurrent_browsers=40, jev_selector_requests=0, local_kev_requests=0,
              local_sft_generations=100000, luna_selector_requests=0, luna_usd=0.)


def prompt_input_fingerprint(text, images):
    """Hash exact actor pre-action input, excluding candidate outputs/labels/IDs."""
    def image_digest(value):
        if isinstance(value, bytes): return hashlib.sha256(value).hexdigest()
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return hashlib.sha256(json.dumps(dict(text=text, images=[image_digest(v) for v in (images or [])]),
                                    sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def pre_action_fingerprint(anchor):
    """Same canonical candidate-independent hash used by old124 and new split."""
    obs=anchor['before_observation']; image=obs['screenshot']
    image_sha=image['sha256'] if isinstance(image,dict) else hashlib.sha256(image).hexdigest()
    value=dict(schema='pre-action-input-v1',task=' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',str(anchor['task'])).casefold())),
               url=obs['active_tab_url'],screenshot_sha256=image_sha,causal_history=anchor['history'])
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def validate_pilot_plan(plan):
    if plan['resources'] != RESOURCES or plan['limits'] != LIMITS:
        raise ValueError('Pilot resources and lifetime caps differ from exact approval')
    if (plan['states_target'],plan['candidate_count'],plan['candidate_draws'],
        plan['continuation_repetitions'],plan['parallel_states']) != (32,5,5,8,1):
        raise ValueError('Pilot requires32 states,5 fixed candidates,8 draws,one40-context group')
    if (not plan.get('retain_duplicate_candidates') or plan['reconstruction_gate_states'] != 24
        or plan.get('reconstruction_gate_unit') != 'resolved_replay_groups'
        or plan.get('discovery_prefetch_states') != 8
        or plan.get('new_cohort_minimum_seconds',0) < 3600):
        raise ValueError('Pilot admission/low-yield policy changed')
    states=plan['states']; ids=[v['id'] for v in states]
    if not 1 <= len(states) <= 1200 or len(set(ids)) != len(ids):
        raise ValueError('At most1200 unique fixed opportunities required')
    contexts=[v['seed_context'] for v in states]
    if len(set(contexts)) != len(states): raise ValueError('State seed namespaces must be distinct')
    allowed={'train','validation_seen_task','validation_unseen_task'}
    for v in states:
        if v['split'] not in allowed or not 0 <= v['depth'] <= 14:
            raise ValueError('Locked test or invalid depth in collection')
        if v['decision_position'] != v['depth']+1 or not v['task_id'] or not v['task_group']:
            raise ValueError('State identities/depth inconsistent')
    schedule=plan['schedule']; by_state={v:[] for v in ids}
    if len({v['item_id'] for v in schedule}) != len(schedule): raise ValueError('Duplicate queue item')
    for item in schedule:
        if item['state'] not in by_state or item['mode'] not in {'discover','branch'}:
            raise ValueError('Unknown state or forbidden teacher item')
        by_state[item['state']].append(item)
    for state in states:
        rows=by_state[state['id']]; discoveries=[v for v in rows if v['mode']=='discover']
        branches=[v for v in rows if v['mode']=='branch']
        if len(discoveries)!=1 or len(branches)!=40 or {(v['candidate'],v['repeat']) for v in branches}!={(c,r) for c in range(5) for r in range(8)}:
            raise ValueError('Every opportunity needs one discovery and complete crossed5x8 design')
        for row in rows:
            if row['task_id']!=state['task_id'] or row['depth']!=state['depth'] or row['seed_context']!=state['seed_context']:
                raise ValueError('Queue changed real task identity or independent state seed')
    return True


def admission_reason(plan, counters, seconds_left, *, mode, reserved_members=0):
    """Pure conservative count/time gate; each actual HTTP request reserves dollars."""
    if seconds_left < plan['new_cohort_minimum_seconds']:
        return 'insufficient_time_for_bounded_group_and_teardown'
    if counters.get('active_browsers',0): return 'prior_browser_reservations_not_drained'
    count=40-reserved_members if mode=='branch' else 8
    if count < 0 or count > 40: raise ValueError('Invalid remaining crossed-group reservation count')
    if counters.get('browser_sessions',0)+count > plan['limits']['browser_sessions']:
        return 'insufficient_browser_start_headroom'
    # Prefix/candidate requests also remain individually metered. Full suffix
    # headroom uses60 decisions per branch even though the prefix reduces it.
    sft=40*60 if mode=='branch' else 8*(60+4)
    if counters.get('local_sft_generations',0)+sft > plan['limits']['local_sft_generations']:
        return 'insufficient_sft_attempt_headroom'
    if mode=='branch':
        if counters.get('om2w_judge_http_attempts',0)+40 > plan['limits']['canonical_judge_http_attempts']:
            return 'insufficient_first_judge_attempt_headroom'
        if counters.get('canonical_judge_usd',0)>=plan['limits']['canonical_judge_usd']:
            return 'judge_dollar_cap_reached'
    return None


def zero_yield_stop(resolved_replay_groups, accepted):
    return resolved_replay_groups >= 24 and not accepted


def validate_new_anchor(anchor, opportunity, previous):
    """Same exact model input cannot become a new split/state by changing seeds."""
    fp=anchor.get('pre_action_input_sha256')
    if not isinstance(fp,str) or len(fp)!=64: raise ValueError('Missing exact pre-action model-input fingerprint')
    if anchor.get('task_id')!=opportunity['task_id'] or anchor.get('seed_context')!=opportunity['seed_context']:
        raise ValueError('Anchor task/state-seed identity mismatch')
    for old in previous:
        if old['pre_action_input_sha256']==fp:
            return dict(reason='duplicate_pre_action_model_input', original_state=old['state'],
                        original_split=old['split'], rejected_split=opportunity['split'])
    return None


def validation_state_eligibility(anchor, opportunity, previous):
    duplicate=validate_new_anchor(anchor,opportunity,previous)
    if duplicate:return duplicate
    if opportunity['split']=='validation_seen_task':
        if not any(v['task_group']==opportunity['task_group'] and v['split']=='train' for v in previous):
            return dict(reason='no_accepted_training_state_same_task')
        if any(v.get('discovery_seed')==opportunity['discovery_seed'] for v in previous):
            return dict(reason='reused_discovery_seed')
    return None
