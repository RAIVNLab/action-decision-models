#!/usr/bin/env python3
"""Branch-worker wrapper. Per-job settings come from the job master; each is set only when the master has it:
continuation decoding (decode_sampling), proposal decoding (candidate_sampling), proposer names for the
main and second actor servers (proposer_names), 16 draws -> 5 distinct targets (diverse_draws).
Re-panel opportunities carry source_anchor (strict prefix replay); fresh ones discover normally.

fast1k masters set none of these: the worker then proposes 5 fixed candidates (the pilot protocol).
Earlier diverse-generation masters (rl_proposer_checkpoint) proposed 16 draws in one round, no minimum.

Ported from the diverse-generation collector's rl_worker_entrypoint.py. The original then ran
runtime/worker_entrypoint.py, which replaced each actor POST's client with a fresh connection; this
release's openwebrl.lookahead.controlled_eval sends Connection: close on every actor request, so the worker runs directly.
"""
import json
import os
import runpy
import sys
from pathlib import Path


def arg(name):
    return sys.argv[sys.argv.index(name) + 1]


def main():
    root, item = Path(arg('--root')), arg('--item')
    master = json.loads((root.parent/'master.json').read_text())
    # p16 (ADM training data): browser-operation cap (prefixes reach ~29 decisions) and window anchors for discovery.
    if master.get('controlled_action_limit'):
        os.environ['CONTROLLED_ACTION_LIMIT'] = str(master['controlled_action_limit'])
    if master.get('anchor_windows') and item.endswith('-discover'):
        os.environ['ANCHOR_WINDOWS'] = ','.join(str(d) for d in master['anchor_windows'])
    if master.get('decode_sampling'):
        os.environ['DECODE_SAMPLING'] = json.dumps(master['decode_sampling'])
    if master.get('candidate_sampling'):
        os.environ['CANDIDATE_SAMPLING'] = json.dumps(master['candidate_sampling'])
    if master.get('proposer_names'):
        os.environ['PROPOSER_NAMES'] = master['proposer_names']
    if item.endswith('-discover'):
        if master.get('diverse_all_draws'):
            os.environ['DIVERSE_ALL_DRAWS'] = '1'  # p16 (ADM training data): keep all diverse_max_draws proposals
        sid = item[:-len('-discover')]
        opp = next(o for o in master['opportunities'] if o['opportunity_id'] == sid)
        if opp.get('source_anchor'):
            os.environ['SOURCE_ANCHOR'] = opp['source_anchor']
        if master.get('diverse_draws'):
            os.environ['DIVERSE_DRAWS'] = str(master['diverse_draws'])
            os.environ['DIVERSE_MAX_DRAWS'] = str(master.get('diverse_max_draws', 64))     # rounds of 16 until 5 distinct
            os.environ['DIVERSE_MIN_DISTINCT'] = str(master.get('diverse_min_distinct', 5))  # else skip the state
        elif master.get('rl_proposer_checkpoint'):
            os.environ['DIVERSE_DRAWS'] = '16'  # diverse generation: one round of 16, no distinct minimum
    sys.dont_write_bytecode = True
    runpy.run_module('openwebrl.lookahead.branch_worker', run_name='__main__')


if __name__ == '__main__':
    main()
