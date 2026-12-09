#!/usr/bin/env python3
"""Feature-extraction inputs for the ADM training data states, for ../extract_actor_features.py (no GPU needed).

Per state: candidates = the union of draws used by any labelled set of the state (all label batches), in draw order
(feature_draws); token ids from the anchor's own 80-draw proposal round; the actor prompt reconstructed from the
branch rollouts and checked against that round's journaled prompt hash, as ../build_controlled_subset.py does.
The paper's run: 2,310 of 2,314 states (4 prompts not reconstructed; 149 unverified fallbacks), 103,245 candidates.

Ported from the collection's build_feature_inputs_v2.py. Changes: paths come from
label_panels.py (ADM_DATA_ROOT) and FEAT_OUT.
Usage: LABELS_JOBS=p16s00,...,p16s16 FEAT_OUT=DIR build_feature_inputs.py   (writes panels.jsonl, states.jsonl, summary.json)
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import label_panels as P  # noqa: E402
from build_controlled_subset import FALLBACK_VARIANT, prompt_candidates, sha  # noqa: E402

D = Path(os.environ['FEAT_OUT'])
LAB = P.LABELS
BATCHES = ('p16a', 'p16d', 'p16e', 'p16f', 'p16g')


def read(p):
    return json.loads(Path(p).read_text())


def round_prompt(anchor_path):
    """prompt hash/tokens of the proposal round that produced this anchor's 80 draws (same walk as label_panels.accepted)."""
    res, last, cur = None, None, []
    for f in sorted((Path(anchor_path).parent/'events').glob('*.json')):
        x = read(f); r = x.get('record')
        r = r if isinstance(r, dict) or r is None else json.loads(r)
        if x.get('event') == 'proposal_batch_reserved':
            cur.append(r)
        elif x.get('event') == 'proposal_rounds':
            last, cur = cur, []
        elif x.get('event') == 'window_anchor_saved' and r['path'] == str(anchor_path):
            res = last; break
    return res


def main():
    D.mkdir(parents=True, exist_ok=True)
    need = defaultdict(set)
    for b in BATCHES:
        if not (LAB/b/'panels.jsonl').exists():
            continue
        for line in open(LAB/b/'panels.jsonl'):
            r = json.loads(line); need[r['state']].update(r['draws'])
    counts = Counter()
    with open(D/'panels.jsonl', 'w') as fp, open(D/'states.jsonl', 'w') as fs:
        for s in P.accepted():
            sid = s['state']
            if sid not in need:
                continue
            an = s['anchor']; depth = an['depth']
            reserved = round_prompt(s['anchor_path'])
            hashes = {(r['prompt_sha256'], r['prompt_tokens']) for r in reserved or [] if r.get('turn') == depth}
            if len(hashes) != 1:
                counts['skipped_prompt_hash_not_unique'] += 1; continue
            (target, prompt_tokens), = hashes
            prompt, fallback = None, None
            for attempt in s['release']['attempt_directories']:
                for rollout in Path(attempt).glob('rollouts/**/*.json'):
                    variants = prompt_candidates(read(rollout).get('llm_input_texts') or '', depth)
                    prompt = next((v for v in variants if sha(v) == target), None)
                    if prompt:
                        break
                    if fallback is None and len(variants) > FALLBACK_VARIANT:
                        fallback = variants[FALLBACK_VARIANT]
                if prompt:
                    break
            if prompt is None:
                if fallback is None:
                    counts['skipped_prompt_not_reconstructed'] += 1; continue
                prompt = fallback; counts['prompt_unverified'] += 1
            fdraws = sorted(need[sid])
            shot = an['before_observation']['screenshot']
            fp.write(json.dumps(dict(state_id=sid, base_state_id=sid, task_id=an['task_id'], split='train', batch=s['job'],
                                     image=shot['path'], server_prompt_tokens=prompt_tokens,
                                     candidates=[s['outputs'][d][0] for d in fdraws],
                                     candidate_token_ids=[s['outputs'][d][1] for d in fdraws], feature_draws=fdraws),
                                ensure_ascii=False) + '\n')
            fs.write(json.dumps(dict(state_id=sid, prompt_text=prompt), ensure_ascii=False) + '\n')
            counts['states'] += 1; counts['candidates'] += len(fdraws)
    counts['states_needed'] = len(need)
    (D/'summary.json').write_text(json.dumps(dict(counts), indent=1))
    print(json.dumps(dict(counts)))


if __name__ == '__main__':
    main()
