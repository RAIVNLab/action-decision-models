"""Pure contracts and outcome-blind reconstruction checks for branch collection."""
from __future__ import annotations

import hashlib
import io
import json
import re

from openwebrl.lookahead.branch_browser import digest, visible_state

import os as _os, json as _json
# diverse2: decoding set per job (DECODE_SAMPLING); default is the collection decoding.
SAMPLING = dict(_json.loads(_os.environ['DECODE_SAMPLING'])) if _os.environ.get('DECODE_SAMPLING') else dict(temperature=1., top_p=.95, top_k=-1, max_new_tokens=4096, repetition_penalty=1.)
TOOLS = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


class ReconstructionMismatch(ValueError):
    pass


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([20261006, *parts]).encode()).digest()[:4], "big") % (2**31-1)


def action_key(output):
    text = output[0]
    if output[3] != "stop":
        raise ValueError("Truncated or interrupted candidate")
    # Only executable text after the thinking block may define the action.
    text = text.rsplit('</think>', 1)[-1].replace('<|im_end|>', '').strip()
    chunks = TOOLS.findall(text)
    if not chunks:
        raise ValueError("No executable tool calls")
    calls = [json.loads(chunk) for chunk in chunks]
    if any(not isinstance(c, dict) or set(c) != {"name", "arguments"}
           or not isinstance(c["name"], str) or not isinstance(c["arguments"], dict) for c in calls):
        raise ValueError("Malformed action bundle")
    return json.dumps(calls, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def choose_distinct(outputs, count=3):
    selected, keys = [], set()
    for index, output in enumerate(outputs):
        try:
            key = action_key(output)
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if key in keys:
            continue
        keys.add(key)
        selected.append(dict(draw=index, output=output, action_key=key))
        if len(selected) == count:
            return selected
    raise ValueError(f"Fewer than {count} distinct parseable action bundles")


def fixed_candidates(outputs, count):
    """Keep the exact sampled panel, including duplicate executable actions."""
    if len(outputs) != count:
        raise ValueError('Exactly the prespecified number of draws is required')
    return [dict(draw=i, output=output, action_key=action_key(output))
            for i, output in enumerate(outputs)]


def observation_evidence(observation):
    from openwebrl.lookahead.controlled_worker import validate_observation
    validate_observation(observation)
    snap = observation.get("branch_snapshot")
    if not isinstance(snap, dict) or digest(snap) != observation.get("branch_snapshot_sha256"):
        raise ReconstructionMismatch("Missing or changed branch-state evidence")
    return dict(snapshot=snap, protocol=observation.get('branch_replay_protocol', 'observable-replay-v1'),
                page=observation["selection_page"],
                screenshot_sha256=hashlib.sha256(observation["screenshot"]).hexdigest(),
                browser_operations=observation["controlled"]["action_attempts"])


def _strip_rect(v):
    if isinstance(v, dict):
        return {k: _strip_rect(x) for k, x in v.items() if k != 'rect'}
    if isinstance(v, list):
        return [_strip_rect(x) for x in v]
    return v


def _element_layout(page):
    els = (page or {}).get('interactive_elements') or []
    return [(e.get('tag'), e.get('type'), e.get('ariaLabel'), tuple(round(x, 2) for x in (e.get('bbox') or []))) for e in els]


def _relaxed_r2(expected, actual, expected_image, actual_image, strict_reason):
    """late-k3 r2 (2026-10-29, offline-tested in replay-relax/): accept a strict mismatch only if every structural field
    is exact (tabs, url, title, history length, form values and focused element without layout rects; browser operations),
    page text >= 98% similar, interactive elements identical apart from their text, and <= 2% of pixels changed
    (mean abs. difference <= 2). Otherwise re-raise the strict reason."""
    import difflib
    from PIL import Image, ImageChops, ImageStat
    E, A = visible_state(expected['snapshot']), visible_state(actual['snapshot'])
    if len(E['pages']) != len(A['pages']) or E['active_tab'] != A['active_tab'] or expected['browser_operations'] != actual['browser_operations']:
        raise ReconstructionMismatch(strict_reason)
    sims = []
    for pe, pa in zip(E['pages'], A['pages']):
        if any(pe.get(k) != pa.get(k) for k in ('url', 'title', 'history_length')) \
                or _strip_rect(pe.get('forms')) != _strip_rect(pa.get('forms')) or _strip_rect(pe.get('focus')) != _strip_rect(pa.get('focus')):
            raise ReconstructionMismatch(strict_reason)
        te, ta = pe.get('text') or '', pa.get('text') or ''
        sims.append(1.0 if te == ta else difflib.SequenceMatcher(None, te, ta, autojunk=False).ratio())
    if min(sims) < .98 or _element_layout(expected['page']) != _element_layout(actual['page']):
        raise ReconstructionMismatch(strict_reason)
    left = Image.open(io.BytesIO(expected_image)).convert("RGB")
    right = Image.open(io.BytesIO(actual_image)).convert("RGB")
    if left.size != right.size:
        raise ReconstructionMismatch(strict_reason)
    diff = ImageChops.difference(left, right)
    mean = sum(ImageStat.Stat(diff).mean) / 3
    changed = sum(max(pixel) > 8 for pixel in diff.getdata()) / (left.width * left.height)
    if mean > 2.0 or changed > .02:
        raise ReconstructionMismatch(strict_reason)
    return dict(passed=True, relaxed='r2', strict_reason=strict_reason, text_similarity=min(sims),
                pixel_mean_absolute_difference=mean, fraction_pixels_over_8=changed,
                exact_snapshot=expected['snapshot'] == actual['snapshot'], exact_visible_snapshot=E == A,
                exact_page=expected['page'] == actual['page'], protocol=expected.get('protocol'),
                limitation="Relaxed (r2) observable replay equivalence; remote server state is not cloned.")


def _relaxed_r4(expected, actual, expected_image, actual_image, strict_reason):
    """p16 v2 (2026-10-31, rule R4 of late-k3 replay-relax/): accept a strict mismatch if every structural field is exact
    (tab count, active tab, browser operations; per page url, title, history length, form values and focused element
    without layout rects); page text and pixels may differ. Records whether the check would also pass r2 (text >= 98%,
    same interactive-element layout, <= 2% pixels changed, mean <= 2) and r3 (>= 95%, same layout, <= 10%, mean <= 5),
    so the collection can be filtered back to the stricter rules post hoc."""
    import difflib
    from PIL import Image, ImageChops, ImageStat
    E, A = visible_state(expected['snapshot']), visible_state(actual['snapshot'])
    if len(E['pages']) != len(A['pages']) or E['active_tab'] != A['active_tab'] or expected['browser_operations'] != actual['browser_operations']:
        raise ReconstructionMismatch(strict_reason)
    sims = []
    for pe, pa in zip(E['pages'], A['pages']):
        if any(pe.get(k) != pa.get(k) for k in ('url', 'title', 'history_length')) \
                or _strip_rect(pe.get('forms')) != _strip_rect(pa.get('forms')) or _strip_rect(pe.get('focus')) != _strip_rect(pa.get('focus')):
            raise ReconstructionMismatch(strict_reason)
        te, ta = pe.get('text') or '', pa.get('text') or ''
        sims.append(1.0 if te == ta else difflib.SequenceMatcher(None, te, ta, autojunk=False).ratio())
    sim = min(sims) if sims else 1.0
    layout = _element_layout(expected['page']) == _element_layout(actual['page'])
    left = Image.open(io.BytesIO(expected_image)).convert("RGB")
    right = Image.open(io.BytesIO(actual_image)).convert("RGB")
    size_ok = left.size == right.size
    mean = changed = None
    if size_ok:
        diff = ImageChops.difference(left, right)
        mean = sum(ImageStat.Stat(diff).mean) / 3
        changed = sum(max(pixel) > 8 for pixel in diff.getdata()) / (left.width * left.height)
    img_ok = lambda m, c: size_ok and mean <= m and changed <= c
    return dict(passed=True, relaxed='r4', strict_reason=strict_reason, text_similarity=sim, element_layout_equal=layout,
                screenshot_size_equal=size_ok, pixel_mean_absolute_difference=mean, fraction_pixels_over_8=changed,
                passes_r2=bool(sim >= .98 and layout and img_ok(2.0, .02)), passes_r3=bool(sim >= .95 and layout and img_ok(5.0, .10)),
                exact_snapshot=expected['snapshot'] == actual['snapshot'], exact_visible_snapshot=E == A,
                exact_page=expected['page'] == actual['page'], protocol=expected.get('protocol'),
                limitation="Relaxed (r4, structure only) observable replay equivalence; page text/pixels may differ; remote server state is not cloned.")


def compare_observations(expected, actual, expected_image, actual_image):
    """Strict check; with BRANCH_REPLAY_RELAX=r2 a strict mismatch may still pass the audited r2 tolerance."""
    try:
        return _compare_strict(expected, actual, expected_image, actual_image)
    except ReconstructionMismatch as exc:
        if _os.environ.get('BRANCH_REPLAY_RELAX') not in ('r2', 'r4') or str(exc) in ('Replay protocol differs', 'Unknown replay protocol') \
                or expected.get('protocol') != 'visible-replay-v2':
            raise
        if _os.environ.get('BRANCH_REPLAY_RELAX') == 'r4':   # p16 v2 (2026-10-31)
            return _relaxed_r4(expected, actual, expected_image, actual_image, str(exc))
        return _relaxed_r2(expected, actual, expected_image, actual_image, str(exc))


def _compare_strict(expected, actual, expected_image, actual_image):
    """No learned judge/fuzzy text matching. Visibility is not a hidden-state clone."""
    protocol = expected.get('protocol', 'observable-replay-v1')
    if protocol != actual.get('protocol', 'observable-replay-v1'):
        raise ReconstructionMismatch('Replay protocol differs')
    if protocol not in ('observable-replay-v1', 'visible-replay-v2'):
        raise ReconstructionMismatch('Unknown replay protocol')
    project = visible_state if protocol == 'visible-replay-v2' else lambda x: x
    if project(expected['snapshot']) != project(actual['snapshot']):
        raise ReconstructionMismatch('Replayed snapshot differs')
    for key in ("page", "browser_operations"):
        if expected[key] != actual[key]:
            raise ReconstructionMismatch("Replayed " + key + " differs")
    from PIL import Image, ImageChops, ImageStat
    left = Image.open(io.BytesIO(expected_image)).convert("RGB")
    right = Image.open(io.BytesIO(actual_image)).convert("RGB")
    if left.size != right.size:
        raise ReconstructionMismatch("Screenshot size differs")
    diff = ImageChops.difference(left, right)
    mean = sum(ImageStat.Stat(diff).mean) / 3
    changed = sum(max(pixel) > 8 for pixel in diff.getdata()) / (left.width * left.height)
    if mean > .5 or changed > .001:
        raise ReconstructionMismatch("Screenshot differs beyond frozen raster tolerance")
    return dict(passed=True, pixel_mean_absolute_difference=mean,
                fraction_pixels_over_8=changed, exact_snapshot=expected['snapshot']==actual['snapshot'],
                exact_visible_snapshot=True, storage_difference_recorded=expected['snapshot']!=actual['snapshot'],
                protocol=protocol, exact_page=True,
                limitation="Observable replay equivalence only; remote server state is not cloned.")


def teacher_view(anchor, after=None):
    """Explicit allowlist: suffixes, returns and verdicts cannot enter teacher inputs."""
    result = {key: anchor[key] for key in ("task", "history", "before_observation", "candidates")}
    result["candidates"] = [{"id": i+1, "response": c["output"][0]} for i,c in enumerate(result["candidates"])]
    if after is not None:
        if len(after) != len(anchor['candidates']):
            raise ValueError("Every candidate requires immediate execution evidence")
        result["immediate_results"] = [{k: row[k] for k in ("candidate", "observation", "tool_feedback", "image")} for row in after]
    return result


def estimate_selected_success(records, choices):
    """Evaluate frozen choices by (state, repetition); no best-of-repeat oracle."""
    lookup = {(r["state"], r["candidate"], r["repeat"]): r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate branch returns")
    selected = []
    for choice in choices:
        row = lookup[choice["state"], choice["candidate"], choice["repeat"]]
        if not row["valid"]:
            selected.append(None)
        else:
            selected.append(int(row["reward"] == 1))
    valid = [r for r in selected if r is not None]
    return dict(scheduled=len(selected), valid=len(valid), successes=sum(valid),
                overall=sum(valid)/len(selected) if selected else None,
                valid_only=sum(valid)/len(valid) if valid else None)


# ---- diverse candidate selection (2026-10-17, re-paneling cohort) ----
def _target(call, elements):
    """Coarse identity of one tool call: action type + what it acts on."""
    name, args = call['name'], call['arguments']
    if name == 'click' and isinstance(args.get('point_2d'), (list, tuple)) and len(args['point_2d']) == 2:
        x, y = args['point_2d'][0] / 1000.0, args['point_2d'][1] / 1000.0
        hits = [e for e in elements if isinstance(e.get('bbox'), (list, tuple)) and len(e['bbox']) == 4
                and e['bbox'][0] <= x <= e['bbox'][2] and e['bbox'][1] <= y <= e['bbox'][3]]
        def ident(e):  # elements sharing visible text (search box, its label/button) are one target
            text = (e.get('innerText') or e.get('ariaLabel') or e.get('textContent') or '').strip().lower()[:80]
            return ('click', 'element', text) if text else ('click', 'element', e.get('id'))
        if hits:
            best = min(hits, key=lambda e: (e['bbox'][2] - e['bbox'][0]) * (e['bbox'][3] - e['bbox'][1]))
            return ident(best)
        boxed = [e for e in elements if isinstance(e.get('bbox'), (list, tuple)) and len(e['bbox']) == 4]
        if boxed:  # snap to the nearest element within 0.03 (30 units on the 1000-scale)
            def dist(e):
                bx = min(max(x, e['bbox'][0]), e['bbox'][2]); by = min(max(y, e['bbox'][1]), e['bbox'][3])
                return ((x - bx) ** 2 + (y - by) ** 2) ** .5
            near = min(boxed, key=dist)
            if dist(near) <= 0.03:
                return ident(near)
        return ('click', 'grid', round(args['point_2d'][0] / 100), round(args['point_2d'][1] / 100))
    if name == 'done':
        return ('done',)
    if name in ('write', 'type'):
        return (name, str(args.get('message', args.get('text', ''))).strip().lower()[:200])
    if name == 'scroll':
        return ('scroll', str(args.get('direction', '')).lower())
    if name in ('wait', 'go_back', 'new_tab', 'go_forward'):
        return (name,)
    if name == 'goto_url':
        return ('goto_url', str(args.get('url', '')).lower().rstrip('/'))
    return (name, json.dumps(args, sort_keys=True)[:200])


def diverse_candidates(outputs, count, evidence):
    """Outcome-blind: keep the first `count` parseable draws whose (action type, target) bundles differ.

    Clicks are identified by the smallest interactive element under the click point (falling back to a
    50-unit grid on the 1000-scale), text entries by their text, 'done' collapses to one. If fewer than
    `count` distinct bundles exist, the remaining slots are filled with the next parseable draws in order.
    """
    elements = ((evidence or {}).get('page') or {}).get('interactive_elements') or []
    parsed = []
    for index, output in enumerate(outputs):
        try:
            key = action_key(output)
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        coarse = json.dumps([_target(c, elements) for c in json.loads(key)])
        parsed.append((index, output, key, coarse))
    selected, seen = [], set()
    for index, output, key, coarse in parsed:
        if coarse not in seen:
            seen.add(coarse); selected.append(dict(draw=index, output=output, action_key=key, diversity_key=coarse))
        if len(selected) == count:
            break
    distinct = len(selected)
    for index, output, key, coarse in parsed:
        if len(selected) == count:
            break
        if all(index != s['draw'] for s in selected):
            selected.append(dict(draw=index, output=output, action_key=key, diversity_key=coarse, filler=True))
    if len(selected) < count:
        raise ValueError(f'Fewer than {count} parseable action bundles among {len(outputs)} draws')
    return selected, dict(draws=len(outputs), parseable=len(parsed), distinct=distinct,
                          rule='v2 action type + target: click element (same visible text merged, snap<=30, else 100-grid), typed text, url, scroll direction; done/wait/back collapsed')
