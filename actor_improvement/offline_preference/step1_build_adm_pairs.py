#!/usr/bin/env python3
"""Build step-level preference pairs from a SelectionADM-guided collection (chosen = the ADM's executed pick).

Every executed turn is kept with its episode outcome; outcome filtering happens in step2_finalize_corpus.py.
Needs ../../web/scripts/build_preference_pairs.py and ../../web on PYTHONPATH.

Usage: python step1_build_adm_pairs.py --collection <dir> --output <new dir> --repo <OpenWebRL checkout> --model <OpenWebRL-4B-SFT>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from build_preference_pairs import Builder, schemas, sha, task_text


def labeller(selector_raw):
    """The ADM must answer alone, exactly {"selection": N}."""
    raw = json.loads(selector_raw)
    if set(raw) != {'selection'} or not isinstance(raw['selection'], int):
        raise ValueError('selector_raw not ADM-only')
    return 'arm'


class Pass2Builder(Builder):
    def c2(self):
        root = self.a.collection
        config = json.loads((root / 'frozen-config.json').read_text())
        n_tasks = config['task_count']
        results = sorted((root / 'results').glob('*.json'))
        if len(results) != n_tasks and not self.a.allow_incomplete:
            raise ValueError(f'collection incomplete: {len(results)}/{n_tasks} results')
        h = hashlib.sha256()
        count = 0
        for result_path in results:
            result_bytes = result_path.read_bytes()
            h.update(result_bytes)
            outcome = json.loads(result_bytes)
            success = None if not outcome.get('valid') else outcome.get('reward') == 1
            self.stats['C2']['episodes_' + str(success)] += 1
            ep = Path(outcome['attempt'])
            execution = json.loads((ep / 'execution.json').read_text())
            if execution['task_id'] != outcome['task_id']:
                raise ValueError('cross-task execution join')
            for t in execution['turns']:
                stub = {'id': 'C2:' + outcome['task_id'] + ':' + str(t['turn']), 'source': 'C2'}
                self.stats['C2']['source_states'] += 1
                count += 1
                try:
                    if not t['executed']:
                        raise ValueError('not_executed')
                    raw = Path(t['source']).read_bytes()
                    if sha(raw) != t['source_sha256']:
                        raise ValueError('source_hash')
                    c = json.loads(raw)
                    if (c['task_id'], c['turn'], c['attempt']) != (outcome['task_id'], t['turn'], outcome['attempt']):
                        raise ValueError('source_join')
                    if sha(c['prompt'].encode()) != c['prompt_sha256']:
                        raise ValueError('prompt_hash')
                    if c.get('fallback') or c['mode'] != 'selection':
                        raise ValueError('selector_fallback')
                    images = [self.image_info(x['path'], x['sha256']) for x in c['images']]
                    context = self.context(c['prompt'], images, t['prompt_token_ids'], t['image_grid_thw'])
                    who = labeller(c['selector_raw'])
                    self.stats['C2']['labeller_' + who] += 1
                    state = {**stub, **context, 'base_id': stub['id'], 'episode_id': 'C2:' + outcome['task_id'],
                             'task': task_text(c['prompt']), 'host': urlsplit(c['url']).hostname or '',
                             'url': c['url'], 'turn': t['turn'], 'prompt': c['prompt'], 'images': images,
                             'source_path': t['source'], 'source_sha256': t['source_sha256'],
                             'label_source': 'SelectionARM; executed in C2 pass-2 trajectory (gpt-5.6-terra judge)',
                             'labeller': who, 'terminal_success': success,
                             'terminate_reason': outcome.get('terminate_reason')}
                    candidates = [{'text': x['response'], 'finish': x['finish_type'], 'ids': x['response_token_ids']}
                                  for x in c['raw_candidates']]
                    self.accept_draw(state, candidates, c['selected_index'], schemas(c['prompt']))
                except (ValueError, TypeError, KeyError, OSError) as error:
                    self.event(stub, 'state_integrity_failure', detail=str(error))
                if count % 500 == 0:
                    self.db.commit()
                    print(f'C2 {count} states', flush=True)
        self.c2_hash = h.hexdigest()
        self.db.commit()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-incomplete', action='store_true', help='for a pilot / partial run only')
    p.add_argument('--repo', type=Path, required=True, help='OpenWebRL checkout used for the collection')
    p.add_argument('--model', type=Path, required=True, help='OpenWebRL-4B-SFT (tokenizer)')
    p.add_argument('--eval', type=Path, help='OM2W task file (default: <repo>/openwebrl/data/eval/online-mind2web.jsonl)')
    a = p.parse_args()
    a.eval = a.eval or a.repo / 'openwebrl/data/eval/online-mind2web.jsonl'
    a.resume = False
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    b = Pass2Builder(a)
    b.c2()
    b.finish()


if __name__ == '__main__':
    main()
