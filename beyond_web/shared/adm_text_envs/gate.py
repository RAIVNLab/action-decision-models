"""Audit completed native episodes before expanding the experiment."""
from adm_text_envs.config import load_config
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from .core import ACTOR_PROMPT_VERSION, Observation, json_hash, actor_prompt, image_data_uri
from .reference import selection_messages, validate_method
from .reuse import validate_reused_summary
from .context_limit import CONTEXT_POLICY, validate_context_terminal


def audit_task_consistency(path, combinations, seeds, limit, smoke_path=None):
    """Compare ordered manifests across actors/seeds, and pilot prefixes to smoke."""
    reference={}
    for benchmark,actor in combinations:
        for seed in seeds:
            manifest=json.loads((Path(path)/benchmark/actor/'pilot'/str(seed)/'manifest.json').read_text())
            tasks=manifest['tasks']
            if len(tasks)!=limit:
                raise ValueError('Unexpected task manifest length')
            if benchmark in reference and tasks!=reference[benchmark]:
                raise ValueError(f'{benchmark}: tasks differ across actors or seeds')
            reference[benchmark]=tasks
        if smoke_path is not None:
            smoke=json.loads((Path(smoke_path)/benchmark/actor/'pilot/42/manifest.json').read_text())['tasks']
            if reference[benchmark][:len(smoke)]!=smoke:
                raise ValueError(f'{benchmark}: pilot does not extend the smoke task list')
    return {benchmark:{'ordered_task_hash':json_hash(tasks),'tasks':len(tasks)}
            for benchmark,tasks in reference.items()}


def audit_run(path, benchmark, actor, seed, limit, config, strategies=None):
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text())
    validate_method(manifest['config'])
    if manifest['config'] != config or manifest['seed'] != seed:
        raise ValueError('Run manifest does not match the active frozen configuration')
    tasks={r['task_id'] for r in manifest['tasks']}
    if len(tasks)!=limit or any(r['split']!='pilot' for r in manifest['tasks']):
        raise ValueError('Wrong task count or split')
    signature=json_hash(manifest)
    seen_images=0
    steps=0
    truncated=0
    candidates_total=0
    fallbacks=0
    context_exhausted=0
    summary_hashes,trajectory_hashes={},{}
    strategies = strategies or ('greedy','sample','random5','gpt5')
    for strategy in strategies:
        files=list((path/strategy).glob('*.summary.json'))
        rows=[json.loads(p.read_text()) for p in files]
        if len(rows)!=limit or {r['task_id'] for r in rows}!=tasks:
            raise ValueError(f'{strategy}: incomplete task coverage')
        for file,summary in zip(files,rows):
            context_failure = (bool(config.get('output_length_study') or config.get('selector_training_study')) and
                               summary['status'] == 'context_exhausted')
            if ((summary['status']!='completed' and not context_failure) or summary['seed']!=seed or
                summary['manifest_hash']!=signature or summary['benchmark']!=benchmark or summary['actor']!=actor):
                raise ValueError(f'{strategy}: failed episode or provenance mismatch')
            source_signature=(validate_reused_summary(summary,manifest)
                              if summary.get('reused_from_smoke') else signature)
            key=strategy+'/'+file.name
            summary_hashes[key]=json_hash(summary)
            trajectory_digest=hashlib.sha256()
            trajectory_steps=0
            last_row=None
            trajectory_invalids=0
            with Path(summary['trajectory']).open('rb') as stream:
                for line in stream:
                    trajectory_digest.update(line)
                    row=json.loads(line)
                    last_row=row
                    trajectory_invalids+=bool(row.get('diagnostics', {}).get('invalid'))
                    if row.get('manifest_hash')!=source_signature:
                        raise ValueError('Trajectory manifest differs from its audited source')
                    trajectory_steps+=1
                    obs=Observation(**row['observation'])
                    actor_messages=[{'role':'user','content':[
                        {'type':'text','text':actor_prompt(obs,row['history'],benchmark)},
                        *[{'type':'image_url','image_url':{'url':image_data_uri(p)}} for p in obs.images]]}]
                    if (row['actor_meta'].get('prompt_version')!=ACTOR_PROMPT_VERSION or
                        row['actor_meta'].get('prompt_hash')!=json_hash(actor_messages)):
                        raise ValueError('Actor native-image/prompt version mismatch')
                    pool=row['candidates']
                    if config.get('actor_output_limit_variant') or config.get('selector_training_study'):
                        actual = row['actor_meta'].get('request_parameters', {})
                        expected = {'max_tokens': config['actor_max_tokens'], 'n': 1,
                                    'temperature': 0 if strategy == 'greedy' else config['temperature'],
                                    'top_p': config['top_p'], 'top_k': config['top_k'],
                                    'chat_template_kwargs': {'enable_thinking': config['enable_thinking']},
                                    'model': config['models'][actor]['id']}
                        if actual != expected:
                            raise ValueError('Actor generation parameters differ from declared sensitivity study')
                    if len(pool)!=(5 if strategy.endswith('5') else 1):
                        raise ValueError('Wrong candidate count')
                    index=row['selection']-1
                    if not 0<=index<len(pool) or row['action']!=pool[index]['action']:
                        raise ValueError('Executed action differs from selected candidate')
                    if benchmark=='alfworld_text' and obs.images:
                        raise ValueError('Text environment has an artificial image')
                    if not all(Path(p).is_file() for p in obs.images):
                        raise ValueError('Native image is missing')
                    seen_images=max(seen_images,len(obs.images))
                    if strategy in ('gpt5', 'arm5'):
                        meta=row['selector_meta']
                        if strategy == 'gpt5' and meta['model']!=config['teacher_model']:
                            raise ValueError('Mixed teacher models')
                        if meta['prompt_hash']!=json_hash(selection_messages(obs,row['history'],pool)):
                            raise ValueError('Teacher native-image/prompt mismatch')
                        fallbacks+=bool(meta['fallback'])
                    candidates_total+=len(pool)
                    truncated+=row['actor_meta']['finish_reasons'].count('length')
            if trajectory_steps!=summary['steps']:
                raise ValueError('Trajectory is incomplete')
            if context_failure:
                validate_context_terminal(summary, config, last_row)
                if summary['invalid_actions'] != trajectory_invalids:
                    raise ValueError('Invalid-action count differs from context-failure trace')
                context_exhausted+=1
            trajectory_hashes[key]=trajectory_digest.hexdigest()
            steps+=trajectory_steps
    if benchmark=='webshop' and seen_images==0:
        raise ValueError('WebShop smoke never exercised native product-image input')
    return {'benchmark':benchmark,'actor':actor,'seed':seed,'tasks':limit,
            'episodes':limit*len(strategies),'steps':steps,'max_images':seen_images,
            'native_completed':limit*len(strategies)-context_exhausted,
            'context_exhausted':context_exhausted,
            'context_accounting_policy':CONTEXT_POLICY if config.get('output_length_study') or config.get('selector_training_study') else None,
            'candidate_truncation_rate':truncated/candidates_total if candidates_total else None,
            'teacher_fallbacks':fallbacks,'passed':True,'manifest_hash':signature,
            'summary_hashes':summary_hashes,'trajectory_hashes':trajectory_hashes}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--benchmark',required=True)
    p.add_argument('--actor',required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int,default=5)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    config=load_config((root/'configs/experiment.yaml').read_text())
    path=Path(config['storage'])/'runs'/args.tag/args.benchmark/args.actor/'pilot'/str(args.seed)
    result=audit_run(path,args.benchmark,args.actor,args.seed,args.limit,config)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
