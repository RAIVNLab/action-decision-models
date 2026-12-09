"""Prepare and train the iterative selector with the pinned LLaMA-Factory.

Run only in a compute allocation. Every image-expanded example is checked
against the actual LLaMA-Factory encoder before training can start.
"""
from adm_text_envs.config import load_config
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/LLaMA-Factory/src'))
from adm_text_envs.core import stable_seed
from adm_text_envs.iterative_data import convert, select_records, write_datasets, require_data_plan
from adm_text_envs.jobs.native_training_images import native_config, CONFIG_KEY


def git_revision(repository):
    """Read the pinned local checkout without requiring git in the container."""
    git_dir = Path(repository) / '.git'
    head = (git_dir / 'HEAD').read_text().strip()
    if head.startswith('ref: '):
        ref = head[5:]
        if (git_dir / ref).exists():
            head = (git_dir / ref).read_text().strip()
        else:
            refs = (git_dir / 'packed-refs').read_text().splitlines()
            head = next(line.split()[0] for line in refs if line.endswith(' ' + ref))
    if len(head) != 40 or any(c not in '0123456789abcdef' for c in head):
        raise ValueError('Invalid pinned checkout revision')
    return head


def read_rows(directory):
    for summary in sorted(directory.glob('*/*/*.summary.json')):
        result = json.loads(summary.read_text())
        if result['status'] not in ('completed', 'context_exhausted'):
            continue
        for line in Path(result['trajectory']).read_text().splitlines():
            yield json.loads(line)


def training_config(study, dataset, output, stage, previous=None, reference=None, smoke=False):
    cfg = dict(study['training'])
    if study.get('image_processing_policy'):
        cfg[CONFIG_KEY] = study['image_processing_policy']
    cfg.update(model_name_or_path=study['student_model'], stage=stage,
               dataset_dir=str(dataset), dataset=stage + '_train',
               eval_dataset=stage + '_development', output_dir=str(output),
               cutoff_len=study['training_cutoff_len'], overwrite_output_dir=False)
    cfg.update(study['initial_sft' if previous is None else 'refresh_dpo' if stage == 'dpo' else 'refresh_sft_control'])
    if previous:
        cfg['adapter_name_or_path'] = str(previous)
        cfg['create_new_adapter'] = False
    if stage == 'dpo':
        if not reference:
            raise ValueError('DPO requires an explicit frozen SFT reference adapter')
        # Do not use adapter-disabled raw Qwen as the implicit reference.
        cfg.update(ref_model=study['student_model'], ref_model_adapters=str(reference))
    if smoke:
        cfg.update(max_steps=3, gradient_accumulation_steps=1, logging_steps=1,
                   save_steps=3, do_eval=False, eval_strategy='no')
        cfg.pop('eval_dataset', None)
    checkpoints = sorted(output.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1])) if output.exists() else []
    if checkpoints:
        cfg['resume_from_checkpoint'] = str(checkpoints[-1])
    return cfg


def encoding_audit(config, report_path, parity_examples=3):
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.data.processor.pairwise import PairwiseDatasetProcessor
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    image_policy = config.get(CONFIG_KEY)
    config = native_config(config)
    model_args, data_args, _, _, _ = get_train_args(config)
    module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(module['tokenizer'], data_args)
    unbounded = copy.deepcopy(data_args)
    unbounded.cutoff_len = 262144
    cls = PairwiseDatasetProcessor if config['stage'] == 'dpo' else SupervisedDatasetProcessor
    limited = cls(template, module['tokenizer'], module['processor'], data_args)
    full = cls(template, module['tokenizer'], module['processor'], unbounded)
    report = {'passed': False, 'stage': config['stage'], 'examples': 0,
              'image_processing_policy': image_policy,
              'maximum_tokens': 0, 'image_counts': {}, 'deployment_prefix_checks': 0,
              'cutoff_len': data_args.cutoff_len, 'files_sha256': {}}
    for name in [config['dataset']] + ([config['eval_dataset']] if config.get('eval_dataset') else []):
        path = Path(config['dataset_dir']) / (name + '.json')
        report['files_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = json.loads(path.read_text())
        for row in rows:
            messages = row['messages']
            system = messages[0]['content'] if messages[0]['role'] == 'system' else ''
            start = 1 if system else 0
            if config['stage'] == 'dpo':
                prompt, responses = messages[start:], [row['chosen'], row['rejected']]
            else:
                prompt, responses = messages[start:-1], messages[-1:]
            arguments = (prompt, responses, system, None, row['images'], [], [])
            expected = full._encode_data_example(*arguments)
            actual = limited._encode_data_example(*arguments)
            if actual != expected:
                raise ValueError('Image-expanded input would be truncated; use a new protocol version')
            length = max(len(actual[i]) for i in (0, 2)) if config['stage'] == 'dpo' else len(actual[0])
            report['maximum_tokens'] = max(report['maximum_tokens'], length)
            image_count = len(row['images'])
            report['image_counts'][str(image_count)] = report['image_counts'].get(str(image_count), 0) + 1
            report['examples'] += 1
            # Check every native shape against the explicit serving limits.
            chat = []
            image_index = 0
            for m in messages[:start] + prompt:
                if '<image>' not in m['content']:
                    chat.append(m)
                    continue
                parts, blocks = m['content'].split('<image>'), []
                for index, part in enumerate(parts):
                    if part:
                        blocks.append({'type': 'text', 'text': part})
                    if index < len(parts) - 1:
                        blocks.append({'type': 'image', 'image': row['images'][image_index]})
                        image_index += 1
                chat.append({'role': m['role'], 'content': blocks})
            if image_index != image_count:
                raise ValueError('Image placeholders and native image count disagree')
            processor = module['processor'] if image_count else module['tokenizer']
            deployment = processor.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True,
                **({'processor_kwargs': {'min_pixels': config['image_min_pixels'],
                    'max_pixels': config['image_max_pixels']}} if image_count else {}))
            ids = deployment['input_ids']
            if hasattr(ids, 'tolist'):
                ids = ids.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            source = [token for token, label in zip(actual[0], actual[1]) if label == -100]
            if source != ids:
                difference = next((i for i, (a, b) in enumerate(zip(source, ids)) if a != b), min(len(source), len(ids)))
                raise ValueError(f'Train/deployment prefix mismatch at token {difference}: {len(source)} vs {len(ids)}')
            report['deployment_prefix_checks'] += 1
    report['passed'] = True
    report_path.write_text(json.dumps(report, indent=2))
    return report


def prepare_encoding(config, dataset):
    """Audit and tokenize on CPUs before reserving a training GPU."""
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer

    config = dict(config, use_cpu=True, bf16=False, fp16=False)
    audit_path = dataset / (config['stage'] + '-encoding-audit.json')
    audit = encoding_audit(config, audit_path)
    config = native_config(config)
    model_args, data_args, train_args, _, _ = get_train_args(config)
    module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(module['tokenizer'], data_args)
    encoded = get_dataset(template, model_args, data_args, train_args,
                          stage='rm' if config['stage'] == 'dpo' else 'sft', **module)
    train_count = len(json.loads((dataset / (config['dataset'] + '.json')).read_text()))
    if len(encoded['train_dataset']) != train_count:
        raise ValueError('Tokenizer dropped training records')
    audit['tokenized_path'] = config['tokenized_path']
    audit_path.write_text(json.dumps(audit, indent=2))


def fit(config, report_dir, prepared_audit=None):
    report_dir.mkdir(parents=True, exist_ok=True)
    if prepared_audit:
        audit = json.loads(prepared_audit.read_text())
        if not audit['passed'] or audit['cutoff_len'] != config['cutoff_len']:
            raise ValueError('Prepared encoding audit does not match training')
        if audit.get('image_processing_policy') != config.get(CONFIG_KEY):
            raise ValueError('Prepared image processing policy does not match training')
        for name, digest in audit['files_sha256'].items():
            if hashlib.sha256((Path(config['dataset_dir']) / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Dataset changed after CPU encoding audit')
        if not Path(config['tokenized_path']).is_dir() or audit['tokenized_path'] != config['tokenized_path']:
            raise ValueError('Missing prepared tokenized dataset')
        (report_dir / (config['stage'] + '-encoding-audit.json')).write_text(json.dumps(audit, indent=2))
    else:
        audit = encoding_audit(config, report_dir / (config['stage'] + '-encoding-audit.json'))
    immutable = {}
    for key in ['adapter_name_or_path', 'ref_model_adapters']:
        if config.get(key):
            path = Path(config[key]) / 'adapter_model.safetensors'
            immutable[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    config_path = report_dir / (config['stage'] + '-training.yaml')
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    with (report_dir / (config['stage'] + '-training.log')).open('w') as log:
        subprocess.run([sys.executable, str(ROOT / 'adm_text_envs/jobs/native_training_entry.py'), str(config_path)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    state = json.loads((Path(config['output_dir']) / 'trainer_state.json').read_text())
    losses = [r['loss'] for r in state['log_history'] if 'loss' in r]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise RuntimeError('No finite optimizer-step evidence')
    adapter = Path(config['output_dir']) / 'adapter_model.safetensors'
    if not adapter.exists():
        raise RuntimeError('No trained adapter was saved')
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in immutable.items()):
        raise RuntimeError('Training mutated a previous or reference checkpoint')
    result = {'global_step': state['global_step'], 'losses': losses, 'adapter': str(adapter),
              'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(), 'encoding_audit': audit}
    (report_dir / (config['stage'] + '-result.json')).write_text(json.dumps(result, indent=2))
    print(json.dumps({'stage': config['stage'], 'global_step': result['global_step'], 'output': config['output_dir']}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['smoke', 'smoke-prepare', 'prepare', 'fit'])
    p.add_argument('--config', type=Path, default=ROOT / 'configs/iterative_adm.yaml')
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--stage', choices=['sft', 'dpo'], default='sft')
    p.add_argument('--previous', type=Path)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Data preprocessing/training requires a Slurm compute allocation')
    study = load_config(args.config.read_text())
    require_data_plan(study)
    root = Path(study['artifact_root']) / study['study_id']
    revision = git_revision(ROOT / 'vendor/LLaMA-Factory')
    if revision != study['llamafactory_commit']:
        raise ValueError('LLaMA-Factory revision mismatch')
    if args.command in ('smoke', 'smoke-prepare'):
        smoke_root = root / 'training-smoke'
        records = []
        for row in read_rows(root / 'probes/round0'):
            record = convert(row, study)
            if record:
                records.append(record)
        if {r['benchmark'] for r in records} != set(study['benchmarks']):
            raise RuntimeError('Need genuine probe examples from every selected benchmark')
        if not all(r['sft']['images'] for r in records if r['benchmark'] != 'alfworld_text'):
            raise RuntimeError('Visual probes must exercise actual native images')
        dataset = smoke_root / 'dataset'
        write_datasets(records, dataset)
        sft_output = smoke_root / 'sft'
        if args.command == 'smoke-prepare':
            for stage in ['sft', 'dpo']:
                cfg = training_config(study, dataset, smoke_root / stage, stage,
                                      sft_output if stage == 'dpo' else None,
                                      sft_output if stage == 'dpo' else None, smoke=True)
                cfg['tokenized_path'] = str(dataset / ('tokenized-' + stage))
                prepare_encoding(cfg, dataset)
            return
        result = fit(training_config(study, dataset, sft_output, 'sft', smoke=True), smoke_root / 'sft-report')
        if result['global_step'] != 3:
            raise RuntimeError('SFT smoke did not perform three steps')
        before = result['adapter_sha256']
        result = fit(training_config(study, dataset, smoke_root / 'dpo', 'dpo', sft_output, sft_output, smoke=True), smoke_root / 'dpo-report')
        if result['global_step'] != 3 or hashlib.sha256((sft_output / 'adapter_model.safetensors').read_bytes()).hexdigest() != before:
            raise RuntimeError('DPO smoke failed or mutated its SFT reference')
        (smoke_root / 'passed.json').write_text(json.dumps({'passed': True, 'scope': 'Functional checks only; never evaluation results or initial training weights'}))
        return
    dataset = root / 'datasets' / f'round{args.round}'
    previous = args.previous
    if args.round and previous is None:
        previous = root / 'checkpoints' / ('round0-sft' if args.round == 1 else f'round{args.round-1}-dpo')
    if args.command == 'fit':
        if not (root / 'preflight-passed.json').exists():
            raise RuntimeError('Native collection/SFT/DPO/deployment preflight has not passed')
        if args.round == 0 and args.stage != 'sft':
            raise ValueError('Round zero must use supervised selection training')
        output = root / 'checkpoints' / f'round{args.round}-{args.stage}'
        reference = root / 'checkpoints/round0-sft' if args.stage == 'dpo' else None
        config = training_config(study, dataset, output, args.stage, previous, reference)
        config['tokenized_path'] = str(dataset / ('tokenized-' + args.stage))
        fit(config, root / 'training-reports' / f'round{args.round}-{args.stage}',
            dataset / (args.stage + '-encoding-audit.json'))
        return
    collection = root / 'collection' / f'round{args.round}'
    records = select_records(read_rows(collection), study, args.round)
    if args.round:
        prior = json.loads((root / 'datasets/round0/records.json').read_text())
        dev = [r for r in prior if r['partition'] == 'development']
        replay = [r for r in prior if r['partition'] == 'train']
        count = round(study['refresh_states_per_environment'] * study['replay_fraction'] / (1 - study['replay_fraction']))
        for benchmark in study['benchmarks']:
            candidates = [r for r in replay if r['benchmark'] == benchmark]
            candidates.sort(key=lambda r: stable_seed(study['seed'], args.round, r['id'], 'replay'))
            records += candidates[:count]
        records += dev
    counts = {}
    for r in records:
        key = (r['partition'], r['benchmark'], r['round'])
        counts[key] = counts.get(key, 0) + 1
    for benchmark in study['benchmarks']:
        target = study['initial_states_per_environment'] if args.round == 0 else study['refresh_states_per_environment']
        if counts.get(('train', benchmark, args.round), 0) < target:
            raise ValueError('Collection incomplete: ' + benchmark)
        if counts.get(('development', benchmark, 0), 0) < study['development_states_per_environment']:
            raise ValueError('Development coverage incomplete: ' + benchmark)
    write_datasets(records, dataset)
    (dataset / 'records.json').write_text(json.dumps(records))
    for stage in (['sft'] if args.round == 0 else ['sft', 'dpo']):
        output = root / 'checkpoints' / f'round{args.round}-{stage}'
        reference = root / 'checkpoints/round0-sft' if stage == 'dpo' else None
        config = training_config(study, dataset, output, stage, previous, reference)
        config['tokenized_path'] = str(dataset / ('tokenized-' + stage))
        prepare_encoding(config, dataset)


if __name__ == '__main__':
    main()
