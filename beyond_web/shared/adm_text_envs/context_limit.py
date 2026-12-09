"""Explicit accounting for exhaustion of the fixed actor context budget."""
import hashlib
import json
import os
from pathlib import Path
import re


CONTEXT_POLICY = 'fixed-actor-context-failure-v1'


def parse_context_error(message):
    """Recognize the specific vLLM length error, not arbitrary HTTP 400 errors."""
    match = re.search(
        r"maximum context length is (\d+) tokens\. However, you requested "
        r"(\d+) output tokens and your prompt contains (?:at least )?(\d+) input tokens",
        message)
    if not match:
        return None
    limit, output, prompt = map(int, match.groups())
    if min(limit, output, prompt) <= 0 or prompt + output <= limit:
        return None
    return {'context_limit': limit, 'requested_output_tokens': output,
            'prompt_tokens_lower_bound': prompt}


def context_terminal_fields(details, config, reward, steps, invalids, costs):
    """Keep the failed task in the denominator without claiming native completion."""
    if (config.get('actor_output_limit_variant') != 'output2048-v1' or
        not config.get('output_length_study') or
        details['context_limit'] != config['actor_context_tokens'] or
        details['requested_output_tokens'] != config['actor_max_tokens'] or
        details['prompt_tokens_lower_bound'] + details['requested_output_tokens'] <= details['context_limit']):
        raise ValueError('Context failure does not match the bounded diagnostic')
    return {'status': 'context_exhausted', 'termination_reason': 'actor_context_exhausted',
            'context_accounting_policy': CONTEXT_POLICY, 'context_error': details,
            'native_done': False, 'success': False, 'reward': reward, 'steps': steps,
            'invalid_actions': invalids, 'charged_usd': costs, 'reached_step_limit': False}


def validate_context_terminal(summary, config, last_row):
    expected = context_terminal_fields(summary['context_error'], config,
        last_row['reward'] if last_row else 0.0, summary['steps'],
        summary['invalid_actions'], summary['charged_usd'])
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError('Invalid context-exhaustion accounting')
    if (last_row and (last_row['done'] or last_row['diagnostics'].get('success'))) or (
        summary['steps'] >= config['benchmarks'][summary['benchmark']]['max_steps']):
        raise ValueError('Context exhaustion cannot replace native termination or the step limit')


def recover_context_summary(path, config, signature):
    """Reclassify a recorded deterministic rejection; preserve its original bytes."""
    path = Path(path)
    original_bytes = path.read_bytes()
    summary = json.loads(original_bytes)
    if summary['status'] != 'infrastructure_error' or not summary.get('error', '').startswith('HTTP 400:'):
        raise ValueError('Recovery requires the original explicit HTTP 400 failure')
    details = parse_context_error(summary['error'])
    if not details or summary['manifest_hash'] != signature:
        raise ValueError('Recovery context evidence or manifest mismatch')
    last_row, steps, invalids, candidates, truncated, selected_truncated = None, 0, 0, 0, 0, 0
    digest = hashlib.sha256()
    with Path(summary['trajectory']).open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            pool = row['candidates']
            index = row['selection'] - 1
            if (row['manifest_hash'] != signature or row['task_id'] != summary['task_id'] or
                row['strategy'] != summary['strategy'] or row['step'] != steps or
                row['done'] or row['diagnostics'].get('success') or
                not 0 <= index < len(pool) or row['action'] != pool[index]['action'] or
                len(pool) != (5 if summary['strategy'].endswith('5') else 1) or
                row['actor_meta']['request_parameters']['max_tokens'] != config['actor_max_tokens']):
                raise ValueError('Recovery trace is inconsistent or already terminated')
            steps += 1
            invalids += bool(row['diagnostics'].get('invalid'))
            candidates += len(pool)
            truncated += row['actor_meta']['finish_reasons'].count('length')
            selected_truncated += row['actor_meta']['finish_reasons'][index] == 'length'
            last_row = row
    counts = {'steps': steps, 'candidate_count': candidates, 'truncated_candidates': truncated,
              'selected_truncated_actions': selected_truncated}
    if any(summary[key] != value for key, value in counts.items()):
        raise ValueError('Recovery trace counters differ from the failed attempt')
    summary.update(context_terminal_fields(details, config, last_row['reward'] if last_row else 0.0,
                                          steps, invalids, summary['charged_usd']))
    validate_context_terminal(summary, config, last_row)
    backup = path.with_name(path.name.replace('.summary.json', '.failed-attempt.json'))
    if backup.exists() and backup.read_bytes() != original_bytes:
        raise ValueError('Existing recovery source differs; refusing overwrite')
    if not backup.exists():
        backup.write_bytes(original_bytes)
    summary['recovered_from_context_error'] = {
        'original_summary': str(backup), 'original_sha256': hashlib.sha256(original_bytes).hexdigest(),
        'trajectory_sha256': digest.hexdigest(), 'recovery_job_id': os.environ.get('SLURM_JOB_ID')}
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    temporary.replace(path)
    return summary
