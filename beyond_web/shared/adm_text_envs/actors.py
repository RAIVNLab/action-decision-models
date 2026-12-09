"""One interface for the frozen actors of the ALFWorld and WebShop experiments.

Every actor is a chat model behind an OpenAI-compatible endpoint (vLLM). Actors differ only in the `ActorSpec` passed
to `Actor`:

    prompt(obs, history)  -> (prompt text, fallback flag)   how the actor sees the state
    messages(text, obs)   -> chat messages                  how the prompt is sent (text only, or text + images)
    parse(message)        -> candidate dict                 how a reply becomes an action ({'thought', 'action', ...})
    parameters(greedy, seed) -> sampling parameters         model, temperature, top-p, max tokens, seed

Usage is the same for every actor:

    actor = Actor(spec, endpoint)
    candidates, meta = actor.generate(obs, history, count, seeds, greedy)    # all candidates of one step
    text, fallback = actor.prompt(obs, history)                              # or one candidate at a time,
    candidate, choice, data = actor.sample(text, obs, parameters)            # e.g. to checkpoint after each

Specs: `qwen35(config, model, benchmark)` below (Qwen3.5-4B, both environments); the GiGPO actors in
`webshop/adm_webshop/gigpo_actor/actor.py` and `alfworld/gigpo/alf_common.py` (`SPEC` in each). Seeds are chosen by
the calling pipeline, because each pipeline records its own seeding protocol.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from .core import ACTOR_PROMPT_VERSION, actor_prompt, image_data_uri, json_hash, parse_action
from .providers import ProviderError, post_json
from .reference import PROTOCOL, integration


@dataclass(frozen=True)
class ActorSpec:
    name: str
    prompt: Callable
    messages: Callable
    parse: Callable
    parameters: Callable
    prompt_version: str = ''


def text_messages(text, obs):
    """The prompt as a single text-only user message."""
    return [{'role': 'user', 'content': text}]


class Actor:
    def __init__(self, spec, endpoint):
        self.spec, self.endpoint = spec, endpoint.rstrip('/')

    def prompt(self, obs, history):
        return self.spec.prompt(obs, history)

    def payload(self, text, obs, parameters, messages=None, **extra):
        return {**parameters, 'messages': messages or self.spec.messages(text, obs), **extra}

    def sample(self, text, obs, parameters, messages=None, **extra):
        """One request, one candidate. Returns the parsed candidate, the raw choice and the full response."""
        data = post_json(self.endpoint + '/chat/completions', self.payload(text, obs, parameters, messages, **extra))
        if len(data.get('choices', [])) != 1:
            raise ProviderError('Actor candidate count mismatch')
        choice = data['choices'][0]
        return self.spec.parse(choice['message']), choice, data

    def generate(self, obs, history, count, seeds, greedy=False, return_token_ids=False):
        """`count` candidates for one step, one request per seed, sent concurrently."""
        assert len(seeds) == count
        text, _ = self.prompt(obs, history)
        messages = self.spec.messages(text, obs)
        extra = {'return_token_ids': True} if return_token_ids else {}
        start = time.monotonic()
        workers = min(count, max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(
                lambda seed: self.sample(text, obs, self.spec.parameters(greedy, seed), messages, **extra), seeds))
        candidates = [r[0] for r in results]
        choices = [r[1] for r in results]
        responses = [r[2] for r in results]
        token_record = {}
        if return_token_ids:
            outputs = [choice.get('token_ids') for choice in choices]
            prefixes = [data.get('prompt_token_ids') for data in responses]

            def valid_ids(ids):
                return isinstance(ids, list) and bool(ids) and all(type(x) is int and x >= 0 for x in ids)
            if not all(valid_ids(ids) for ids in outputs + prefixes):
                raise ProviderError('Exact actor token logging requested but token IDs missing or invalid')
            if any(ids != prefixes[0] for ids in prefixes[1:]):
                raise ProviderError('Actor candidates have different prompt token IDs')
            token_record = {
                'output_token_ids': outputs, 'prompt_token_ids': prefixes[0],
                'token_ids_provenance': 'vllm-return-token-ids-exact-v1',
                'stop_reasons': [choice.get('stop_reason') for choice in choices],
                'reasoning_text': [choice['message'].get('reasoning_content') or
                                   choice['message'].get('reasoning') for choice in choices],
            }
        request = self.payload(text, obs, self.spec.parameters(greedy, seeds[0]), messages, **extra)
        return candidates, {
            **token_record,
            'raw': [choice['message'].get('content') or '' for choice in choices],
            'usage_by_candidate': [data.get('usage', {}) for data in responses],
            'latency_seconds': time.monotonic() - start, 'candidate_seeds': list(seeds),
            'finish_reasons': [choice.get('finish_reason') for choice in choices],
            'model': [data.get('model') for data in responses], 'protocol': PROTOCOL,
            'prompt_version': self.spec.prompt_version, 'prompt_hash': json_hash(request['messages']),
            'request_parameters': {k: v for k, v in request.items() if k not in ('messages', 'seed')},
        }


def qwen35(config, model, benchmark):
    """Qwen3.5-4B: native-command prompt, text plus any observation images, thinking per `config`."""
    def prompt(obs, history):
        return actor_prompt(obs, history, benchmark), False

    def messages(text, obs):
        content = [{'type': 'text', 'text': text}]
        content += [{'type': 'image_url', 'image_url': {'url': image_data_uri(p)}} for p in obs.images]
        return [{'role': 'user', 'content': content}]

    def parse(message):
        candidate = integration.split_response(message.get('content') or '')
        separate_thought = message.get('reasoning_content') or message.get('reasoning')
        if separate_thought and not candidate['thought']:
            candidate['thought'] = separate_thought
        # Native environment formatting only; never repair or resample.
        candidate['action'] = parse_action(candidate['action'])
        return candidate

    def parameters(greedy, seed):
        return {'model': model, 'n': 1, 'temperature': 0 if greedy else config['temperature'],
                'top_p': config['top_p'], 'top_k': config['top_k'], 'max_tokens': config['actor_max_tokens'],
                'chat_template_kwargs': {'enable_thinking': config['enable_thinking']}, 'seed': seed}

    return ActorSpec('qwen35', prompt, messages, parse, parameters, ACTOR_PROMPT_VERSION)


def qwen35_seeds(seed, obs, history, count):
    """The Qwen3.5-4B pipeline's candidate seeds: one per candidate, from the step seed, task and step."""
    return [integration.candidate_seed(seed, obs.task, len(history), i) for i in range(count)]
