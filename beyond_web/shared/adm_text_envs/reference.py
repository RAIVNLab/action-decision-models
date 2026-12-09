"""Pinned upstream ADM rendering, with explicit native-observation adaptation.

No private frontier_arbiter replacement is claimed. The public inference builder
is the common renderer for new labels, training examples, and deployment.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from .core import ACTOR_PROMPT_VERSION, image_data_uri

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT.parents[1] / 'web'  # this repository's web harness
REFERENCE_HASH = '043ab7e98127f07ccd76b0eb736837f8a089c1328fa211c4ca4c20d771a7751c'
PROTOCOL = 'upstream-public-native-v3'


def _load(name, path, expected):
    if expected is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Pinned ADM source changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Was OpenWebRL@134f064 openwebrl/arm_inference.py; web/openwebrl/adm/inference.py keeps its CANONICAL_FLAGS and
# selection_messages unchanged and only adds opt-in features.
integration = _load('adm_inference_reference', WEB / 'openwebrl/adm/inference.py', None)
upstream = _load('adm_selection_prompt_reference', WEB / 'openwebrl/adm/selection_prompt.py', REFERENCE_HASH)


def canonical_selection(task, url, history, candidates, image_bytes):
    # Override ambient ablation flags: a shell must not silently change a study.
    os.environ.update(integration.CANONICAL_FLAGS)
    return integration.selection_messages(upstream.build_catts_vision_prompt_v2,
                                           task, url, history, candidates, image_bytes)


def native_context(obs):
    text = '\n#### Native observation ####\n' + obs.text
    if obs.actions:
        text += '\nAvailable interface actions:\n' + '\n'.join(obs.actions)
    return text + '\n\n'


def _native_blocks(messages, obs):
    """Only replace the screenshot slot and insert public native text before it.

    Zero images for native text; one real frame for THOR; all current product
    images for WebShop. No synthetic/blank screenshot, overlays or hidden info.
    """
    messages = copy.deepcopy(messages)
    blocks = messages[1]['content']
    blocks[0]['text'] += native_context(obs)
    image_blocks = [{'type': 'image_url', 'image_url': {'url': image_data_uri(path)}}
                    for path in obs.images]
    messages[1]['content'] = [blocks[0], *image_blocks, *blocks[2:]]
    return messages


def selection_messages(obs, history, candidates):
    messages = canonical_selection(obs.task, obs.url, history, candidates, b'')
    return _native_blocks(messages, obs)


def sharegpt_messages(messages):
    """Preserve system role, exact text blocks and the image positions."""
    converted = copy.deepcopy(messages)
    for message in converted:
        if isinstance(message['content'], list):
            message['content'] = ''.join('<image>' if b['type'] == 'image_url' else b['text']
                                         for b in message['content'])
    return converted


def teacher_payload(config, messages):
    # Exact public GPT branch / original batch builder sampling settings:
    # Chat Completions, 2048 completion tokens, no forced JSON grammar,
    # temperature or reasoning_effort override.
    return {'model': config['teacher_model'], 'messages': messages,
            'max_completion_tokens': config['teacher_max_output_tokens']}


def validate_method(config):
    expected = {'protocol_version': 3, 'candidate_count': 5, 'temperature': .7,
                'top_p': .9, 'top_k': -1, 'actor_max_tokens': 1024,
                'enable_thinking': True, 'teacher_max_output_tokens': 2048}
    variant = config.get('actor_output_limit_variant')
    if variant is not None:
        if variant != 'output2048-v1':
            raise ValueError('Unknown output-length variant')
        expected.update(protocol_version=4, actor_max_tokens=2048)
    expected['actor_prompt_version'] = ACTOR_PROMPT_VERSION
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Method mismatch: {key} must be {value!r}')
    if 'teacher_reasoning_effort' in config:
        raise ValueError('Upstream GPT branch does not override reasoning effort')
