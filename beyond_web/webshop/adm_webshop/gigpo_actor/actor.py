"""The frozen GiGPO WebShop actor: pinned weights, public verl-agent prompt, strict action parser, text-only
observations. Used by `../greedy_sol` and `../training`."""
from adm_text_envs.runtime import resolve_path, ARTIFACTS, evaluation_run
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
from adm_text_envs.layout import CORE as ROOT, source, relname
sys.path.insert(0, str(ROOT))
from adm_text_envs.adm_training.common import digest, read, save, compute_only
from adm_text_envs.actors import ActorSpec, text_messages
from adm_text_envs.core import Observation, json_hash
from adm_text_envs.reference import integration
from adm_text_envs.environments import WebShop

# Download and checksum receipts of the pinned weights (weights.py).
RUN = ARTIFACTS / 'gigpo-actor'
ASSETS = Path(resolve_path('${ADM_ASSETS}'))
STORE = ASSETS / 'models/actor-screening'
OFFICIAL = evaluation_run('official')
TERMINAL = {'completed', 'context_exhausted'}
# Kept as a one-entry mapping: the frozen studies record it as study['models']['gigpo'].
MODELS = {
    'gigpo': {'id': 'langfeng01/GiGPO-Qwen2.5-7B-Instruct-WebShop', 'path': str(STORE/'gigpo'),
              'revision': '8e58a29cdbad307671427340b1fe06a15ce05eeb', 'thinking': False,
              'skills': False, 'memory_fraction': .60},
}


def source_hashes():
    files = sorted(HERE.glob('*.py')) + [HERE/'job.sh'] + sorted(p for p in (HERE/'upstream').iterdir() if p.is_file())
    files += [source('adm_text_envs/environments.py'), source('adm_text_envs/providers.py'), source('adm_text_envs/actors.py'),
              source('adm_text_envs/jobs/iterative_job.py'), source('adm_text_envs/jobs/output_length_job.py')]
    return {relname(p): digest(p) for p in files}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PROMPTS = load_module('gigpo_public_prompts', HERE/'upstream/prompts.py')


def text_observation(self, text):
    """Native visible text only. No image downloads or hidden goal fields."""
    parts = text.split(' [SEP] ')
    try:
        index = parts.index(self.env.instruction_text)
        text = ' [SEP] '.join(repr(p) for p in parts[index+1:])
    except ValueError:
        pass
    available = self.env.get_available_actions()
    actions = ['search[<your query>]'] if available['has_search_bar'] else []
    actions += [f'click[{x}]' for x in available['clickables']]
    return Observation(self.env.instruction_text, text, [], actions)


def environment():
    WebShop.observation = text_observation
    env = WebShop(ROOT, ASSETS, 30)
    env.env.observation_mode = 'text'
    return env


def prompt(obs, history):
    recent = history[-2:]
    context = '\n'.join(f"[Observation {len(history)-len(recent)+i+1}: '{r['observation']['text']}', Action {len(history)-len(recent)+i+1}: '{r['action']}']"
                        for i, r in enumerate(recent))
    values = dict(task_description=obs.task, current_observation=obs.text,
                  available_actions='\n'.join(repr(a)+',' for a in obs.actions),
                  step_count=len(history), history_length=len(recent), action_history=context,
                  current_step=len(history)+1)
    template = PROMPTS.WEBSHOP_TEMPLATE if history else PROMPTS.WEBSHOP_TEMPLATE_NO_HIS
    result = template.format(**values)
    fallback = len(result) > 13000
    if fallback:
        result = PROMPTS.WEBSHOP_TEMPLATE_NO_HIS.format(**values)
    return result, fallback


def parse_action(content):
    """One explicit action outside reasoning. Never repair or resample outputs."""
    if '</think>' in content:
        content = content.rsplit('</think>', 1)[1]
    stripped = re.sub(r'<think>.*?</think>', '', content, flags=re.S)
    # An unfinished reasoning block does not contain an executable action.
    if '<think>' in stripped:
        return '', False
    matches = re.findall(r'<action>\s*((?:search|click)\[[^\n]*?\])\s*</action>', stripped, re.S)
    if len(matches) != 1:
        return '', False
    return matches[0], True


def signature(obs):
    return json_hash(obs.to_dict())


def candidate(content):
    action, parsed = parse_action(content)
    thought = integration.split_response(content)['thought']
    return {'thought':thought, 'action':action, 'parsed':parsed, 'raw':content}


def parameters(greedy, seed):
    return {'model':MODELS['gigpo']['id'], 'temperature':0 if greedy else .7,
            'top_p':1 if greedy else .9, 'top_k':-1, 'n':1,
            'max_tokens':4096, 'seed':seed}


# The shared actor interface (adm_text_envs.actors): only these inputs differ from the Qwen3.5-4B actor.
SPEC = ActorSpec('gigpo-webshop', prompt, text_messages, lambda message: candidate(message.get('content') or ''),
                 parameters)
