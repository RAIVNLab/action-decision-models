"""Start the tokenizer reply loop before SGLang's read-only server-info request.

The installed package is never edited. This process-local startup repair adds no
generation request and delegates unchanged actor arguments to sglang.launch_server.
"""
from functools import wraps
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time

import importlib.util
PACKAGE = Path(importlib.util.find_spec('sglang').origin).parent  # located without importing SGLang
RUN = Path(os.environ['FAST1K_JOB_ROOT'])
PINNED = {
    'srt/managers/tokenizer_manager.py': '9060bd1c48be3d489c4798e26893d8e80264abb0d8181f256e93b996bc60ea99',
    'srt/managers/tokenizer_communicator_mixin.py': '44e09f2f36a60709cdee1b02607a5e7f17c0cbc82060a95ade2a4703fd589245',
    'srt/entrypoints/http_server.py': 'd2a94d0cbcd02f621f278b9d0c669f077673452ac489907c27a7271b3d47d773',
    'launch_server.py': '2c731de4c41edadf059340e3847f293d8f3c10d56f55c3eba9ce4efa05000bff',
    'srt/layers/sampler.py': '29ad1d1ef898f41a606cfbd510a46170dec8cdf68afcf9c529cb50c09ee2460e',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_sources():
    refs = []
    for relative, expected in PINNED.items():
        path = PACKAGE / relative
        actual = sha(path)
        if actual != expected:
            raise ValueError('Installed startup/sampler source changed: ' + str(path))
        refs.append(dict(path=str(path), sha256=actual))
    return refs


def original_method_ast():
    """Read the actual pinned implementation without importing torch or SGLang."""
    path = PACKAGE / 'srt/managers/tokenizer_communicator_mixin.py'
    body = path.read_text()
    tree = ast.parse(body)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TokenizerCommunicatorMixin')
    node = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'get_internal_state')
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    if any(isinstance(n.func, ast.Attribute) and n.func.attr == 'auto_create_handle_loop' for n in calls):
        raise ValueError('Installed implementation already starts loop; review repair again')
    if not any(isinstance(n.func, ast.Attribute) and n.func.attr == 'get_internal_state_communicator' for n in calls):
        raise ValueError('Installed internal-state implementation changed')
    segment = ast.get_source_segment(body, node)
    return node, dict(path=str(path), lineno=node.lineno, source_sha256=hashlib.sha256(segment.encode()).hexdigest())


def install_reply_loop_start(manager_class):
    """Idempotent installation; original method and exceptions remain unchanged."""
    original = manager_class.get_internal_state
    if getattr(original, '_arm_reply_loop_start_v1', False):
        return original._arm_original_get_internal_state

    @wraps(original)
    async def get_internal_state(self, *args, **kwargs):
        self.auto_create_handle_loop()
        return await original(self, *args, **kwargs)

    get_internal_state._arm_reply_loop_start_v1 = True
    get_internal_state._arm_original_get_internal_state = original
    manager_class.get_internal_state = get_internal_state
    return original


def main():
    # Check the job and immutable proof target before loading the heavy package.
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit():
        raise ValueError('Bootstrap requires its approved Slurm job')
    journal = RUN / 'scheduler-attempts' / job
    if not journal.is_dir():
        raise ValueError('Controller-owned attempt journal is missing')
    replica = os.environ.get('ADM_ACTOR_REPLICA', '')
    plan=json.loads((RUN/'plan.json').read_text());count=plan['resources']['sft_replicas']
    if type(count) is not int or count not in (1,2,4) or plan['resources']['gpus']!=count or not replica.isdecimal() or not 0<=int(replica)<count:
        raise ValueError('Expected an actor replica within the exact approved GPU profile')
    proof = journal / f'actor-{replica}-startup-repair.json'
    if proof.exists():
        raise ValueError('Preserve prior actor bootstrap; duplicate launch forbidden')
    sources = checked_sources()
    _, method_ref = original_method_ast()
    args = list(sys.argv[1:])
    if '--skip-server-warmup' not in args:
        raise ValueError('Zero-generation startup requires skipped warmup')

    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    original = install_reply_loop_start(TokenizerManager)
    if Path(inspect.getsourcefile(original)).resolve() != (PACKAGE / 'srt/managers/tokenizer_communicator_mixin.py').resolve():
        raise ValueError('Imported original method does not match pinned module')
    receipt = dict(schema='confidence_replay_actor_startup_repair_v1', job_id=job,
        epoch=time.time(), actor_pid=os.getpid(), repair='start_reply_loop_before_original_get_internal_state',
        process_local_only=True, installed_package_unchanged=True, generation_requests_added=0,
        original_method=method_ref, installed_sources=sources,
        bootstrap=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        launch_module='sglang.launch_server', launch_arguments=args,
        skip_server_warmup=True, scientific_settings_changed=False, actor_replica=int(replica), actor_replicas=count, tensor_parallel=1)
    with proof.open('x') as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    runpy.run_module('sglang.launch_server', run_name='__main__')


if __name__ == '__main__':
    main()
