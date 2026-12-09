"""Run paired task manifests and checkpoint each completed episode."""
from adm_text_envs.config import load_config
import argparse
import hashlib
import json
import os
import random
import time
import traceback
from pathlib import Path

import yaml

from .core import PROMPT_VERSION, append_jsonl, json_hash, stable_seed
from .environments import alf_task_manifest, make_environment
from .actors import Actor, qwen35, qwen35_seeds
from .providers import GPTSelector, LocalSelector, ContextWindowExceeded
from .context_limit import context_terminal_fields, validate_context_terminal
from .reference import validate_method
from .reuse import audited_source, reused_summary


def validate_run_request(benchmark, split, tag, phase):
    if tag in ('smoke', 'pilot', 'smoke-v2', 'pilot-v2'):
        raise ValueError('Legacy results are read-only; use a new v3 run tag')
    if (phase in ('smoke', 'pilot') or tag.startswith(('smoke', 'pilot'))) and split != 'pilot':
        raise ValueError('Smoke/pilot must use reserved training tasks (--split pilot)')
    if phase == 'collection' and split != 'train':
        raise ValueError('Collection requires --split train')
    held_out = {'webshop': {'test', 'dev'}, 'alfworld_text': {'valid_seen', 'valid_unseen'}}[benchmark]
    if phase == 'evaluation' and split not in held_out:
        raise ValueError('Evaluation requires an official held-out split')
    if split in held_out and phase != 'evaluation':
        raise ValueError('Official held-out tasks require explicit --phase evaluation')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=["alfworld_text", "webshop"], required=True)
    p.add_argument("--actor", choices=["qwen3_text", "qwen3_vl", "qwen35"], required=True)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--split", default="pilot")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategies", nargs="+", default=["greedy", "sample", "random5", "gpt5"],
                   choices=["greedy", "sample", "random5", "gpt5", "arm5"])
    p.add_argument("--tag")
    p.add_argument("--phase", choices=['smoke', 'pilot', 'collection', 'evaluation'], default='pilot')
    p.add_argument("--selector-endpoint")
    p.add_argument("--selector-model")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument('--output-length-study', type=Path)
    p.add_argument('--selector-study', type=Path)
    p.add_argument('--selector-checkpoint', type=Path)
    args = p.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        p.error("Invalid shard index/count")
    root = Path(__file__).resolve().parents[1]
    from adm_text_envs.runtime import configure_base
    cfg = configure_base(load_config((root / "configs/experiment.yaml").read_text()))
    study, source_provenance = None, None
    asset_storage = Path(cfg['storage'])
    if args.output_length_study:
        from .output_length import load_study, source_tasks
        study, base, cfg = load_study(root, args.output_length_study)
        if (args.actor != study['actor'] or args.seed != study['seed'] or args.phase != 'pilot' or
            args.split != 'pilot' or args.limit != study['tasks_per_environment'] or
            args.strategies != study['strategies']):
            p.error('Run arguments must match the bounded output-length diagnostic')
        fixed_tasks, source_provenance = source_tasks(study, base, args.benchmark)
        expected_tag = 'pilot-' + study['study_id']
        if args.tag is not None and args.tag != expected_tag:
            p.error('Output-length experiment requires its dedicated run tag')
        args.tag = expected_tag
    if args.selector_study:
        if study is not None:
            p.error('Output-length and selector studies must stay separate')
        from .iterative_data import require_data_plan
        study = load_config(args.selector_study.read_text())
        require_data_plan(study)
        if (args.benchmark not in study['benchmarks'] or args.actor != study['actor'] or
            args.seed != 42 or args.phase != 'pilot' or args.split != 'pilot' or
            args.strategies != ['arm5'] or args.limit != study['evaluation_tasks_per_environment']):
            p.error('Selector evaluation must match the selected pilot protocol')
        dest = Path(study['artifact_root']) / study['study_id']
        if not args.selector_checkpoint or args.selector_checkpoint.parent.resolve() != (dest / 'checkpoints').resolve():
            p.error('Name a research checkpoint from this study')
        adapter = args.selector_checkpoint / 'adapter_model.safetensors'
        cfg['storage'] = str(dest)
        cfg['selector_training_study'] = study['study_id']
        fixed_tasks = json.loads((dest / 'manifests' / (args.benchmark + '-evaluation.json')).read_text())['tasks']
        source_provenance = {'checkpoint': str(args.selector_checkpoint),
                             'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(),
                             'study_hash': json_hash(study)}
        expected_tag = 'selector-' + args.selector_checkpoint.name
        if args.tag is not None and args.tag != expected_tag:
            p.error('Selector checkpoint requires its own evaluation tag')
        args.tag = expected_tag
    args.tag = args.tag or f"{args.phase}-{cfg.get('run_tag_suffix', 'v3')}"
    validate_method(cfg)
    try:
        validate_run_request(args.benchmark, args.split, args.tag, args.phase)
    except ValueError as exc:
        p.error(str(exc))
    storage = Path(cfg["storage"])
    spec = cfg["benchmarks"][args.benchmark]
    if args.actor not in spec["actors"]:
        p.error("Actor incompatible with benchmark modality")
    run = storage / "runs" / args.tag / args.benchmark / args.actor / args.split / str(args.seed)
    run.mkdir(parents=True, exist_ok=True)
    env = make_environment(args.benchmark, root, asset_storage, spec["max_steps"])
    try:
        records = fixed_tasks if study else (env.manifest(args.split) if args.benchmark == "webshop"
                   else alf_task_manifest(root, args.benchmark, args.split))
        records = records[:args.limit] if args.limit else records
        if args.limit and len(records) != args.limit:
            raise ValueError(f'Requested {args.limit} tasks but found {len(records)}')
        manifests = {"protocol": PROMPT_VERSION, "config": cfg, "tasks": records,
                     "phase": args.phase, "seed": args.seed,
                     "teacher_lock": json.loads((root / "configs/teacher.lock.json").read_text()),
                     "method_lock": json.loads((root / "configs/method.lock.json").read_text()),
                     "model_lock": json.loads((root / "configs/models.lock.json").read_text()),
                     "repo_lock": json.loads((root / "configs/repos.lock.json").read_text())}
        if source_provenance:
            manifests['selector_source' if args.selector_study else 'output_length_source'] = source_provenance
        if args.benchmark == "webshop":
            from importlib.metadata import version
            manifests["reward_dependencies"] = {name: version(name) for name in
                ["spacy", "en-core-web-sm", "thefuzz", "pyserini", "numpy"]}
        signature = json_hash(manifests)
        manifest_path = run / "manifest.json"
        if manifest_path.exists() and json_hash(json.loads(manifest_path.read_text())) != signature:
            raise ValueError("Run configuration changed; use a new tag, do not mix results")
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", dir=run, delete=False) as f:
            f.write(json.dumps(manifests, indent=2))
            temporary = Path(f.name)
        temporary.replace(manifest_path)
        smoke_run=None
        smoke_tasks=set()
        if not study and args.phase=='pilot' and args.seed==42 and args.tag==f"pilot-{cfg.get('run_tag_suffix','v3')}":
            smoke_run=storage/'runs'/f"smoke-{cfg.get('run_tag_suffix','v3')}"/args.benchmark/args.actor/args.split/'42'
            smoke_manifest,_=audited_source(smoke_run,manifests)
            smoke_tasks={r['task_id'] for r in smoke_manifest['tasks']}
        actor = Actor(qwen35(cfg, cfg["models"][args.actor]["id"], args.benchmark), args.endpoint)
        selector = GPTSelector(cfg) if "gpt5" in args.strategies else None
        arm = LocalSelector(args.selector_model, args.selector_endpoint) if "arm5" in args.strategies else None
        for strategy in args.strategies:
            folder = run / strategy
            folder.mkdir(exist_ok=True)
            for task_index, record in enumerate(records):
                if task_index % args.shard_count != args.shard_index:
                    continue
                stem = json_hash(record["task_id"])[:16]
                summary_file = folder / (stem + ".summary.json")
                if summary_file.exists():
                    previous_summary = json.loads(summary_file.read_text())
                    if previous_summary.get('status') == 'completed':
                        continue
                    if study and previous_summary.get('status') == 'context_exhausted':
                        if previous_summary['manifest_hash'] != signature:
                            raise ValueError('Context-failure summary has a different manifest')
                        last_row = None
                        with Path(previous_summary['trajectory']).open() as stream:
                            for line in stream:
                                last_row = json.loads(line)
                        validate_context_terminal(previous_summary, cfg, last_row)
                        continue
                if record['task_id'] in smoke_tasks:
                    result=reused_summary(smoke_run/strategy/summary_file.name,manifests)
                    temporary=summary_file.with_suffix(f'.{os.getpid()}.tmp')
                    temporary.write_text(json.dumps(result,indent=2))
                    temporary.replace(summary_file)
                    print(json.dumps(result),flush=True)
                    continue
                started = time.monotonic()
                attempt = str(time.time_ns())
                trajectory_file = folder / (stem + "." + attempt + ".jsonl")
                trajectory_file.touch(exist_ok=False)
                history, reward, done, invalids, costs = [], 0.0, False, 0, 0.0
                candidate_total, truncated, selected_truncated, fallbacks, image_steps = 0, 0, 0, 0, 0
                max_images = 0
                result = {"task_id": record["task_id"], "group_id": record["group_id"],
                          "split": args.split, "benchmark": args.benchmark, "actor": args.actor,
                          "strategy": strategy, "seed": args.seed, "manifest_hash": signature,
                          "trajectory": str(trajectory_file), "task_type": record.get("task_type"),
                          "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
                try:
                    obs = env.reset(record, args.seed)
                    for step in range(spec["max_steps"]):
                        seed = stable_seed(args.seed, record["task_id"], step)
                        count = cfg["candidate_count"] if strategy.endswith("5") else 1
                        candidates, actor_meta = actor.generate(obs, history, count, qwen35_seeds(seed, obs, history, count),
                                                                 strategy == "greedy", cfg.get('actor_token_logging') == 'vllm-exact-ids-v1')
                        candidate_total += len(candidates)
                        finishes = actor_meta.get('finish_reasons', [])
                        truncated += finishes.count('length')
                        image_steps += bool(obs.images)
                        max_images = max(max_images, len(obs.images))
                        selection_meta = {}
                        if strategy == "gpt5":
                            choice, selection_meta = selector.select(obs, history, candidates)
                        elif strategy == "arm5":
                            choice, selection_meta = arm.select(obs, history, candidates)
                        elif strategy == "random5":
                            choice = random.Random(stable_seed(seed, "selection")).randrange(count)
                        else:
                            choice = 0
                        action = candidates[choice]['action']
                        selected_truncated += bool(finishes and finishes[choice] == 'length')
                        fallbacks += bool(selection_meta.get('fallback'))
                        # Keep billed selection costs even if the environment step fails.
                        costs += selection_meta.get("charged_usd", 0)
                        previous = obs
                        obs, reward, done, info = env.step(action)
                        invalids += info.get("invalid", False)
                        append_jsonl(trajectory_file, {
                            **result, "step": step, "observation": previous.to_dict(), "history": history,
                            "candidates": candidates, "selection": choice+1, "action": action,
                            "actor_meta": actor_meta, "selector_meta": selection_meta,
                            "reward": reward, "done": done, "diagnostics": info,
                        })
                        history.append({"text": previous.text, "action": action,
                                        "thought": candidates[choice]['thought']})
                        if done:
                            break
                    result.update(status="completed", reward=reward, success=bool(info["success"]),
                                  steps=len(history), invalid_actions=invalids, charged_usd=costs,
                                  reached_step_limit=(len(history) >= spec["max_steps"] and not info["success"]))
                except Exception as exc:
                    if study and isinstance(exc, ContextWindowExceeded):
                        result.update(context_terminal_fields(exc.details, cfg, reward,
                                      len(history), invalids, costs))
                        result.update(error_type=type(exc).__name__, error=str(exc)[:350])
                    else:
                        result.update(status="infrastructure_error", error_type=type(exc).__name__,
                                      error=str(exc)[:300], steps=len(history), charged_usd=costs)
                result.update(candidate_count=candidate_total, truncated_candidates=truncated,
                              selected_truncated_actions=selected_truncated, teacher_fallbacks=fallbacks,
                              image_steps=image_steps, max_images=max_images)
                result["wall_seconds"] = time.monotonic()-started
                if result['status'] == 'infrastructure_error':
                    append_jsonl(run/'infrastructure_events.jsonl', result)
                elif result['status'] == 'context_exhausted':
                    append_jsonl(run/'resource_limit_events.jsonl', result)
                temporary = summary_file.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text(json.dumps(result, indent=2))
                temporary.replace(summary_file)
                print(json.dumps(result), flush=True)
                if result["status"] == "infrastructure_error":
                    # Do not spend through systematic service/data failures.
                    raise RuntimeError(f"Episode stopped: {result['error_type']}: {result['error']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
