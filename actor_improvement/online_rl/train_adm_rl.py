#!/usr/bin/env python3
"""Portable launcher for ADM-guided online RL (paper Sec. 4.2) and its outcome-only controls.

Run inside an allocation that already holds the GPUs (it never requests resources):

    python actor_improvement/online_rl/train_adm_rl.py --output runs/adm-bonus --recipe adm_bonus --hours 12
    python actor_improvement/online_rl/train_adm_rl.py --output runs/outcome-56 --recipe outcome_only --rollout-batch-size 56 --hours 12

ADM recipe (adm_bonus): A'_t = A_t + beta * (1[a_t == a_hat_t] - 1/K) on labeled turns, beta = 0.5, K = 5,
48 mixed-outcome groups plus up to 8 all-failure groups. Each iteration alternates on the same GPUs:

1. Before collection, ``openwebrl.rl.turn_bonus_cycles`` writes ``teacher-request.json`` (phase ``collection``).
   This launcher starts the ADM selector (``web/scripts/serve_adm_decoder.py --mode selection``) on the last GPU, waits for
   ``/health`` and acknowledges with ``teacher-ready.json``. The actor then labels 20% of turns through it.
2. Before PPO, the hook requests phase ``training``; the launcher stops the selector so training gets the GPU back.

The ADM hooks in ``web/train.py`` and ``web/slime`` activate only when this launcher
sets ``OPENWEBRL_ADM_TURN_BONUS_CONFIG`` and ``OPENWEBRL_ADM_FAILURE_AUX_MANIFEST``.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
CONFIGS = Path(__file__).resolve().parent / "configs"
ADM_FLAGS = ["--custom-generate-function-path", "openwebrl.rl.turn_bonus.generate",
             "--dynamic-sampling-filter-path", "openwebrl.rl.failure_additive.filter_groups"]
COMMON_FLAGS = ["--sglang-disable-cuda-graph", "--rollout-health-check-first-wait", "180", "--use-fault-tolerance",
                "--router-balance-abs-threshold", "2", "--skip-eval-before-train", "--lr-decay-iters", "1",
                "--sglang-mem-fraction-static", ".35"]


def read_env(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            out[key] = value
    return out


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def stop(child):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=45)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        pass


def wait_health(endpoint, child, timeout):
    limit = time.time() + timeout
    while time.time() < limit:
        if child.poll() is not None:
            raise RuntimeError("ADM selector exited during startup")
        try:
            with urllib.request.urlopen(endpoint + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError("ADM selector startup timed out")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True, help="new run directory")
    ap.add_argument("--recipe", choices=["adm_bonus", "outcome_only"], default="adm_bonus")
    ap.add_argument("--hours", type=float, required=True, help="wall time left in the current allocation")
    ap.add_argument("--actor", default=os.environ.get("HF_CHECKPOINT"),
                    help="OpenWebRL-4B-SFT directory (default: $HF_CHECKPOINT or $ADM_CHECKPOINT_ROOT/OpenWebRL-4B-SFT)")
    ap.add_argument("--selector", help="merged ADM decoder checkpoint (ADM-Decoder-4B)")
    ap.add_argument("--selector-python", default=sys.executable)
    ap.add_argument("--selector-port", type=int, default=24602)
    ap.add_argument("--resume", type=Path, help="checkpoint parent directory (contains iter_*/ and rollout/)")
    ap.add_argument("--rollout-batch-size", type=int, help="override ROLLOUT_BATCH_SIZE (outcome-only 56 control)")
    ap.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT"))
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra train.py flags after --")
    args = ap.parse_args()

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    actor = args.actor or str(Path(os.environ.get("ADM_CHECKPOINT_ROOT", WEB / "checkpoints")) / "OpenWebRL-4B-SFT")
    deadline = time.time() + args.hours * 3600 - 300
    env = dict(os.environ, **read_env(CONFIGS / "train.env"))
    env.update(HF_CHECKPOINT=actor, SLIME_LOAD_CHECKPOINT=str(args.resume or actor), SAVE_DIR=str(root / "runtime"),
               BROWSER_TRAIN_CONFIG=str(CONFIGS / "browser-training-config.json"),
               OPENWEBRL_MULTIMODAL_STORAGE_DIR=env.get("OPENWEBRL_MULTIMODAL_STORAGE_DIR", str(root / "multimodal")))
    if args.rollout_batch_size:
        env["ROLLOUT_BATCH_SIZE"] = str(args.rollout_batch_size)
    command = ["bash", str(WEB / "scripts/run_h200_browser.sh"), *COMMON_FLAGS]
    if args.wandb_project:
        command += ["--use-wandb", "--wandb-project", args.wandb_project, "--wandb-dir", str(root / "wandb")]
    if args.resume:
        command.append("--use-checkpoint-opt-param-scheduler")

    devices = [d for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    if args.recipe == "adm_bonus":
        if not args.selector:
            ap.error("--selector is required for the ADM recipe")
        if len(devices) != int(env["NUM_GPUS"]):
            ap.error("CUDA_VISIBLE_DEVICES must list exactly NUM_GPUS allocated devices")
        endpoint = f"http://127.0.0.1:{args.selector_port}"
        adm = json.loads((CONFIGS / "adm_bonus.json").read_text())
        adm.update(selector_endpoint=endpoint, selector_checkpoint=str(Path(args.selector).resolve()),
                   checkpoint=actor, initial_checkpoint=actor, run_id=root.name, policy_id=f"{root.name}:uninitialized",
                   output=str(root), run_output=str(root), deadline_epoch_seconds=deadline,
                   evaluation_tasks=str(WEB / "openwebrl/data/eval/online-mind2web.jsonl"))
        write_json(root / "adm-config.json", adm)
        env.update(OPENWEBRL_ADM_TURN_BONUS_CONFIG=str(root / "adm-config.json"),
                   OPENWEBRL_ADM_FAILURE_AUX_MANIFEST=str(root / "iterations/{rollout_id:04d}/failure_auxiliary.json"))
        command += ADM_FLAGS
    command += [a for a in args.extra if a != "--"]
    write_json(root / "launch.json", dict(recipe=args.recipe, command=command, actor=actor, selector=args.selector,
                                          environment={k: env[k] for k in read_env(CONFIGS / "train.env")}))

    log = (root / "train.log").open("w")
    trainer = subprocess.Popen(["timeout", "--signal=INT", "--kill-after=60", str(int(deadline - time.time())), *command],
                               cwd=WEB, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    selector, last = None, None
    status = lambda **kv: write_json(root / "status.json", dict(kv, updated_at=time.time()))
    try:
        while trainer.poll() is None:
            request_path = root / "teacher-request.json"
            request = json.loads(request_path.read_text()) if request_path.exists() else None
            if args.recipe == "adm_bonus" and request and request != last:
                if request["phase"] == "collection":
                    iteration = root / "iterations" / f"{request['rollout_id']:04d}"
                    iteration.mkdir(parents=True, exist_ok=True)
                    selector = subprocess.Popen(
                        [args.selector_python, str(WEB / "scripts/serve_adm_decoder.py"), "--mode", "selection",
                         "--model", args.selector, "--base", actor, "--port", str(args.selector_port)],
                        cwd=WEB, env=dict(env, CUDA_VISIBLE_DEVICES=devices[-1]),
                        stdout=(iteration / "selector.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
                    wait_health(endpoint, selector, min(540, deadline - time.time()))
                elif request["phase"] == "training":
                    stop(selector)
                    selector = None
                else:
                    raise ValueError(f"unknown teacher phase {request['phase']!r}")
                write_json(root / "teacher-ready.json", request)
                last = request
            if selector is not None and selector.poll() is not None:
                raise RuntimeError("ADM selector exited during collection")
            status(running=True, teacher_phase=(last or {}).get("phase"))
            time.sleep(10)
        status(running=False, exit_code=trainer.returncode)
        if trainer.returncode:
            raise SystemExit(f"train.py exited {trainer.returncode}; see {root / 'train.log'}")
    except BaseException as exc:
        status(running=False, failed=True, error=f"{type(exc).__name__}: {exc}"[:500])
        raise
    finally:
        stop(selector)
        stop(trainer)
        log.close()


if __name__ == "__main__":
    main()
