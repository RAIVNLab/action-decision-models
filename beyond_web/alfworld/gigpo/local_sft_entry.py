"""Pinned LLaMA-Factory with clean stopping and optimizer/scheduler resume."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1] / 'shared'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/LLaMA-Factory/src'))


def main():
    from adm_text_envs.adm_training.common import compute_only
    compute_only()
    from adm_text_envs.jobs.native_training_images import native_config
    from transformers import TrainerCallback
    from llamafactory.train.tuner import run_exp
    p = argparse.ArgumentParser()
    p.add_argument('config', type=Path)
    p.add_argument('--stop-at', type=int, default=0)
    p.add_argument('--seconds', type=int, default=21000)
    args = p.parse_args()
    started = time.monotonic()
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGUSR1, lambda *_: stop.__setitem__(0, True))

    class SaveAndStop(TrainerCallback):
        def on_step_end(self, training_args, state, control, **kwargs):
            if stop[0] or time.monotonic() - started > args.seconds or (args.stop_at and state.global_step >= args.stop_at):
                control.should_save = True
                control.should_evaluate = True
                control.should_training_stop = True
            return control

    from checkpoint_store import persist
    class DurableCheckpoint(TrainerCallback):
        def on_save(self, training_args, state, control, **kwargs):
            persist(Path(training_args.output_dir),state.global_step,state.best_model_checkpoint)
            print('Verified durable checkpoint '+str(state.global_step),flush=True)
            return control
    run_exp(args=native_config(json.loads(args.config.read_text())), callbacks=[SaveAndStop(),DurableCheckpoint()])


if __name__ == '__main__': main()
