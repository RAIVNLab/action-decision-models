"""Run LLaMA-Factory training (unmodified checkout at 2322bf1) with Liger kernels enabled for Qwen3-VL.

At 2322bf1, `llamafactory.model.model_utils.liger_kernel.apply_liger_kernel` has no `qwen3_vl` / `qwen3_vl_moe` branch,
so `enable_liger_kernel: true` is silently ignored for Qwen3-VL and 32K-token rows run out of memory. This launcher
adds those two branches at run time (same behaviour as the other model types) and then runs LLaMA-Factory's own
training entry point. Use it in place of `src/llamafactory/launcher.py`:

    torchrun ... llamafactory_train.py config.yaml    # with $LLAMAFACTORY_REPO/src on PYTHONPATH
"""
import inspect

import llamafactory.model.loader as loader
from llamafactory.model.model_utils import liger_kernel as liger

_original = liger.apply_liger_kernel


def apply_liger_kernel(config, model_args, is_trainable, require_logits):
    model_type = getattr(config, "model_type", None)
    if model_type not in ("qwen3_vl", "qwen3_vl_moe") or not is_trainable or not model_args.enable_liger_kernel:
        return _original(config, model_args, is_trainable, require_logits)
    if model_type == "qwen3_vl":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl as apply
    else:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl_moe as apply
    if require_logits and "fused_linear_cross_entropy" in inspect.signature(apply).parameters:
        liger.logger.info_rank0("Current training stage does not support chunked cross entropy.")
        kwargs = {"fused_linear_cross_entropy": False, "cross_entropy": True}
    else:
        kwargs = {}
    apply(**kwargs)
    liger.logger.info_rank0("Liger kernel has been applied to the model.")


liger.apply_liger_kernel = loader.apply_liger_kernel = apply_liger_kernel  # loader imported the name directly

if __name__ == "__main__":
    from llamafactory.train.tuner import run_exp

    run_exp()
