#!/usr/bin/env python3
"""Serve a frozen OpenWebRL selection ADM (decoder) on an assigned GPU."""
from openwebrl.paths import adm_source_root, checkpoint_path
import argparse
import base64
import contextlib
import io
import hashlib
import json
import threading
import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal

from openwebrl.adm.inference import load_selection_builder, selection_messages, selection_schema


ACTOR, ACTOR_REVISION = "OpenWebRL/OpenWebRL-4B-SFT", "15e777db2ddba2e0e82080ebccd3ad8d215b7f0a"


def default_base():
    """The actor checkpoint under ADM_CHECKPOINT_ROOT if present, else its pinned Hugging Face snapshot."""
    local = checkpoint_path("OpenWebRL-4B-SFT")
    if local.is_dir():
        return str(local)
    from huggingface_hub import snapshot_download
    return snapshot_download(ACTOR, revision=ACTOR_REVISION)


def same_base(recorded, model):
    """Whether an adapter's base_model_name_or_path names the local checkpoint `model`: the same directory, or, for a
    Hub id, a local copy of that repository (hf download --local-dir <name> / <owner>__<name>, or a cache snapshot)."""
    model = Path(model).resolve()
    if Path(recorded).expanduser().exists():
        return Path(recorded).expanduser().resolve() == model
    owner, _, name = recorded.rpartition("/")
    return model.name in {name, f"{owner}__{name}"} or f"models--{owner}--{name}" in model.parts


class SelectionRequest(BaseModel):
    mode: str
    task: str
    url: str
    history: list[dict]
    candidates: list[dict]
    screenshot: str
    candidate_representation: Literal["full", "actions_only"] = "full"


def make_app(args):
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    base_config = AutoConfig.from_pretrained(args.base, local_files_only=True)
    # Newer merged configs moved mrope settings to rope_parameters. Use the
    # original actor's configuration with 4.57 only after checking architecture.
    released = json.loads((Path(args.model) / "config.json").read_text())
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "vocab_size"):
        if released["text_config"][key] != getattr(base_config.text_config, key):
            raise ValueError(f"Selection architecture differs from base: {key}")
    processor = AutoProcessor.from_pretrained(
        args.base, local_files_only=True, min_pixels=65536, max_pixels=args.max_pixels)
    from tokenizers import Tokenizer
    released_tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    if released_tokenizer.get_vocab() != processor.tokenizer.get_vocab():
        raise ValueError("Selection vocabulary differs from actor processor")
    if (Path(args.model) / "chat_template.jinja").read_text() != (Path(args.base) / "chat_template.jinja").read_text():
        raise ValueError("Selection chat template differs from actor processor")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        config=base_config, torch_dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="sdpa", local_files_only=True)
    adapter = getattr(args, "adapter", None)
    adapter_sha256 = None
    if adapter:
        from peft import PeftModel
        config = json.loads((Path(adapter) / "adapter_config.json").read_text())
        if not same_base(config["base_model_name_or_path"], args.model):
            raise ValueError(f"Adapter base {config['base_model_name_or_path']} does not match --model {args.model}")
        adapter_sha256 = hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest()
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
        # Merge for serving: PEFT keeps the LoRA weights in fp32 and adds the update in fp32 before the one bf16 cast, which
        # reproduces the released merged ADM-Decoder-4B bit for bit. Unmerged bf16 LoRA arithmetic rounds differently
        # and flips near-tied picks (mostly between duplicate proposals of one action).
        model = model.merge_and_unload()
    model.eval()
    model.requires_grad_(False)
    builder = load_selection_builder(args.source_root)
    import xgrammar as xgr
    from xgrammar.contrib.hf import LogitsProcessor
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        processor.tokenizer, vocab_size=base_config.text_config.vocab_size)
    grammar_compiler = xgr.GrammarCompiler(tokenizer_info)
    app, lock = FastAPI(), threading.Lock()
    # xgrammar's Triton bitmask kernel runs on the current CUDA device, which is per thread (cuda:0 in the request
    # workers): make the model's device current around generation, or --device cuda:1 leaves logits unmasked.
    on_device = (lambda: torch.cuda.device(torch.device(args.device))) if str(args.device).startswith("cuda") \
        else contextlib.nullcontext

    @app.get("/health")
    def health():
        return {"mode": args.mode, "model": args.model, "base": args.base,
                "adapter": adapter, "adapter_sha256": adapter_sha256,
                "max_pixels": args.max_pixels, "config_source": args.base,
                "source_root": args.source_root,
                "selection_decoding": "canonical_no_cot_json_schema/xgrammar"}

    @app.post("/select")
    def select(request: SelectionRequest):
        if request.mode != args.mode or not 1 <= len(request.candidates) <= 5:
            from fastapi import HTTPException
            raise HTTPException(400, "Wrong mode or unsupported candidate count")
        image_bytes = base64.b64decode(request.screenshot, validate=True)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        with lock, torch.inference_mode(), on_device():
            started = time.monotonic()
            messages = selection_messages(builder, request.task, request.url,
                                          request.history, request.candidates, image_bytes,
                                          request.candidate_representation)
            # Processor chat templates use type=image. Preserve the exact text
            # blocks and screenshot position produced by the canonical builder.
            messages[1]["content"][1] = {"type": "image"}
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[img], return_tensors="pt").to(args.device)
            if inputs.input_ids.shape[-1] + args.max_new_tokens > args.context_length:
                raise ValueError("Selection prompt exceeds configured context length")
            # The canonical released no-CoT inference function supplies a
            # strict JSON schema. Its minimal demo omits that constraint.
            # Recreate the canonical constraint instead of accepting bare
            # numbers or silently executing candidate 1 after a parse error.
            grammar = grammar_compiler.compile_json_schema(selection_schema(len(request.candidates)))
            output = model.generate(
                **inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                logits_processor=[LogitsProcessor(grammar)])
            raw = processor.tokenizer.decode(output[0, inputs.input_ids.shape[-1]:],
                                              skip_special_tokens=True)
            return {"raw": raw, "candidate_representation": request.candidate_representation,
                    "input_tokens": inputs.input_ids.shape[-1],
                    "output_tokens": output.shape[-1] - inputs.input_ids.shape[-1],
                    "seconds": time.monotonic() - started}

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["selection"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", help="Optional trained SelectionADM LoRA, loaded on its exact base")
    ap.add_argument("--base", help="actor checkpoint for the config, processor and chat template (default: "
                    "$ADM_CHECKPOINT_ROOT/OpenWebRL-4B-SFT, else the pinned Hub snapshot)")
    ap.add_argument("--source-root", default=str(adm_source_root()))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--port", type=int, default=19101)
    ap.add_argument("--max-pixels", type=int, default=262144)
    ap.add_argument("--context-length", type=int, default=32768)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()
    args.base = args.base or default_base()
    uvicorn.run(make_app(args), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
