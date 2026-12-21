"""Run ADM-Decoder-4B locally with transformers: pick one of the web actor's candidate actions.

    from openwebrl.adm.decoder import ADMDecoder

    adm = ADMDecoder.from_pretrained("zixianma/ADM-Decoder-4B")
    k = adm.select(task, url, history, candidates, screenshot)   # index of the candidate to execute

`history` and `candidates` are the actor's raw responses (strings, `<think>…</think>` followed by the tool call);
`screenshot` is the current page as PNG bytes. The prompt and decoding are those of the evaluation server
(`scripts/serve_adm_decoder.py`): the pinned prompt builder and greedy decoding of `{"selection": k}`, constrained by its
JSON schema when `xgrammar` is installed.
"""
import contextlib
import io

from openwebrl.adm.inference import (load_selection_builder, parse_selection, selection_messages, selection_schema,
                                     split_response)
from openwebrl.paths import adm_source_root


class ADMDecoder:
    def __init__(self, model, processor, max_new_tokens=128):
        self.model, self.processor, self.max_new_tokens = model, processor, max_new_tokens
        self.builder = load_selection_builder(adm_source_root())
        self.device = next(model.parameters()).device
        try:
            import xgrammar as xgr
            from xgrammar.contrib.hf import LogitsProcessor
            info = xgr.TokenizerInfo.from_huggingface(processor.tokenizer,
                                                      vocab_size=model.config.text_config.vocab_size)
            self._compiler, self._logits_processor = xgr.GrammarCompiler(info), LogitsProcessor
        except ImportError:
            self._compiler = None

    @classmethod
    def from_pretrained(cls, repo_id="zixianma/ADM-Decoder-4B", revision=None, device=None, max_pixels=262144,
                        **kwargs):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        processor = AutoProcessor.from_pretrained(repo_id, revision=revision, min_pixels=65536, max_pixels=max_pixels)
        model = AutoModelForImageTextToText.from_pretrained(
            repo_id, revision=revision, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
        model.eval().requires_grad_(False)
        return cls(model, processor, **kwargs)

    def select(self, task, url, history, candidates, screenshot):
        """Index (0-based) of the candidate the ADM picks. Raises ValueError if the reply has no valid selection."""
        import torch
        from PIL import Image
        if not 1 <= len(candidates) <= 5:
            raise ValueError("ADM-Decoder-4B compares 1 to 5 candidates")
        image = Image.open(io.BytesIO(screenshot)).convert("RGB")
        messages = selection_messages(self.builder, task, url, [split_response(r) for r in history],
                                      [split_response(c) for c in candidates], screenshot)
        # Processor chat templates use type=image; keep the builder's text blocks and screenshot position.
        messages[1]["content"][1] = {"type": "image"}
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        extra = {}
        if self._compiler is not None:
            grammar = self._compiler.compile_json_schema(selection_schema(len(candidates)))
            extra["logits_processor"] = [self._logits_processor(grammar)]
        # xgrammar's Triton bitmask kernel runs on the current CUDA device (per thread): make the model's device current
        on_device = torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()
        with torch.inference_mode(), on_device:
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens, **extra)
        raw = self.processor.tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        return parse_selection(raw, len(candidates))
