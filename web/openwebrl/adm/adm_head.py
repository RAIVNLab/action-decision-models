"""Standalone inference for the ADM head ADM-Head-4M on the SFT-4B web actor.

At each browser step the SFT-4B actor samples N candidate responses for the same prompt. The
frozen actor re-encodes the prompt + screenshot once and teacher-forces every candidate after it; hidden states from
layers 18/27/36 are pooled per candidate (thought-token mean, action-token mean, last token) and, for the state, taken
at the last prompt token. The head scores the candidates jointly; the
step executes the argmax (ties to the lowest index). A small permutation-equivariant transformer (4.4M or 22.6M
parameters, see each folder's config.json) does the scoring.

Model and feature code are copied from the release code (`web/`) so this file has no dependency beyond torch, transformers and safetensors.

    scorer = SelectionHeadScorer.from_pretrained("zixianma/ADM-Head-4M")   # adm_head.py
    scores = scorer.score(prompt_text, screenshot, candidates)        # one logit per candidate
    best = scorer.select(prompt_text, screenshot, candidates)         # index of the candidate to execute
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

ACTOR = "OpenWebRL/OpenWebRL-4B-SFT"
ACTOR_REVISION = "15e777db2ddba2e0e82080ebccd3ad8d215b7f0a"
CANDIDATE_POOLS = ("thought_mean", "action_mean", "last")
END = "<|im_end|>"
THINK_CLOSE = "</think>"


# ----------------------------------------------------------------------------------------------------------- head

@dataclass
class HeadConfig:
    hidden_size: int
    layers: tuple[int, ...]
    pools: tuple[str, ...] = CANDIDATE_POOLS
    d_model: int = 512
    n_heads: int = 8
    depth: int = 2
    dropout: float = 0.1
    listwise: bool = True
    interaction: str | None = None   # None: derived from `listwise` ("joint" for both released heads)
    scorer: str | None = None        # None: derived from `listwise` ("transformer" for both released heads)
    mlp_depth: int = 1
    mlp_width: int | None = None
    readout: str = "linear"

    def resolved(self):
        joint = self.listwise if self.interaction is None else self.interaction == "joint"
        scorer = self.scorer or ("transformer" if self.listwise else "mlp")
        if scorer not in ("transformer", "mlp"):
            raise ValueError(f"unknown scorer {scorer!r}")
        return ("joint" if joint else "independent"), scorer

    @property
    def candidate_dim(self):
        return self.hidden_size * len(self.layers) * len(self.pools)

    @property
    def state_dim(self):
        return self.hidden_size * len(self.layers)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["layers"], data["pools"] = tuple(data["layers"]), tuple(data["pools"])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class Standardize(nn.Module):
    """Fixed per-dimension standardization fitted on the training features (stored as buffers)."""
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("inv_std", torch.ones(dim))

    def forward(self, x):
        return (x.float() - self.mean) * self.inv_std


def _projector(dim, d_model, dropout):
    return nn.Sequential(Standardize(dim), nn.Linear(dim, d_model), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(d_model, d_model))


class CandidateSetHead(nn.Module):
    """State token + N candidate tokens -> one selection logit per candidate (and an unused value logit).

    No position embeddings: the scores are permutation-equivariant in the candidates."""
    def __init__(self, config: HeadConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.candidate_proj = _projector(config.candidate_dim, d, config.dropout)
        self.state_proj = _projector(config.state_dim, d, config.dropout)
        self.type_embed = nn.Parameter(torch.zeros(2, d))  # 0 = state, 1 = candidate
        self.interaction, self.scorer = config.resolved()
        if self.scorer == "transformer" and config.depth > 0:
            layer = nn.TransformerEncoderLayer(d, config.n_heads, 4 * d, config.dropout,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, config.depth, enable_nested_tensor=False)
        else:
            self.encoder = None
            width, h = (3 if self.interaction == "joint" else 2) * d, config.mlp_width or d
            mlp = [nn.LayerNorm(width), nn.Linear(width, h), nn.GELU(), nn.Dropout(config.dropout)]
            for _ in range(max(config.mlp_depth, 1) - 1):
                mlp += [nn.Linear(h, h), nn.GELU(), nn.Dropout(config.dropout)]
            if h != d:
                mlp.append(nn.Linear(h, d))
            self.pointwise = nn.Sequential(*mlp)
        if config.readout == "pointer":
            if self.encoder is None or self.interaction != "joint":
                raise ValueError("the pointer readout needs the joint transformer scorer")
            self.decide = nn.Parameter(torch.zeros(d))
            self.pointer_q, self.pointer_k = nn.Linear(d, d), nn.Linear(d, d)
        elif config.readout != "linear":
            raise ValueError(f"unknown readout {config.readout!r}")
        self.out_norm = nn.LayerNorm(d)
        self.select = nn.Linear(d, 1)
        self.value = nn.Linear(d, 1)

    def forward(self, candidates, state, mask=None):
        """candidates [B,N,Dc], state [B,Ds], mask [B,N] (True = real candidate) -> (selection logits, value logits)."""
        batch, count, _ = candidates.shape
        if mask is None:
            mask = torch.ones(batch, count, dtype=torch.bool, device=candidates.device)
        c = self.candidate_proj(candidates) + self.type_embed[1]
        s = self.state_proj(state)[:, None] + self.type_embed[0]
        pointer = self.config.readout == "pointer"
        if self.encoder is not None:
            lead = [s, self.decide.expand(batch, 1, -1)] if pointer else [s]
            tokens = torch.cat(lead + [c], 1)
            padding = torch.cat([torch.zeros_like(mask[:, :1])] * len(lead) + [~mask], 1)
            attn = None
            if self.interaction == "independent":
                n = count + 1
                attn = ~torch.eye(n, dtype=torch.bool, device=c.device)
                attn[1:, 0] = False
            out = self.encoder(tokens, mask=attn, src_key_padding_mask=padding)
            c = out[:, len(lead):]
            if pointer:
                c = self.out_norm(c)
                q, k = self.pointer_q(self.out_norm(out[:, 1])), self.pointer_k(c)
                logits = (k @ q[..., None]).squeeze(-1) / math.sqrt(k.shape[-1])
                return logits.masked_fill(~mask, float("-inf")), self.value(c).squeeze(-1)
        else:
            parts = [c, s.expand_as(c)]
            if self.interaction == "joint":
                m = mask[..., None].to(c.dtype)
                others = ((c * m).sum(1, keepdim=True) - c * m) / (m.sum(1, keepdim=True) - m).clamp_min(1)
                parts.append(c - others)
            c = self.pointwise(torch.cat(parts, -1))
        c = self.out_norm(c)
        logits = self.select(c).squeeze(-1).masked_fill(~mask, float("-inf"))
        return logits, self.value(c).squeeze(-1)


def load_head(directory):
    """CandidateSetHead from `config.json` + `model.safetensors` in a released head directory (eval mode, CPU)."""
    from safetensors.torch import load_file
    directory = Path(directory)
    config = HeadConfig.from_dict(json.loads((directory / "config.json").read_text())["head_config"])
    head = CandidateSetHead(config)
    head.load_state_dict(load_file(str(directory / "model.safetensors")))
    return head.eval()


# ------------------------------------------------------------------------------------------------------- features

def candidate_tokens(tokenizer, response):
    """Token ids for one candidate's text (+ end token) and its thought/action token spans."""
    # match candidate_tokens_from_ids: a trailing "\n" after the end token is not part of the candidate
    text = response.removesuffix("\n") if response.endswith(END + "\n") else response
    text = text if text.endswith(END) else text + END
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    close = text.rfind(THINK_CLOSE)
    action_start = 0 if close < 0 else close + len(THINK_CLOSE)
    action_end = len(text) - len(END)
    thought = [i for i, (a, b) in enumerate(offsets) if close >= 0 and b <= close]
    action = [i for i, (a, b) in enumerate(offsets) if a >= action_start and b <= action_end]
    span = lambda idx: (idx[0], idx[-1] + 1) if idx else None
    return ids, {"thought": span(thought), "action": span(action)}


def candidate_tokens_from_ids(tokenizer, ids):
    """Spans for the actor's exact generated token ids (preferred when available; same semantics as above)."""
    end = tokenizer.convert_tokens_to_ids(END)
    ids = list(ids)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline) == 1 and len(ids) >= 2 and ids[-2] == end and ids[-1] == newline[0]:
        ids = ids[:-1]
    ids = ids if ids and ids[-1] == end else ids + [end]
    close = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
    at = max((i for i, t in enumerate(ids) if t == close), default=-1)
    thought = (0, at) if at > 0 else None
    action = (at + 1, len(ids) - 1) if len(ids) - 1 > at + 1 else None
    return ids, {"thought": thought, "action": action}


def pool_candidate(hidden, spans, layers, pools=CANDIDATE_POOLS):
    """hidden: per-layer [T,H] for the candidate tokens -> [L*P, H] (layer-major)."""
    out = []
    for layer in layers:
        h = hidden[layer]
        for pool in pools:
            if pool == "last":
                out.append(h[-1])
                continue
            span = spans[pool.removesuffix("_mean")]
            out.append(h[span[0]:span[1]].mean(0) if span else h[-1])   # empty span falls back to the end token
    return torch.stack(out)


@torch.inference_mode()
def extract(model, prefix_inputs, candidates, layers, pools=CANDIDATE_POOLS, batch_size=5, pad_id=0):
    """Encode the prompt + screenshot once, then teacher-force each candidate after a copy of its KV cache.

    Returns state [L,H] (last prompt token) and candidate features [N, L*P, H]. `model.hidden_states[l]` is the output
    of decoder layer l (index 0 = embeddings)."""
    device = prefix_inputs["input_ids"].device
    prefix_len = prefix_inputs["input_ids"].shape[1]
    out = model(**prefix_inputs, use_cache=True, output_hidden_states=True,
                cache_position=torch.arange(prefix_len, device=device))
    state = torch.stack([out.hidden_states[l][0, -1] for l in layers])
    cache = out.past_key_values
    features = []
    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start:start + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long, device=device)
        for row, (tokens, _) in enumerate(chunk):
            ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
        past = copy.deepcopy(cache)
        if len(chunk) > 1:
            past.batch_repeat_interleave(len(chunk))
        step = model(input_ids=ids, past_key_values=past, use_cache=True, output_hidden_states=True,
                     cache_position=torch.arange(prefix_len, prefix_len + width, device=device))
        for row, (tokens, spans) in enumerate(chunk):
            hidden = [h[row, :len(tokens)] for h in step.hidden_states]
            features.append(pool_candidate(hidden, spans, layers, pools))
        del past, step
    return state, torch.stack(features)


@torch.no_grad()
def score_features(head, state, features):
    """Selection logits [N] from state [L,H] and candidate features [N, L*P, H] (float16-rounded, as in training)."""
    feats = features.float().to(torch.float16).to(torch.float32)
    s = state.float().to(torch.float16).to(torch.float32)
    logits, _ = head(feats.reshape(1, len(feats), -1).to(next(head.parameters()).device),
                     s.reshape(1, -1).to(next(head.parameters()).device))
    return logits[0].float().cpu()


# ---------------------------------------------------------------------------------------------------------- prompt

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def load_system_prompt(path=None):
    """The browser system prompt (policy + tool schema) used in the evaluation; ships as system_prompt.txt."""
    return Path(path or Path(__file__).with_name("system_prompt.txt")).read_text()


def observation_text(obs, screenshot):
    """obs: dict(screen_size=(w, h), tabs=[dict(index, url, title, active)]) or dict(screen_size, url). Tab titles are
    passed as the environment reports them (the harness truncates them to 50 characters). Only the current observation
    carries the screenshot placeholder; earlier observations drop it."""
    lines = ["<observation>", f"screen size: {obs['screen_size'][0]} x {obs['screen_size'][1]}"]
    tabs = obs.get("tabs") or []
    active = next((t["index"] for t in tabs if t.get("active")), None)
    if active is not None:
        lines += [f"Current tab: {active}", "Available tabs:"]
        lines += [f"- Tab {t['index']}{' (active)' if t.get('active') else ''}: {t['url']}"
                  + (f" - {t['title']}" if t.get("title") else "") for t in tabs]
    else:
        lines.append(f"url: {obs.get('url', '')}")
    return "\n".join(lines) + (f"\nscreenshot:\n{IMAGE}" if screenshot else "\n") + "\n</observation>"


def build_prompt(task, observations, responses=(), tool_responses=(), system_prompt=None):
    """The actor's chat-templated prompt at step t = len(responses).

    task: the user request; observations: t + 1 observation dicts (see observation_text); responses: the t previously
    executed actor responses, as generated after '<think>\\n' (the scorer's candidate format; '<think>\\n' is prepended
    here); tool_responses: the t environment feedback strings for those actions. Returns text ending
    '<|im_start|>assistant\\n<think>\\n' with one image placeholder, for the current screenshot."""
    t = len(responses)
    if len(observations) != t + 1 or len(tool_responses) != t:
        raise ValueError("need len(observations) == len(responses) + 1 == len(tool_responses) + 1")
    turns = [("system", system_prompt if system_prompt is not None else load_system_prompt()),
             ("user", f"<user_request>\n{task}\n</user_request>\n\n" + observation_text(observations[0], t == 0))]
    for k in range(t):
        response = responses[k] if responses[k].startswith("<think>") else "<think>\n" + responses[k]
        response = response[:-len(END)] if response.endswith(END) else response
        turns.append(("assistant", response))
        turns.append(("user", f"<tool_response>\n{tool_responses[k]}\n\n"
                              + observation_text(observations[k + 1], k + 1 == t) + "\n</tool_response>"))
    return "".join(f"<|im_start|>{role}\n{text}{END}\n" for role, text in turns) + "<|im_start|>assistant\n<think>\n"


# ---------------------------------------------------------------------------------------------------------- scorer

class SelectionHeadScorer:
    """Frozen SFT-4B encoder + one released selection head."""

    def __init__(self, head_dir, actor=ACTOR, revision=ACTOR_REVISION, device="cuda:0", head_device="cpu",
                 batch_size=1, model=None, processor=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.head = load_head(head_dir).to(head_device)
        self.config = self.head.config
        self.processor = processor or AutoProcessor.from_pretrained(actor, revision=revision)
        self.tokenizer = self.processor.tokenizer
        self.model = model or AutoModelForImageTextToText.from_pretrained(
            actor, revision=revision, torch_dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa").eval()
        self.model.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(cls, repo_id, subfolder="", revision=None, **kwargs):
        from huggingface_hub import snapshot_download
        pattern = f"{subfolder}/*" if subfolder else "*"
        root = snapshot_download(repo_id, revision=revision, allow_patterns=[pattern])
        return cls(Path(root) / subfolder, **kwargs)

    def features(self, prompt_text, screenshot, candidates):
        """prompt_text: the actor's exact chat-templated prompt, ending '<|im_start|>assistant\\n<think>\\n', with one
        image placeholder; screenshot: PIL image; candidates: N response strings or N lists of generated token ids."""
        prefix = self.processor(text=[prompt_text], images=[screenshot.convert("RGB")], return_tensors="pt").to(self.device)
        cands = [candidate_tokens(self.tokenizer, c) if isinstance(c, str) else candidate_tokens_from_ids(self.tokenizer, c)
                 for c in candidates]
        return extract(self.model, prefix, cands, tuple(self.config.layers), tuple(self.config.pools),
                       batch_size=self.batch_size, pad_id=self.tokenizer.pad_token_id or 0)

    def score(self, prompt_text, screenshot, candidates):
        state, feats = self.features(prompt_text, screenshot, candidates)
        return score_features(self.head, state, feats).tolist()

    def select(self, prompt_text, screenshot, candidates):
        scores = self.score(prompt_text, screenshot, candidates)
        return max(range(len(scores)), key=lambda i: (scores[i], -i))   # argmax, ties to the lowest index
