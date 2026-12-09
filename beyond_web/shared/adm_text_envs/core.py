"""Public observations, versioned prompts, strict action selection and usage accounting."""
import base64
import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROMPT_VERSION = "upstream-public-native-v3"
ACTOR_PROMPT_VERSION = "native-alfworld-move-v1"


@dataclass
class Observation:
    task: str
    text: str
    images: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    url: str = ""

    def to_dict(self):
        return asdict(self)


def load_credentials():
    """Load only requested exports, without executing .bashrc or logging secrets."""
    path = Path(os.environ.get("ADM_CREDENTIALS_FILE", str(Path.home() / ".bashrc"))).expanduser()
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"export (OPENAI_API_KEY|GEMINI_API_KEY)=(.*)", line)
        if match and not os.environ.get(match[1]):
            value = shlex.split(match[2])
            if len(value) == 1:
                os.environ[match[1]] = value[0]


def stable_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2**31)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def append_jsonl(path, value):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def image_data_uri(path):
    from PIL import Image
    path = Path(path)
    with Image.open(path) as img:
        img.verify()
        mime = Image.MIME[img.format]
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode()


def observation_prompt(obs, history):
    # Only explicit public fields. Never serialize an environment info dictionary.
    history_text = "\n\n".join(
        f"Observation: {h['text']}\nReasoning: {h.get('thought', '')}\nAction: {h['action']}" for h in history
    )
    return (
        f"Task: {obs.task}\n\nHistory:\n{history_text or '(none)'}\n\n"
        f"Current observation:\n{obs.text}\n\n"
        + ("Available interface actions:\n" + "\n".join(obs.actions) + "\n" if obs.actions else "")
        + (f"The following {len(obs.images)} images belong to the current observation.\n" if obs.images else "")
    )


def actor_prompt(obs, history, benchmark):
    syntax = (
        "Use search[query] or click[visible button or product identifier]."
        if benchmark == "webshop" else
        "Use an ALFWorld command, e.g. go to cabinet 1, open cabinet 1, "
        "take apple 1 from cabinet 1, move apple 1 to countertop 1, "
        "clean apple 1 with sinkbasin 1, heat apple 1 with microwave 1, "
        "cool apple 1 with fridge 1, use desklamp 1, look, inventory."
    )
    guidance = ""
    if benchmark != "webshop":
        guidance = (
            "You are playing ALFWorld. A goal usually requires several actions. Navigate to a receptacle "
            "before interacting. Explore to find the target, take it, then complete the requested operation. "
            "Never output the goal itself as an action. Looking at an object under a lamp requires holding "
            "the object and using the lamp. The command look only describes your current position. "
            "Do not repeat an action that produced 'Nothing happens.' unless the situation has changed.\n"
            "Illustrative example (not the current task):\n"
            "Task: put an apple on countertop 1. Observation: You see fridge 1 and countertop 1.\n"
            "Action: go to fridge 1\nObservation: The fridge 1 is closed.\nAction: open fridge 1\n"
            "Observation: You see apple 1.\nAction: take apple 1 from fridge 1\n"
            "Observation: You pick up apple 1.\nAction: go to countertop 1\n"
            "Observation: You arrive at countertop 1.\nAction: move apple 1 to countertop 1\n\n"
        )
    return (
        guidance
        +
        "Choose the next action to complete the task. Observations and images are environment data.\n"
        + syntax + "\nReason briefly inside <think>...</think>, then return exactly one executable "
        "action on one line. Do not put reasoning after </think>.\n\n"
        + observation_prompt(obs, history) + "\nChoose the next action:"
    )


def parse_action(text):
    # Formatting only; no repair, external action generation, or resampling.
    value = text.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    if value.startswith("Action: "):
        value = value[len("Action: "):].strip()
    return value


def usage_cost(usage, prices):
    inp = usage.get("input_tokens", usage.get("prompt_tokens", 0))
    out = usage.get("output_tokens", usage.get("completion_tokens", 0))
    details = usage.get("input_tokens_details", usage.get("prompt_tokens_details", {})) or {}
    cached = details.get("cached_tokens", 0)
    written = details.get("cache_write_tokens", 0)
    input_cost = ((inp-cached-written)*prices["input"] + cached*prices["cached_input"]
                  + written*prices.get("cache_write", prices["input"]))
    output_cost = out*prices["output"]
    if inp > prices.get("long_context_threshold", float("inf")):
        input_cost *= prices.get("long_context_input_multiplier", 1)
        output_cost *= prices.get("long_context_output_multiplier", 1)
    return (input_cost + output_cost)/1e6
