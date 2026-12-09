"""Shared CUA helpers: swift corpus rows -> states, response parsing.

A swift SFT row is one state: messages[:-1] + images is the actor's prompt, messages[-1]
is the teacher's target. Responses look like
  <think>...</think>\n\nprose\n<tool_call>\n<function=computer_use>\n<parameter=action>\n...
"""
import hashlib
import json
import re

TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
FUNC_RE = re.compile(r"<function=([^>\s]+)>")
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def split_response(text):
    """assistant text -> (think, prose, calls); calls = [(function, {param: value})]."""
    think, rest = "", text
    if "</think>" in text:
        think, rest = text.split("</think>", 1)
        think = think.replace("<think>", "", 1).strip()
    prose = rest.split("<tool_call>", 1)[0].strip()
    calls = []
    for body in TOOL_RE.findall(rest):
        f = FUNC_RE.search(body)
        calls.append((f.group(1) if f else "", dict(PARAM_RE.findall(body))))
    return think, prose, calls


def render_calls(calls):
    """Action string, raw coordinates: left_click(coordinate=[624, 61]). Upstream compares
    action_str for exact equality (plurality / consensus), so this is the key as well."""
    if not calls:
        return "UNPARSEABLE"
    return " ; ".join(
        "%s(%s)" % (p.get("action", fn), ", ".join("%s=%s" % (k, v) for k, v in p.items() if k != "action"))
        for fn, p in calls)


def thought_of(text):
    """Upstream's per-step "thought": our think block plus the one-line prose, untruncated."""
    think, prose, _ = split_response(text)
    return (think + "\n" + prose).strip()


def is_terminate(calls):
    return any(p.get("action") == "terminate" for _, p in calls)


def is_val(task, frac):
    """Held-out split by task: every state of a task is held out when sha256(task) falls in the first frac."""
    return int(hashlib.sha256(task.encode()).hexdigest()[:8], 16) / 2 ** 32 < frac


def task_of(row):
    """Instruction text from the first user message."""
    u = row["messages"][1]["content"]
    return u.split("Instruction:", 1)[1].split("\n\nPrevious actions:", 1)[0].strip()


def to_openai_messages(messages, images, url=lambda p: "file://" + p):
    """swift messages (string content, <image> placeholders) + images -> OpenAI chat messages."""
    it, out = iter(images), []
    for m in messages:
        parts = m["content"].split("<image>")
        if len(parts) == 1:
            out.append({"role": m["role"], "content": m["content"]})
            continue
        blocks = []
        for i, t in enumerate(parts):
            if i:
                blocks.append({"type": "image_url", "image_url": {"url": url(next(it))}})
            if t:
                blocks.append({"type": "text", "text": t})
        out.append({"role": m["role"], "content": blocks})
    if next(it, None) is not None:
        raise ValueError("more images than <image> placeholders")
    return out


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def corpus_rows(path, wanted):
    """{row_index: row} for the wanted row indices, streaming the corpus once."""
    wanted, out = set(wanted), {}
    with open(path) as f:
        for i, l in enumerate(f):
            if i in wanted:
                out[i] = json.loads(l)
    return out
