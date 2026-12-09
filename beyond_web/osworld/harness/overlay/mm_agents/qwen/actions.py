import json
import logging
import os
import re
from typing import Dict, List, Tuple

from .images import adjust_coordinates
from .parser import (
    extract_action_line,
    iter_tool_call_params,
    looks_infeasible_response,
    parse_coordinate,
    parse_keys,
    parse_number,
)


logger = logging.getLogger("desktopenv.qwen.actions")

def py_string(text: str) -> str:
    return json.dumps("" if text is None else str(text), ensure_ascii=False)


def _termination_code(status: object) -> str:
    normalized = str(status or "success").strip().lower()
    return "FAIL" if normalized in {"fail", "failed", "failure", "error", "infeasible"} else "DONE"


def _coord_adjuster(
    *,
    coordinate_type: str,
    original_width: int = None,
    original_height: int = None,
    processed_width: int = None,
    processed_height: int = None,
):
    def adjust(x: float, y: float) -> Tuple[int, int]:
        return adjust_coordinates(
            x,
            y,
            coordinate_type=coordinate_type,
            original_width=original_width,
            original_height=original_height,
            processed_width=processed_width,
            processed_height=processed_height,
        )

    return adjust


def parse_base_response(
    response: str,
    *,
    coordinate_type: str,
    original_width: int = None,
    original_height: int = None,
    processed_width: int = None,
    processed_height: int = None,
) -> Tuple[str, List[str]]:
    low_level_instruction = ""
    pyautogui_code: List[str] = []

    if not response or not response.strip():
        return low_level_instruction, pyautogui_code

    adjust = _coord_adjuster(
        coordinate_type=coordinate_type,
        original_width=original_width,
        original_height=original_height,
        processed_width=processed_width,
        processed_height=processed_height,
    )

    def process_tool_call_params(params: Dict) -> None:
        action = params.get("action")
        if not action:
            return

        coordinate = parse_coordinate(params.get("coordinate"))
        text = params.get("text")

        def press_modifier_keys() -> None:
            if text:
                for key in str(text).split("+"):
                    key = key.strip().lower()
                    if key:
                        pyautogui_code.append(f"pyautogui.keyDown({py_string(key)})")

        def release_modifier_keys() -> None:
            if text:
                keys = [key.strip().lower() for key in str(text).split("+") if key.strip()]
                for key in reversed(keys):
                    pyautogui_code.append(f"pyautogui.keyUp({py_string(key)})")

        if action == "left_click":
            press_modifier_keys()
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.click({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.click()")
            release_modifier_keys()
        elif action == "right_click":
            press_modifier_keys()
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.rightClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.rightClick()")
            release_modifier_keys()
        elif action == "middle_click":
            press_modifier_keys()
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.middleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.middleClick()")
            release_modifier_keys()
        elif action == "double_click":
            press_modifier_keys()
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.doubleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.doubleClick()")
            release_modifier_keys()
        elif action == "triple_click":
            press_modifier_keys()
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.doubleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.doubleClick()")
            release_modifier_keys()
        elif action == "type":
            text = params.get("text", "")
            pyautogui_code.append(f"pyautogui.typewrite({py_string(text)})")
        elif action == "key":
            keys = parse_keys(params.get("keys", []))
            keys_str = ", ".join(py_string(key) for key in keys)
            if len(keys) > 1:
                pyautogui_code.append(f"pyautogui.hotkey({keys_str})")
            else:
                pyautogui_code.append(f"pyautogui.press({keys_str})")
        elif action in {"scroll", "hscroll"}:
            press_modifier_keys()
            pixels = params.get("pixels", 0)
            try:
                pixels = int(float(pixels))
            except Exception:
                pixels = 0
            pyautogui_code.append(f"pyautogui.scroll({pixels})")
            release_modifier_keys()
        elif action == "wait":
            pyautogui_code.append("WAIT")
        elif action == "terminate":
            pyautogui_code.append(_termination_code(params.get("status", "success")))
        elif action == "answer":
            pyautogui_code.append("DONE")
        elif action == "mouse_move":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.moveTo({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.moveTo(0, 0)")
        elif action == "left_click_drag":
            if coordinate:
                x, y = adjust(*coordinate)
                duration = 0.5
                if "duration" in params:
                    try:
                        duration = float(params["duration"])
                    except Exception:
                        duration = 0.5
                pyautogui_code.append(f"pyautogui.dragTo({x}, {y}, duration={duration})")
            else:
                pyautogui_code.append("pyautogui.dragTo(0, 0)")

    low_level_instruction = extract_action_line(response, preserve_base_split_bug=True)

    for params in iter_tool_call_params(response):
        process_tool_call_params(params)

    if not low_level_instruction and pyautogui_code:
        low_level_instruction = _instruction_from_first_code(pyautogui_code[0])

    return low_level_instruction, pyautogui_code


def normalize_inline_parameters(text: str) -> str:
    """Translate the inline tool-call dialect into the block dialect.

    Some checkpoints (e.g. OpenWebRL's browser agents) emit
    ``<parameter=action="left_click">`` and ``<parameter=coordinate=[x, y]  # note>``
    where this parser expects ``<parameter=name>\nvalue\n</parameter>``. Without a
    translation every step degrades to the WAIT fallback, so a cross-checkpoint
    comparison would measure syntax, not capability.

    Off unless OSTG_PARAM_DIALECT=inline; a response already in block dialect is
    returned unchanged. Quoted values are taken verbatim so a '#' or '>' inside
    typed text survives.
    """
    if "<parameter=" not in text or not re.search(r"<parameter=[a-z_]+=", text):
        return text
    out, drop_next_close = [], False
    for line in text.splitlines():
        m = re.match(r"(\s*)<parameter=([a-z_]+)=(.*)$", line)
        if not m:
            if drop_next_close and line.strip() == "</parameter>":
                drop_next_close = False
                continue
            drop_next_close = False
            out.append(line)
            continue
        indent, name, rest = m.group(1), m.group(2), m.group(3).strip()
        quote = rest[:1]
        if quote in ('"', "'") and rest.count(quote) >= 2:
            value = rest[1:rest.rfind(quote)]
        else:
            value = re.sub(r"\s+#.*$", "", rest).rstrip()
            if value.endswith(">"):
                value = value[:-1].rstrip()
        out += ["%s<parameter=%s>" % (indent, name), value, "%s</parameter>" % indent]
        drop_next_close = True
    return "\n".join(out)


def normalize_json_tool_calls(text: str) -> str:
    """Rewrite Qwen3-VL native Hermes JSON tool calls into the nested-XML form
    the rest of this module already understands.

    Same shape as the existing `inline` dialect: a normaliser at the front of
    the parser, so every action semantic below (including terminate status,
    which a naive DONE mapping would lose) is reused untouched rather than
    reimplemented.

    Gated by OSTG_PARAM_DIALECT=json; unset means this never runs and the XML
    path is byte-identical to before.
    """

    def _one(match):
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            return match.group(0)
        name = obj.get("name")
        args = obj.get("arguments")
        if not name or not isinstance(args, dict):
            return match.group(0)
        parts = ["<tool_call>\n<function=%s>" % name]
        for key, value in args.items():
            rendered = (json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict)) else str(value))
            parts.append("<parameter=%s>\n%s\n</parameter>" % (key, rendered))
        parts.append("</function>\n</tool_call>")
        return "\n".join(parts)

    return re.sub(r"<tool_call>(.*?)</tool_call>", _one, text or "", flags=re.DOTALL)


def parse_internal_response(
    response: str,
    *,
    coordinate_type: str,
    original_width: int = None,
    original_height: int = None,
    processed_width: int = None,
    processed_height: int = None,
) -> Tuple[str, List[str]]:
    _dialect = os.environ.get("OSTG_PARAM_DIALECT")
    if _dialect == "inline":
        response = normalize_inline_parameters(response)
    elif _dialect == "json":
        response = normalize_json_tool_calls(response)

    low_level_instruction = ""
    pyautogui_code: List[str] = []

    if not response or not response.strip():
        return low_level_instruction, pyautogui_code

    adjust = _coord_adjuster(
        coordinate_type=coordinate_type,
        original_width=original_width,
        original_height=original_height,
        processed_width=processed_width,
        processed_height=processed_height,
    )
    infeasible_response = looks_infeasible_response(response)

    def process_tool_call_params(params: Dict) -> None:
        action = params.get("action")
        if not action:
            return

        coordinate = parse_coordinate(params.get("coordinate"))

        if action == "left_click":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.click({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.click()")
        elif action == "right_click":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.rightClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.rightClick()")
        elif action == "middle_click":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.middleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.middleClick()")
        elif action == "double_click":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.doubleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.doubleClick()")
        elif action == "triple_click":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.tripleClick({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.tripleClick()")
        elif action == "type":
            text = "" if params.get("text") is None else str(params.get("text", ""))
            normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
            if "\n" not in normalized_text or os.environ.get("OSTG_TYPE_NO_SPLIT") == "1":
                # pyautogui maps '\n' to Return (_pyautogui_x11.py:282): one
                # typewrite sends the key sequence the per-line split sends,
                # and parse_base_response has always shipped multi-line text
                # this way. One guest command instead of up to 2*lines
                # execute+screenshot round-trips (the "command storm").
                if "\n" in normalized_text:
                    logger.info("multi-line type: %d lines -> 1 command (OSTG_TYPE_NO_SPLIT=1)",
                                normalized_text.count("\n") + 1)
                pyautogui_code.append(f"pyautogui.typewrite({py_string(normalized_text)})")
            else:
                chunks = normalized_text.split("\n")
                n_before = len(pyautogui_code)
                for idx, chunk in enumerate(chunks):
                    if chunk:
                        pyautogui_code.append(f"pyautogui.typewrite({py_string(chunk)})")
                    if idx < len(chunks) - 1:
                        pyautogui_code.append(f"pyautogui.press({py_string('enter')})")
                logger.warning("multi-line type: %d lines -> %d guest commands (upstream split; "
                               "set OSTG_TYPE_NO_SPLIT=1 to collapse)",
                               len(chunks), len(pyautogui_code) - n_before)
        elif action == "key":
            keys = parse_keys(params.get("keys", []), lowercase=True)
            if not keys:
                return
            keys_str = ", ".join(py_string(key) for key in keys)
            if len(keys) > 1:
                pyautogui_code.append(f"pyautogui.hotkey({keys_str})")
            else:
                pyautogui_code.append(f"pyautogui.press({keys_str})")
        elif action == "key_down":
            for key in parse_keys(params.get("keys", []), lowercase=True):
                pyautogui_code.append(f"pyautogui.keyDown({py_string(key)})")
        elif action == "key_up":
            for key in parse_keys(params.get("keys", []), lowercase=True):
                pyautogui_code.append(f"pyautogui.keyUp({py_string(key)})")
        elif action == "scroll":
            pixels = int(parse_number(params.get("pixels", 0), default=0))
            pyautogui_code.append(f"pyautogui.scroll({pixels})")
        elif action == "hscroll":
            pixels = int(parse_number(params.get("pixels", 0), default=0))
            pyautogui_code.append(f"pyautogui.hscroll({pixels})")
        elif action == "wait":
            pyautogui_code.append("WAIT")
        elif action == "terminate":
            pyautogui_code.append(_termination_code(params.get("status", "success")))
        elif action == "call_user":
            pyautogui_code.append("FAIL" if infeasible_response else "DONE")
        elif action == "screenshot":
            pyautogui_code.append("WAIT")
        elif action == "mouse_move":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.moveTo({x}, {y})")
            else:
                pyautogui_code.append("pyautogui.moveTo(0, 0)")
        elif action == "left_click_drag":
            if coordinate:
                x, y = adjust(*coordinate)
                duration = parse_number(params.get("duration", 0.5), default=0.5)
                pyautogui_code.append(f"pyautogui.dragTo({x}, {y}, duration={duration})")
            else:
                pyautogui_code.append("pyautogui.dragTo(0, 0)")
        elif action == "left_mouse_down":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.moveTo({x}, {y})")
            pyautogui_code.append("pyautogui.mouseDown(button='left')")
        elif action == "left_mouse_up":
            if coordinate:
                x, y = adjust(*coordinate)
                pyautogui_code.append(f"pyautogui.moveTo({x}, {y})")
            pyautogui_code.append("pyautogui.mouseUp(button='left')")
        else:
            # v11 forensics: 124 steps silently fell through here (106 x
            # 'answer', 18 x 'screenshot' -- both undeclared) and degraded to
            # the WAIT fallback below with no trace. Log, do not act.
            logger.warning("unhandled action %r -> falls to WAIT fallback", action)

    low_level_instruction = extract_action_line(response)

    for params in iter_tool_call_params(response):
        process_tool_call_params(params)

    if not pyautogui_code:
        # UPSTREAM BEHAVIOUR, restored 2026-08-14 by user decision.
        # We had patched this to WAIT because an empty parse is not really a
        # completion signal (three impress tasks died on it). But DONE does not
        # mean "fail" -- it stops the episode and scores the final state -- so
        # the patch could only ADD attempts, which inflates pass rates relative
        # to every published OSWorld number. Measured on our own corpora: 10/100
        # v11 tasks and 54/252 v11-500 tasks would have ended earlier under
        # upstream, 7 and 20 of them currently scoring 1.0. Comparability with
        # the standard harness is worth more than those attempts.
        pyautogui_code.append("FAIL" if infeasible_response else "DONE")

    if not low_level_instruction and pyautogui_code:
        first_code = pyautogui_code[0]
        if first_code == "FAIL":
            low_level_instruction = "Need user input"
        else:
            low_level_instruction = _instruction_from_first_code(first_code)

    return low_level_instruction, pyautogui_code


def _instruction_from_first_code(first_code: str) -> str:
    if first_code == "DONE":
        return "Task completed"
    if first_code == "WAIT":
        return "Waiting"
    if "." in first_code:
        return f"Performing {first_code.split('.', 1)[1].split('(', 1)[0]} action"
    return "Performing action"
