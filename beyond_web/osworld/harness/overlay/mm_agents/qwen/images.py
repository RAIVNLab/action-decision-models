import base64
import os
from io import BytesIO
from typing import Tuple

from PIL import Image

from mm_agents.utils.qwen_vl_utils import smart_resize


def process_image(image_bytes: bytes) -> str:
    """Resize + re-encode screenshot and return base64 PNG."""
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size

    resized_height, resized_width = smart_resize(
        height=height,
        width=width,
        factor=32,
        max_pixels=int(os.environ.get("OSTG_MAX_PIXELS", 16 * 16 * 4 * 12800)),
    )

    image = image.resize((resized_width, resized_height))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_size_from_bytes(image_bytes: bytes) -> Tuple[int, int]:
    image = Image.open(BytesIO(image_bytes))
    return image.size


def image_size_from_base64(image_b64: str) -> Tuple[int, int]:
    image = Image.open(BytesIO(base64.b64decode(image_b64)))
    return image.size


def adjust_coordinates(
    x: float,
    y: float,
    *,
    coordinate_type: str,
    original_width: int = None,
    original_height: int = None,
    processed_width: int = None,
    processed_height: int = None,
) -> Tuple[int, int]:
    if not (original_width and original_height):
        return int(x), int(y)
    if coordinate_type == "absolute":
        if processed_width and processed_height:
            x_scale = original_width / processed_width
            y_scale = original_height / processed_height
            return int(x * x_scale), int(y * y_scale)
        return int(x), int(y)

    x_scale = original_width / 999
    y_scale = original_height / 999
    return int(x * x_scale), int(y * y_scale)


# --- histcomp: graduated history-image resolution at EVAL, matching the training
# monkeypatch (histcomp/sitecustomize.py). Gated by OSTG_HISTCOMP=1; inert otherwise.
# age=0 is the newest kept frame. 32 px/token, so max_pixels = tokens * 32**2. ---
_HISTCOMP = os.environ.get("OSTG_HISTCOMP", "") == "1"
_HC_SCHED = [(1, 2088960), (4, 1044480), (7, 522240)]   # (max_age_inclusive, max_pixels): age0-1 full / 2-4 half / 5-7 quarter
_HC_OLDEST = 261120                                      # age>=8 -> 1/8


def _hc_max_pixels(age: int) -> int:
    for thr, mp in _HC_SCHED:
        if age <= thr:
            return mp
    return _HC_OLDEST


def downscale_b64_for_age(b64_png: str, age: int) -> str:
    image = Image.open(BytesIO(base64.b64decode(b64_png)))
    w, h = image.size
    rh, rw = smart_resize(height=h, width=w, factor=32, max_pixels=_hc_max_pixels(age))
    if (rw, rh) == (w, h):
        return b64_png
    image = image.resize((rw, rh))
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
