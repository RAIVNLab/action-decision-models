"""Strict metrics for repository-local, generated OSWorld tasks.

These checks intentionally focus on the requested end state.  They reject
placeholder outputs and avoid depending on the original benchmark gold files.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pdfplumber
from PIL import Image
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
try:
    from skimage.metrics import structural_similarity as _skimage_structural_similarity
except ImportError:  # Keep local artifact validation usable in minimal runtimes.
    _skimage_structural_similarity = None


logger = logging.getLogger("desktopenv.metrics.generated_tasks")


def _structural_similarity(source: np.ndarray, output: np.ndarray) -> float:
    """Use skimage SSIM when available, with a deterministic global fallback."""

    if _skimage_structural_similarity is not None:
        return float(
            _skimage_structural_similarity(
                source,
                output,
                channel_axis=2,
                data_range=255,
            )
        )

    # Global SSIM is less spatially sensitive than windowed SSIM, but preserves
    # the same luminance/contrast/structure terms for local build validation.
    x = source.astype(np.float64)
    y = output.astype(np.float64)
    mean_x = float(x.mean())
    mean_y = float(y.mean())
    variance_x = float(x.var())
    variance_y = float(y.var())
    covariance = float(((x - mean_x) * (y - mean_y)).mean())
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    return ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
        (mean_x**2 + mean_y**2 + c1) * (variance_x + variance_y + c2)
    )


def _existing_file(path: Any) -> bool:
    return isinstance(path, (str, os.PathLike)) and Path(path).is_file()


def _direct_child_names(tree: Any) -> list[str] | None:
    if not isinstance(tree, dict) or not isinstance(tree.get("children"), list):
        return None
    names = []
    for child in tree["children"]:
        if not isinstance(child, dict) or not isinstance(child.get("name"), str):
            return None
        names.append(child["name"])
    return names


def check_directory_entries_exact(result: dict, expected: dict, **options) -> float:
    """Require the direct directory entries to equal an exact filename set."""

    names = _direct_child_names(result)
    wanted = expected.get("expected") if isinstance(expected, dict) else None
    if names is None or not isinstance(wanted, list):
        return 0.0
    return float(len(names) == len(wanted) and set(names) == set(wanted))


def check_directory_entries_include_exclude(result: dict, expected: dict, **options) -> float:
    """Check required and forbidden direct children of a directory."""

    names = _direct_child_names(result)
    if names is None or not isinstance(expected, dict):
        return 0.0
    present = set(names)
    required = set(expected.get("include", []))
    forbidden = set(expected.get("exclude", []))
    return float(required.issubset(present) and present.isdisjoint(forbidden))


def check_generated_bookmark(result: dict, expected: dict, **options) -> float:
    """Require exactly one generated bookmark-bar entry with exact name and URL."""

    if not isinstance(result, dict) or not isinstance(expected, dict):
        return 0.0
    children = result.get("bookmark_bar", {}).get("children")
    if not isinstance(children, list):
        return 0.0
    urls = [item for item in children if isinstance(item, dict) and item.get("type") == "url"]
    wanted_name = expected.get("name")
    wanted_url = expected.get("url")
    return float(
        len(urls) == 1
        and urls[0].get("name") == wanted_name
        and urls[0].get("url") == wanted_url
    )


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_file_sha256(result: Any, expected: Any, **options) -> float:
    """Require one file or an ordered list of files to be byte-identical."""

    actual_files = result if isinstance(result, list) else [result]
    expected_files = expected if isinstance(expected, list) else [expected]
    if len(actual_files) != len(expected_files) or not actual_files:
        return 0.0
    for actual, gold in zip(actual_files, expected_files):
        if not _existing_file(actual) or not _existing_file(gold):
            return 0.0
        if _sha256(str(actual)) != _sha256(str(gold)):
            return 0.0
    return 1.0


def _docx_body_text(document: Document) -> list[str]:
    texts: list[str] = []
    for paragraph in document.paragraphs:
        value = paragraph.text.strip()
        if value:
            texts.append(value)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                value = cell.text.strip()
                if value:
                    texts.append(value)
    return texts


def check_docx_exact_text(result: str, expected: dict, **options) -> float:
    """Require a DOCX to contain exactly one requested non-empty body string."""

    if not _existing_file(result) or not isinstance(expected, dict):
        return 0.0
    wanted = expected.get("text")
    if not isinstance(wanted, str) or not wanted:
        return 0.0
    try:
        return float(_docx_body_text(Document(result)) == [wanted])
    except Exception as exc:
        logger.warning("Could not inspect generated answer DOCX %s: %s", result, exc)
        return 0.0


def _paragraphs_without_empty(document: Document) -> list[str]:
    return [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]


def _table_matrix(table: Any) -> list[list[str]]:
    return [[cell.text.strip() for cell in row.cells] for row in table.rows]


def check_generated_report_table(result: str, expected: dict, **options) -> float:
    """Validate exact report prose, one exact table, and its body position."""

    if not _existing_file(result) or not isinstance(expected, dict):
        return 0.0
    try:
        document = Document(result)
        if _paragraphs_without_empty(document) != expected.get("paragraphs"):
            return 0.0
        if len(document.tables) != 1 or _table_matrix(document.tables[0]) != expected.get("table"):
            return 0.0

        marker = expected.get("marker")
        marker_paragraph = next((p for p in document.paragraphs if p.text.strip() == marker), None)
        if marker_paragraph is None:
            return 0.0
        sibling = marker_paragraph._p.getnext()
        if sibling is None or not sibling.tag.endswith("}tbl"):
            return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("Could not inspect generated report DOCX %s: %s", result, exc)
        return 0.0


def _slide_text(slide: Any) -> list[str]:
    values: list[str] = []
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False):
            text = shape.text.strip()
            if text:
                values.append(text)
    return values


def _nonempty_text_shapes(slide: Any) -> Iterable[Any]:
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False) and shape.text.strip():
            yield shape


def _all_text_sizes_pt(shape: Any) -> list[float | None]:
    sizes: list[float | None] = []
    for paragraph in shape.text_frame.paragraphs:
        for run in paragraph.runs:
            if run.text:
                sizes.append(run.font.size.pt if run.font.size is not None else None)
    return sizes


def check_generated_presentation(result: str, expected: str, **options) -> float:
    """Check exact deck text plus the requested photo height and font sizes."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        actual = Presentation(result)
        initial = Presentation(expected)
        if len(actual.slides) != len(initial.slides):
            return 0.0
        if [_slide_text(s) for s in actual.slides] != [_slide_text(s) for s in initial.slides]:
            return 0.0

        image_slide_index = int(options["image_slide"]) - 1
        text_slide_index = int(options["text_slide"]) - 1
        pictures = [
            shape for shape in actual.slides[image_slide_index].shapes
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
        ]
        initial_pictures = [
            shape for shape in initial.slides[image_slide_index].shapes
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
        ]
        if len(pictures) != 1 or len(initial_pictures) != 1:
            return 0.0

        target_height = float(options["image_height_cm"]) / 2.54 * 914400.0
        if abs(float(pictures[0].height) - target_height) > float(options.get("height_tolerance_emu", 12000)):
            return 0.0
        expected_aspect = float(initial_pictures[0].width) / float(initial_pictures[0].height)
        actual_aspect = float(pictures[0].width) / float(pictures[0].height)
        if abs(actual_aspect / expected_aspect - 1.0) > float(options.get("aspect_tolerance", 0.01)):
            return 0.0

        target_size = float(options["font_size_pt"])
        text_shapes = list(_nonempty_text_shapes(actual.slides[text_slide_index]))
        if not text_shapes:
            return 0.0
        for shape in text_shapes:
            sizes = _all_text_sizes_pt(shape)
            if not sizes or any(size is None or abs(size - target_size) > 0.1 for size in sizes):
                return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("Could not inspect generated presentation %s: %s", result, exc)
        return 0.0


def check_generated_compressed_image(result: str, expected: str, **options) -> float:
    """Validate JPEG type, byte/dimension bounds, aspect ratio, and visual SSIM."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    if os.path.getsize(result) >= int(options["max_size"]):
        return 0.0
    try:
        with Image.open(expected) as source_image, Image.open(result) as output_image:
            if output_image.format != "JPEG":
                return 0.0
            source = source_image.convert("RGB")
            output = output_image.convert("RGB")
            if output.width > int(options["max_width"]) or output.width < int(options.get("min_width", 640)):
                return 0.0
            source_aspect = source.width / source.height
            output_aspect = output.width / output.height
            if abs(output_aspect / source_aspect - 1.0) > float(options["aspect_tolerance"]):
                return 0.0
            resized_source = source.resize(output.size, Image.Resampling.LANCZOS)
            source_array = np.asarray(resized_source, dtype=np.uint8)
            output_array = np.asarray(output, dtype=np.uint8)
            score = _structural_similarity(source_array, output_array)
            return float(score >= float(options["ssim_threshold"]))
    except Exception as exc:
        logger.warning("Could not inspect generated JPEG %s: %s", result, exc)
        return 0.0


def _read_csv_rows(path: str) -> list[list[str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = [[cell.strip() for cell in row] for row in csv.reader(handle)]
    while rows and not any(rows[-1]):
        rows.pop()
    return rows


def compare_csv_normalized(result: str, expected: str, **options) -> float:
    """Compare CSV values independent of BOM, line endings, and outer spaces."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        return float(_read_csv_rows(result) == _read_csv_rows(expected))
    except Exception as exc:
        logger.warning("Could not compare generated CSV %s: %s", result, exc)
        return 0.0


def _normalized_cell_value(value: Any) -> Any:
    """Normalize workbook scalars without hiding meaningful type differences."""

    if value is None:
        return ""
    if isinstance(value, float) and math.isfinite(value):
        return round(value, 10)
    return value


def _workbook_values(path: str) -> dict[str, list[list[Any]]]:
    workbook = load_workbook(path, data_only=False, read_only=True)
    values: dict[str, list[list[Any]]] = {}
    for sheet in workbook.worksheets:
        rows = [
            [_normalized_cell_value(cell.value) for cell in row]
            for row in sheet.iter_rows()
        ]
        while rows and not any(value != "" for value in rows[-1]):
            rows.pop()
        if rows:
            last_nonempty = max(
                (index for row in rows for index, value in enumerate(row) if value != ""),
                default=-1,
            )
            rows = [row[: last_nonempty + 1] for row in rows]
        values[sheet.title] = rows
    return values


def compare_xlsx_values(result: str, expected: str, **options) -> float:
    """Compare sheet names and used cell values, ignoring workbook metadata/style."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        return float(_workbook_values(result) == _workbook_values(expected))
    except Exception as exc:
        logger.warning("Could not compare generated XLSX %s: %s", result, exc)
        return 0.0


def _run_sizes_pt(document: Document) -> list[float | None]:
    sizes: list[float | None] = []
    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            if run.text.strip():
                sizes.append(run.font.size.pt if run.font.size is not None else None)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        if run.text.strip():
                            sizes.append(run.font.size.pt if run.font.size is not None else None)
    return sizes


def check_docx_exact_structure(result: str, expected: dict, **options) -> float:
    """Validate exact paragraphs/tables plus optional placeholders and font size."""

    if not _existing_file(result) or not isinstance(expected, dict):
        return 0.0
    try:
        document = Document(result)
        paragraphs = _paragraphs_without_empty(document)
        tables = [_table_matrix(table) for table in document.tables]
        if "paragraphs" in expected and paragraphs != expected["paragraphs"]:
            return 0.0
        if "tables" in expected and tables != expected["tables"]:
            return 0.0

        all_text = "\n".join([*paragraphs, *(cell for table in tables for row in table for cell in row)])
        if any(token in all_text for token in expected.get("forbidden_substrings", [])):
            return 0.0

        target_size = expected.get("font_size_pt")
        if target_size is not None:
            sizes = _run_sizes_pt(document)
            if not sizes or any(size is None or abs(size - float(target_size)) > 0.1 for size in sizes):
                return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("Could not inspect generated DOCX structure %s: %s", result, exc)
        return 0.0


def compare_json_values(result: str, expected: str, **options) -> float:
    """Compare JSON values while ignoring indentation and object-key order."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        with open(result, "r", encoding="utf-8-sig") as actual_handle:
            actual = json.load(actual_handle)
        with open(expected, "r", encoding="utf-8-sig") as expected_handle:
            wanted = json.load(expected_handle)
        return float(actual == wanted)
    except Exception as exc:
        logger.warning("Could not compare generated JSON %s: %s", result, exc)
        return 0.0


def _normalized_text(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8-sig")
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")).strip() + "\n"


def compare_text_normalized(result: str, expected: str, **options) -> float:
    """Compare UTF-8 text with normalized newlines and trailing whitespace."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        return float(_normalized_text(result) == _normalized_text(expected))
    except Exception as exc:
        logger.warning("Could not compare generated text %s: %s", result, exc)
        return 0.0


def check_python_clamp_function(result: str, expected: dict, **options) -> float:
    """Safely validate a generated one-argument clamp-and-scale function.

    The submitted module is restricted to a small, non-Turing-complete AST
    subset before compilation: one function, no imports, loops, attributes,
    comprehensions, or calls other than ``min`` and ``max``. This accepts
    semantically correct implementations without requiring one gold spelling.
    """

    if not _existing_file(result) or not isinstance(expected, dict):
        return 0.0
    try:
        tree = ast.parse(Path(result).read_text(encoding="utf-8-sig"))
        function_name = expected.get("function_name", "normalize_score")
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return 0.0
        function = tree.body[0]
        if function.name != function_name or len(function.args.args) != 1:
            return 0.0
        if function.args.vararg or function.args.kwarg or function.args.kwonlyargs:
            return 0.0

        allowed_nodes = (
            ast.Module, ast.FunctionDef, ast.arguments, ast.arg,
            ast.Assign, ast.Return, ast.If, ast.Expr,
            ast.IfExp, ast.BoolOp, ast.Compare, ast.BinOp, ast.UnaryOp,
            ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant,
            ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub,
            ast.Add, ast.Sub, ast.Mult,
            ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        )
        for node in ast.walk(tree):
            if not isinstance(node, allowed_nodes):
                return 0.0
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in {"min", "max"}:
                    return 0.0

        namespace: dict[str, Any] = {}
        exec(compile(tree, str(result), "exec"), {"__builtins__": {"min": min, "max": max}}, namespace)
        candidate = namespace.get(function_name)
        if not callable(candidate):
            return 0.0
        minimum = float(expected.get("minimum", 0))
        maximum = float(expected.get("maximum", 100))
        multiplier = float(expected["multiplier"])
        test_values = [minimum - 100, minimum - 1, minimum, minimum + 1, 37, maximum - 1, maximum, maximum + 1, maximum + 100]
        for value in test_values:
            wanted = max(minimum, min(maximum, value)) * multiplier
            actual = candidate(value)
            if isinstance(actual, bool) or not isinstance(actual, (int, float)) or actual != wanted:
                return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("Could not validate generated Python function %s: %s", result, exc)
        return 0.0


def check_pdf_text_structure(result: str, expected: dict, **options) -> float:
    """Require bounded page count and all requested strings in a generated PDF."""

    if not _existing_file(result) or not isinstance(expected, dict):
        return 0.0
    try:
        with pdfplumber.open(result) as document:
            if len(document.pages) < 1 or len(document.pages) > int(expected.get("max_pages", 999)):
                return 0.0
            text = "\n".join(page.extract_text() or "" for page in document.pages)
        required = expected.get("required_substrings", [])
        forbidden = expected.get("forbidden_substrings", [])
        return float(
            isinstance(required, list)
            and all(isinstance(value, str) and value in text for value in required)
            and all(isinstance(value, str) and value not in text for value in forbidden)
        )
    except Exception as exc:
        logger.warning("Could not inspect generated PDF %s: %s", result, exc)
        return 0.0


def check_generated_thumbnail(result: str, expected: str, **options) -> float:
    """Validate PNG format, exact dimensions, aspect-preserving visual content."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        with Image.open(result) as actual_image, Image.open(expected) as gold_image:
            if actual_image.format != "PNG":
                return 0.0
            width = int(options["target_width"])
            height = int(options["target_height"])
            if actual_image.size != (width, height) or gold_image.size != (width, height):
                return 0.0
            actual = np.asarray(actual_image.convert("RGB"), dtype=np.uint8)
            gold = np.asarray(gold_image.convert("RGB"), dtype=np.uint8)
            return float(_structural_similarity(actual, gold) >= float(options.get("ssim_threshold", 0.98)))
    except Exception as exc:
        logger.warning("Could not inspect generated thumbnail %s: %s", result, exc)
        return 0.0


def check_generated_presentation_image(result: str, expected: str, **options) -> float:
    """Require unchanged deck text plus one resized, aspect-preserved picture."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        actual = Presentation(result)
        initial = Presentation(expected)
        if len(actual.slides) != len(initial.slides):
            return 0.0
        if [_slide_text(slide) for slide in actual.slides] != [_slide_text(slide) for slide in initial.slides]:
            return 0.0
        slide_index = int(options["image_slide"]) - 1
        pictures = [shape for shape in actual.slides[slide_index].shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
        initial_pictures = [shape for shape in initial.slides[slide_index].shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
        if len(pictures) != 1 or len(initial_pictures) != 1:
            return 0.0
        target_height = float(options["image_height_cm"]) / 2.54 * 914400.0
        if abs(float(pictures[0].height) - target_height) > float(options.get("height_tolerance_emu", 12000)):
            return 0.0
        expected_aspect = float(initial_pictures[0].width) / float(initial_pictures[0].height)
        actual_aspect = float(pictures[0].width) / float(pictures[0].height)
        return float(abs(actual_aspect / expected_aspect - 1.0) <= float(options.get("aspect_tolerance", 0.012)))
    except Exception as exc:
        logger.warning("Could not inspect generated presentation image edit %s: %s", result, exc)
        return 0.0


def check_generated_presentation_text(result: str, expected: str, **options) -> float:
    """Require unchanged deck text and one slide whose text runs share a size."""

    if not _existing_file(result) or not _existing_file(expected):
        return 0.0
    try:
        actual = Presentation(result)
        initial = Presentation(expected)
        if len(actual.slides) != len(initial.slides):
            return 0.0
        if [_slide_text(slide) for slide in actual.slides] != [_slide_text(slide) for slide in initial.slides]:
            return 0.0
        slide_index = int(options["text_slide"]) - 1
        target_size = float(options["font_size_pt"])
        shapes = list(_nonempty_text_shapes(actual.slides[slide_index]))
        if not shapes:
            return 0.0
        for shape in shapes:
            sizes = _all_text_sizes_pt(shape)
            if not sizes or any(size is None or abs(size - target_size) > 0.1 for size in sizes):
                return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("Could not inspect generated presentation text edit %s: %s", result, exc)
        return 0.0


# ---------------------------------------------------------------------------
# fmt-w1 (datagenv12, 2026-08-18): rule-based presentation/image property
# checks -- the grade=pptx / grade=image siblings of compare_table. The corpus
# had 1/544 formatting tasks against 15.2% of the benchmark because no grade
# could read presentation properties; these two close that gap. Rules are
# validated at generation time (taskgen/gen.py); here every error guards
# itself and returns 0.0, the check_cell convention, so a malformed rule can
# never crash an evaluation.
# Imports are LAZY on purpose: this module is imported by metrics/__init__ at
# harness start, and a missing optional library must not take down every
# evaluator with it.

def _fmt_props_cmp(method: Any, actual: Any, ref: Any) -> bool:
    m = str(method or "eq")
    if m.startswith("approx"):
        try:
            thr = float(m.split(":", 1)[1]) if ":" in m else 0.01
            return abs(float(actual) - float(ref)) <= thr
        except (TypeError, ValueError):
            return False
    if m == "re":
        import re as _re
        return actual is not None and bool(_re.search(str(ref), str(actual)))
    if m in ("eq", "ne"):
        if isinstance(actual, (list, tuple)) or isinstance(ref, (list, tuple)):
            same = list(actual or []) == list(ref or [])
        else:
            same = str(actual).strip().upper() == str(ref).strip().upper()
        return same if m == "eq" else not same
    try:
        a, r = float(actual), float(ref)
    except (TypeError, ValueError):
        return False
    return {"gt": a > r, "ge": a >= r, "lt": a < r, "le": a <= r}.get(m, False)


def _pptx_shape_prop(shape: Any, name: str) -> Any:
    if name in ("left", "top", "width", "height"):
        return getattr(shape, name)
    if name == "fill_color":
        return str(shape.fill.fore_color.rgb)
    tf = shape.text_frame
    if name == "text":
        return tf.text
    if name == "alignment":
        a = tf.paragraphs[0].alignment
        return None if a is None else a.name
    # font properties: first run that states the property explicitly, so an
    # inherited None does not shadow the value the agent actually set
    for para in tf.paragraphs:
        for run in para.runs:
            if name == "font_color":
                c = run.font.color
                if c and c.type is not None:
                    return str(c.rgb)
            elif name == "font_size":
                if run.font.size is not None:
                    return run.font.size.pt
            elif name in ("bold", "italic"):
                v = getattr(run.font, name)
                if v is not None:
                    return v
    return None


def check_pptx_props(result: str, rules: Any = None, **options) -> float:
    try:
        from pptx import Presentation
        prs = Presentation(result)
        slides = list(prs.slides)
        for rule in (rules or []):
            slide = slides[int(rule["slide_idx"])]
            props = rule.get("props") or {}
            if rule.get("type") == "check_shape":
                shape = list(slide.shapes)[int(rule["shape_idx"])]
                for name, spec in props.items():
                    if not _fmt_props_cmp(spec.get("method"),
                                          _pptx_shape_prop(shape, name),
                                          spec.get("ref")):
                        return 0.0
            elif rule.get("type") == "check_slide":
                for name, spec in props.items():
                    if name != "fill_color":
                        return 0.0
                    actual = str(slide.background.fill.fore_color.rgb)
                    if not _fmt_props_cmp(spec.get("method"), actual,
                                          spec.get("ref")):
                        return 0.0
            else:
                return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("check_pptx_props on %s: %s", result, exc)
        return 0.0


def check_image_props(result: str, rules: Any = None, **options) -> float:
    try:
        from PIL import Image
        with Image.open(result) as im:
            props_of = {"mode": im.mode, "width": im.width,
                        "height": im.height, "format": im.format,
                        "size": list(im.size)}
        for rule in (rules or []):
            if rule.get("type") != "check_image":
                return 0.0
            for name, spec in (rule.get("props") or {}).items():
                if name not in props_of:
                    return 0.0
                if not _fmt_props_cmp(spec.get("method"), props_of[name],
                                      spec.get("ref")):
                    return 0.0
        return 1.0
    except Exception as exc:
        logger.warning("check_image_props on %s: %s", result, exc)
        return 0.0
