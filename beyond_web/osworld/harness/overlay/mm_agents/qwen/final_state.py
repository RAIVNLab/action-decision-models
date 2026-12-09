"""Harvest the VM's end-of-episode disk state for the strong judge.

Why (measured 2026-08-31): four judge configurations -- every frame vs the
last 8, agent reasoning vs none, closing statement vs none -- all admit
~70-80% of the same 16 adjudicated bad trajectories. The failures are
systematic, not flaky, and they share one shape: the decisive fact is not
in the pixels. A file was never saved, was saved under another format, or
carries a name that does not match its content. More frames and more agent
testimony cannot fix that; a transcript of what is actually on disk can.

Transcription runs HOST-side on purpose: the eval VM has no openpyxl or
python-pptx (that is exactly why fixtures ship as prebuilt bytes).
"""
import io
import json
import logging
import os
import time
import zipfile

logger = logging.getLogger("desktopenv.final_state")

TEXTUAL = (".txt", ".csv", ".json", ".md", ".py", ".sh", ".html", ".htm",
           ".xml", ".yaml", ".yml", ".log", ".ini", ".conf", ".tsv")
OFFICE = (".xlsx", ".ods", ".odt", ".docx", ".odp", ".pptx")
MAX_FILES = 20
MAX_BYTES = 5_000_000
MAX_CHARS = 4000
BUDGET_S = 60

LIST_CMD = r"""
import json, os
# No time cutoff: the host clock and the VM clock are not the same clock
# (measured 2026-08-31 -- a host timestamp filtered out every file). The VM
# boots from a clean snapshot, so /home/user holds what the setup planted
# plus what the agent did.
#
# Dotted directories are excluded wholesale: they are application state, and
# on the first pass they ate the entire transcription budget (18 of 20 slots
# went to VS Code logs, Xorg logs and GIMP tag files). A task that genuinely
# targets a config file names it, so those come back through the explicit
# EXTRA paths the runner may add later.
# /home/user/server is OSWorld's own VM agent (main.py, pyxcursor.py, its
# screenshots and logs); requirement.txt is its pip manifest. Harness
# furniture, never task content.
HARNESS = ('/home/user/server', '/home/user/requirement.txt')
# Dotted paths are application state and mostly noise -- on the first pass
# 18 of 20 transcription slots went to VS Code logs, Xorg logs and GIMP tag
# files. But a settings task's whole outcome LIVES in a dotfile (45% of our
# os tasks are settings work, and 2 of 16 adjudicated judge errors turned on
# a Thunderbird prefs.js and an autocorrect table). So: block the known
# noise, keep the known config stores.
KEEP_DOT = ('/.thunderbird/', '/.config/libreoffice/', '/.config/GIMP/',
            '/.mozilla/firefox/', '/.config/autostart/', '/.local/share/applications/')
NOISE = ('/.cache', '/.config/Code', '/.config/google-chrome', '/.config/chromium',
         '/.local/share/xorg', '/.local/share/gvfs-metadata', '/.local/share/Trash',
         '/.dbus', '/.gnupg', '/.java', '/.local/share/recently-used')
out = []
for root, dirs, files in os.walk('/home/user'):
    if root.startswith(HARNESS[0]) or any(n in root for n in NOISE):
        dirs[:] = []
        continue
    if '/.' in root and not any(k in root + '/' for k in KEEP_DOT):
        continue
    for n in files:
        p = os.path.join(root, n)
        if p in HARNESS:
            continue
        try:
            st = os.stat(p)
        except OSError:
            continue
        out.append({'path': p, 'size': st.st_size, 'mtime': st.st_mtime})
# Sort task files ahead of application state. Pure mtime ordering let
# app state eat 92% of the transcription budget (measured on 15 snapshots:
# 275 of 300 transcribed items were dotfiles, leaving 1-2 real task files
# per trajectory). A dotfile only earns a slot after every plain file has one.
print(json.dumps(sorted(out, key=lambda r: ('/.' in r['path'], -r['mtime']))[:200]))
"""


def _odf_text(data, ext):
    """ODF (.odp/.odt/.ods) is NOT OOXML -- python-pptx and openpyxl cannot
    open it (measured: both raise "no member '/[Content_Types].xml'").
    Parse content.xml directly; for a deck, split on draw:page so the judge
    sees slide boundaries."""
    import re
    z = zipfile.ZipFile(io.BytesIO(data))
    xml = z.read("content.xml").decode("utf-8", "replace")

    def flat(chunk):
        chunk = re.sub(r"</text:p>", " | ", chunk)
        return " ".join(re.sub(r"<[^>]+>", " ", chunk).split())

    def body(chunk):
        # drop the split tag's own attributes, keep what is inside it
        j = chunk.find(">")
        return flat(chunk[j + 1:] if j >= 0 else chunk)

    if ext == ".odp":
        pages = re.split(r"<draw:page\b", xml)[1:]
        return "\n".join("[slide %d] %s" % (i, body(p)[:400])
                          for i, p in enumerate(pages, 1)) or flat(xml)
    if ext == ".ods":
        tables = re.split(r"<table:table\b", xml)[1:]
        return "\n".join("[sheet %d] %s" % (i, body(t)[:600])
                          for i, t in enumerate(tables, 1)) or flat(xml)
    return flat(xml)


def _transcribe(name, data):
    """Bytes -> the text a judge can read. Host-side: needs openpyxl and
    python-pptx, which the VM does not have. Dispatch is by CONTAINER
    format (ODF zip vs OOXML zip), not by "office file" -- the libraries
    are not interchangeable."""
    ext = os.path.splitext(name)[1].lower()
    try:
        if ext in TEXTUAL:
            return data.decode("utf-8", "replace")[:MAX_CHARS]
        if ext in (".odp", ".odt", ".ods"):
            return _odf_text(data, ext)[:MAX_CHARS]
        if ext == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
            lines = []
            for ws in wb.worksheets:
                cells = ["%s=%r" % (c.coordinate, c.value)
                         for row in ws.iter_rows() for c in row
                         if c.value is not None]
                lines.append("[sheet %s] %s" % (ws.title, " ".join(cells)))
            return "\n".join(lines)[:MAX_CHARS]
        if ext == ".pptx":
            from pptx import Presentation
            p = Presentation(io.BytesIO(data))
            out = []
            for i, sl in enumerate(p.slides, 1):
                title = sl.shapes.title.text if sl.shapes.title else ""
                body = " // ".join(sh.text_frame.text for sh in sl.shapes
                                   if sh.has_text_frame)
                notes = ""
                if sl.has_notes_slide and sl.notes_slide.notes_text_frame:
                    notes = sl.notes_slide.notes_text_frame.text
                out.append("[slide %d] %s | %s%s"
                           % (i, title, body,
                              (" | notes: " + notes) if notes else ""))
            return "\n".join(out)[:MAX_CHARS]
        if ext == ".docx":
            import re
            z = zipfile.ZipFile(io.BytesIO(data))
            xml = z.read("word/document.xml").decode("utf-8", "replace")
            return " ".join(re.sub(r"<[^>]+>", " ", xml).split())[:MAX_CHARS]
        if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".pdf"):
            # Not the pixels -- the container. One adjudicated judge error was
            # `cp x.png y.jpg`: the name said JPEG, the bytes were PNG, and
            # the judge read the filename as proof.
            MAGIC = ((b"\x89PNG", "PNG"), (b"\xff\xd8\xff", "JPEG"),
                     (b"GIF8", "GIF"), (b"BM", "BMP"),
                     (b"RIFF", "WEBP-or-RIFF"), (b"%PDF", "PDF"))
            kind = next((n for sig, n in MAGIC if data.startswith(sig)),
                        "unknown")
            note = "" if kind.lower().startswith(ext[1:3].lower()) else \
                "  <-- extension says %s" % ext[1:].upper()
            size = ""
            try:
                from PIL import Image
                im = Image.open(io.BytesIO(data))
                size = " %dx%d" % im.size
            except Exception:  # noqa: BLE001
                pass
            return "[binary %s%s, %d bytes]%s" % (kind, size, len(data), note)
    except Exception as e:  # noqa: BLE001
        return "(unreadable %s: %s)" % (ext, str(e)[:80])
    return None          # other binary: the listing still shows name and size


def baseline(env):
    """File census taken inside the VM after setup, before the agent runs.
    Compared at harvest time this yields exactly what the agent touched --
    no clock arithmetic across machines, no heuristic about which file is
    the product. Returns {path: (size, mtime)}; {} if the census fails."""
    try:
        raw = env.controller.execute_python_command(LIST_CMD)
        txt = raw.get("output") if isinstance(raw, dict) else raw
        return {r["path"]: (r["size"], r["mtime"]) for r in json.loads(txt or "[]")}
    except Exception as e:  # noqa: BLE001
        logger.warning("final_state baseline failed: %s", e)
        return {}


def _rank(row, base, declared):
    """Transcription priority. Blind mtime ordering cannot tell a product
    from application state (measured: 92% of the budget went to GIMP and
    LibreOffice config). Rank by what we actually know:
      0 the agent created or changed it   -- the product, by definition
      1 the task named it                 -- even unchanged, "it did not
                                             change" is itself evidence
      2 any other plain file              -- context
      3 application state (dotted path)   -- only if slots remain
    """
    p = row["path"]
    dotted = "/." in p
    was = base.get(p)
    changed = base and (was is None or was != (row["size"], row["mtime"]))
    # Application state is rewritten just by launching the app -- GIMP alone
    # touched 63 files (profilerc, pluginrc, themerc...) in one measured run,
    # and "changed" alone would rank all of them above the task's product.
    # So dotted paths never outrank a plain file, changed or not.
    if dotted:
        return 3 if not changed else 2.5
    if not base:                       # census failed: fall back to old order
        return 2
    if changed:
        return 0
    return 1 if p in declared else 2


def harvest(env, result_dir, started_at=None, base=None, declared=()):
    t0 = time.time()
    state = {"listing": [], "files": {}, "truncated": False}
    try:
        env.controller.execute_python_command(
            "import subprocess" )   # warm the channel; ignore result
        raw = env.controller.execute_python_command(LIST_CMD)
        # the controller returns the process output dict on this harness
        txt = raw.get("output") if isinstance(raw, dict) else raw
        listing = json.loads(txt) if txt else []
    except Exception as e:  # noqa: BLE001
        logger.warning("final_state listing failed: %s", e)
        listing = []
    base = base or {}
    declared = set(declared or ())
    for row in listing:
        row["rank"] = _rank(row, base, declared)
    listing.sort(key=lambda r: (r["rank"], -r["mtime"]))
    state["listing"] = listing
    state["changed"] = sum(1 for r in listing if r["rank"] == 0)
    for row in listing:
        if len(state["files"]) >= MAX_FILES or time.time() - t0 > BUDGET_S:
            state["truncated"] = True
            break
        ext = os.path.splitext(row["path"])[1].lower()
        if ext not in TEXTUAL + OFFICE or row["size"] > MAX_BYTES:
            continue
        try:
            data = env.controller.get_file(row["path"])
        except Exception as e:  # noqa: BLE001
            logger.warning("get_file %s failed: %s", row["path"], e)
            continue
        if not data:
            continue
        text = _transcribe(os.path.basename(row["path"]), data)
        if text is not None:
            state["files"][row["path"]] = text
    try:
        with open(os.path.join(result_dir, "final_state.json"), "w",
                  encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        logger.warning("final_state write failed: %s", e)
    logger.info("final_state: %d files (%d changed by agent), %d transcribed, %.1fs",
                len(listing), state.get("changed", 0), len(state["files"]),
                time.time() - t0)
    return state
