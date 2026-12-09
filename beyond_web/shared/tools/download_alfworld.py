"""Fetch official ALFWorld assets without pulling optional actor checkpoints."""
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

root = Path(os.environ["ALFWORLD_DATA"])
root.mkdir(parents=True, exist_ok=True)
assets = [
    ("0.2.2", "json_2.1.1_json.zip"),
    ("0.2.2", "json_2.1.1_pddl.zip"),
    ("0.4.2", "json_2.1.3_tw-pddl.zip"),
    ("0.2.2", "mrcnn_alfred_objects_sep13_004.pth"),
]
records = []
for version, name in assets:
    url = f"https://github.com/alfworld/alfworld/releases/download/{version}/{name}"
    dest = root / ("detectors" if name.endswith(".pth") else "downloads") / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print("Downloading", name, flush=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    records.append({"url": url, "sha256": digest, "bytes": dest.stat().st_size})
    if name.endswith(".zip"):
        with zipfile.ZipFile(dest) as archive:
            for item in archive.infolist():
                target = (root / item.filename).resolve()
                if root.resolve() not in target.parents and target != root.resolve():
                    raise ValueError("Unsafe archive path")
            archive.extractall(root)
    print("Ready", name, flush=True)
logic = root / "logic"
logic.mkdir(exist_ok=True)
vendor = Path(os.environ["ADM_ROOT"]) / "vendor/alfworld/alfworld/data"
for name in ("alfred.pddl", "alfred.twl2"):
    shutil.copy2(vendor / name, logic / name)
(root / "asset_manifest.json").write_text(json.dumps(records, indent=2))
print("ALFWorld assets ready", flush=True)
