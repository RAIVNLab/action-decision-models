"""Site-specific roots, configured by environment variables.

OPENWEBRL_RUNTIME_ROOT  run artifacts, venvs, caches and downloaded sources (default: <web>/runtime)
ADM_CHECKPOINT_ROOT     model checkpoints, e.g. OpenWebRL-4B-SFT and ADM-Decoder-4B (default: <web>/checkpoints)
ADM_COLLECTION_ROOT     lookahead collection data (default: <runtime>/lookahead-collection), laid out as
                          parallel10/shards/   first collected states       fast1k/           pipelined collection
                          recollect/           second-proposer collection   recollect/p16/    ADM training data
                          record-replay/jobs/  registry/                    controlled/       controlled-rollout data
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def runtime_path(rel: str = "") -> Path:
    return Path(os.environ.get("OPENWEBRL_RUNTIME_ROOT", REPO_ROOT / "runtime")) / rel


def collection_path(rel: str = "") -> Path:
    return Path(os.environ.get("ADM_COLLECTION_ROOT") or runtime_path("lookahead-collection")) / rel


def checkpoint_path(rel: str = "") -> Path:
    return Path(os.environ.get("ADM_CHECKPOINT_ROOT", REPO_ROOT / "checkpoints")) / rel


def repo_path(rel: str = "") -> Path:
    return REPO_ROOT / rel


def adm_source_root() -> Path:
    """Folder holding the ADM prompt builder selection_prompt.py: openwebrl/adm/, or another folder given as
    ADM_SOURCE_ROOT."""
    return Path(os.environ.get("ADM_SOURCE_ROOT", REPO_ROOT / "openwebrl" / "adm"))
