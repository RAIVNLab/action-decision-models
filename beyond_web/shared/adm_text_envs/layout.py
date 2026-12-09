"""Where the shared core and the per-environment folders live.

The code lives in `beyond_web/shared` (this core, `ADM_ROOT`), `beyond_web/webshop` and `beyond_web/alfworld`. A
source name (e.g. `adm_webshop/training/job.sh`, `gigpo/train.py`) is relative to whichever of these folders holds the
file. Names recorded before the 2026-12 reorganization (e.g. `training_gigpo/job.sh`) use the earlier layout and no
longer resolve.
"""
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]
WEBSHOP = CORE.parent / 'webshop'
ALFWORLD = CORE.parent / 'alfworld'
ROOTS = (CORE, WEBSHOP, ALFWORLD)


def source(name):
    """Absolute path of a repository-relative source name, in whichever folder holds it."""
    for root in ROOTS:
        if (root / name).exists():
            return root / name
    return CORE / name


def relname(path):
    """Inverse of `source`: the repository-relative name of a file in any of the folders."""
    path = Path(path).resolve()
    for root in ROOTS:
        try:
            return str(path.relative_to(root))
        except ValueError:
            pass
    raise ValueError(f'{path} is outside {", ".join(map(str, ROOTS))}')


def pythonpath(*extra):
    """PYTHONPATH entries that make the core and the WebShop folder importable."""
    return ':'.join(map(str, (*extra, CORE, WEBSHOP)))
