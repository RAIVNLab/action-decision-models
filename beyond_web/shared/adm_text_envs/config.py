"""Load scientific YAML while relocating only known installation paths."""
import yaml
from .runtime import resolve_path


def relocate(value):
    if isinstance(value, dict):
        return {key: relocate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item) for item in value]
    return resolve_path(value) if isinstance(value, str) else value


def load_config(text):
    return relocate(yaml.safe_load(text))
