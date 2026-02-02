"""Config loading utilities."""
from pathlib import Path
from typing import Dict

from .utils import load_yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_airports() -> Dict[str, dict]:
    return load_yaml(CONFIG_DIR / "airports.yaml") or {}


def load_defaults() -> dict:
    return load_yaml(CONFIG_DIR / "defaults.yaml") or {}


def load_sweeps() -> dict:
    return load_yaml(CONFIG_DIR / "sweeps.yaml") or {}
