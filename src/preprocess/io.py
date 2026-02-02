"""I/O helpers for preprocessed tracklets."""
import json
from pathlib import Path
from typing import List


def save_tracklets(path: Path, tracklets: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(tracklets, f)


def load_tracklets(path: Path) -> List[List[dict]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    blob = json.loads(path.read_text(encoding="utf-8"))
    return [tl["points"] if isinstance(tl, dict) and "points" in tl else tl for tl in blob]
