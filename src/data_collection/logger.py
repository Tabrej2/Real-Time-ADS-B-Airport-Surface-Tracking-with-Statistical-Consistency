"""Simple JSONL logger for raw API polls."""
from pathlib import Path
from typing import Any, Dict

from ..utils import ensure_dir, save_jsonl


class PollLogger:
    def __init__(self, path: Path):
        self.path = path
        self.rows = []
        ensure_dir(path.parent)

    def append(self, response: Dict[str, Any], meta: Dict[str, Any]):
        self.rows.append({"meta": meta, "response": response})

    def flush(self):
        save_jsonl(self.path, self.rows)
