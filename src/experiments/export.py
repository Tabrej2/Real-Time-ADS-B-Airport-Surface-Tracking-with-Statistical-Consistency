"""Export helpers for fusion logs and results."""
import csv
import json
from pathlib import Path
from typing import Dict, List

from ..filter.kalman_cv import KFState
from ..preprocess.enu import enu_frame_metadata
from .plot import save_nis_plot_if_available


def write_fusion_log(path: Path, rows: List[dict]):
    fieldnames = list(rows[0].keys()) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_states(path: Path, states: List[KFState]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump([{"t": s.t, "x": s.x.tolist(), "P": s.P.tolist()} for s in states], f)


def write_metrics_json(path: Path, metrics: Dict, enu_meta: Dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": metrics}
    if enu_meta:
        payload["enu_frame"] = enu_meta
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_metrics_with_frame(path: Path, metrics: Dict, lat0: float, lon0: float, alt0_m: float | None = None):
    meta = enu_frame_metadata(lat0, lon0, alt0_m)
    write_metrics_json(path, metrics, enu_meta=meta)


def write_fusion_log_with_plots(path: Path, rows: List[dict], plot_dir: Path | None = None, alpha: float = 0.95):
    write_fusion_log(path, rows)
    if plot_dir:
        save_nis_plot_if_available(rows, plot_dir, stem=path.stem, alpha=alpha)
