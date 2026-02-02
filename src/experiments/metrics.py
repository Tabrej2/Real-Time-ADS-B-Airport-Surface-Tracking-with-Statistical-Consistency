"""Evaluation metrics vs reference trajectory."""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy.stats import chi2
except Exception:
    chi2 = None


@dataclass
class Metrics:
    rmse_m: float
    p95_m: float
    max_m: float
    continuity: float
    nis_mean: float | None = None
    nis_p95: float | None = None
    nis_in_bounds_frac: float | None = None
    nis_alpha: float | None = None
    nis_dof_mode: int | None = None
    nis_bound_lo: float | None = None
    nis_bound_hi: float | None = None


def _chi2_bounds(dof: int, alpha: float) -> Tuple[float, float]:
    if chi2 is None:
        raise RuntimeError("SciPy is required for NIS bounds; install scipy.")
    lo = float(chi2.ppf((1.0 - alpha) / 2.0, dof))
    hi = float(chi2.ppf(1.0 - (1.0 - alpha) / 2.0, dof))
    return lo, hi


def add_nis_metrics(metrics: Dict, log_rows: List[dict], nis_alpha: float = 0.95) -> Dict:
    nis_vals = np.array([r.get("nis") for r in log_rows if r.get("nis") is not None], dtype=float)
    dof_vals = np.array([r.get("nis_dof") for r in log_rows if r.get("nis_dof") is not None], dtype=int)

    if nis_vals.size == 0:
        metrics.update({
            "nis_mean": None,
            "nis_p95": None,
            "nis_in_bounds_frac": None,
            "nis_alpha": nis_alpha,
            "nis_dof_mode": None,
            "nis_bound_lo": None,
            "nis_bound_hi": None,
        })
        return metrics

    dof = int(np.bincount(dof_vals).argmax()) if dof_vals.size else 2
    lo, hi = _chi2_bounds(dof=dof, alpha=nis_alpha)
    in_bounds = (nis_vals >= lo) & (nis_vals <= hi)

    metrics.update({
        "nis_mean": float(np.mean(nis_vals)),
        "nis_p95": float(np.percentile(nis_vals, 95)),
        "nis_in_bounds_frac": float(np.mean(in_bounds)),
        "nis_alpha": nis_alpha,
        "nis_dof_mode": dof,
        "nis_bound_lo": lo,
        "nis_bound_hi": hi,
    })
    return metrics


def compute_metrics(est: list, ref: list, log_rows: List[dict] | None = None, nis_alpha: float = 0.95) -> Metrics:
    if len(est) == 0 or len(ref) == 0:
        return Metrics(rmse_m=float("nan"), p95_m=float("nan"), max_m=float("nan"), continuity=0.0)

    t_est = np.array([s.t for s in est], dtype=float)
    x_est = np.array([s.x[0] for s in est], dtype=float)
    y_est = np.array([s.x[1] for s in est], dtype=float)

    t_ref = np.array([s.t for s in ref], dtype=float)
    x_ref = np.array([s.x[0] for s in ref], dtype=float)
    y_ref = np.array([s.x[1] for s in ref], dtype=float)

    mask = (t_ref >= t_est.min()) & (t_ref <= t_est.max())
    if mask.sum() < 5:
        return Metrics(rmse_m=float("nan"), p95_m=float("nan"), max_m=float("nan"), continuity=0.0)

    tr = t_ref[mask]
    xe = np.interp(tr, t_est, x_est)
    ye = np.interp(tr, t_est, y_est)

    dx = xe - x_ref[mask]
    dy = ye - y_ref[mask]
    err = np.sqrt(dx * dx + dy * dy)

    rmse = float(np.sqrt(np.mean(err ** 2)))
    p95 = float(np.percentile(err, 95))
    mx = float(np.max(err))
    continuity = float(mask.mean())

    metrics = Metrics(rmse_m=rmse, p95_m=p95, max_m=mx, continuity=continuity)
    metrics_dict = metrics.__dict__
    if log_rows is not None:
        metrics_dict = add_nis_metrics(metrics_dict, log_rows, nis_alpha=nis_alpha)
        metrics = Metrics(**metrics_dict)
    return metrics
