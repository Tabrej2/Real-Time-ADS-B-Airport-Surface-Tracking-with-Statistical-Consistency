"""Lightweight plotting for sweep surfaces (optional)."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2


def plot_rmse_surface(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    ks = sorted(set(r["k"] for r in data))
    drop = sorted(set(r["p_drop"] for r in data))
    plt.figure(figsize=(6,4))
    for k in ks:
        xs = []
        ys = []
        for d in drop:
            rows = [r for r in data if r["k"]==k and r["p_drop"]==d and r["lat_s"]==0.0 and r["p_out"]==0.0]
            if not rows:
                continue
            xs.append(d)
            ys.append(rows[0]["fixed"]["rmse_m"])
        plt.plot(xs, ys, marker='o', label=f"k={k}")
    plt.xlabel("Radar dropout prob")
    plt.ylabel("RMSE (m)")
    plt.title("Fixed fusion RMSE vs dropout")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_nis_time_series(log_rows: list, out_path: Path, alpha: float = 0.95):
    nis = np.array([r["nis"] for r in log_rows if r.get("nis") is not None], dtype=float)
    dof_vals = np.array([r.get("nis_dof") for r in log_rows if r.get("nis_dof") is not None], dtype=int)
    if nis.size == 0:
        return
    dof = int(np.bincount(dof_vals).argmax()) if dof_vals.size else 2
    lo = float(chi2.ppf((1.0 - alpha) / 2.0, dof))
    hi = float(chi2.ppf(1.0 - (1.0 - alpha) / 2.0, dof))
    plt.figure(figsize=(8, 3))
    plt.plot(nis, label="NIS")
    plt.axhline(lo, color="orange", linestyle="--", label=f"chi2 lo ({alpha:.2f})")
    plt.axhline(hi, color="red", linestyle="--", label=f"chi2 hi ({alpha:.2f})")
    plt.title(f"NIS(t) with bounds (dof={dof}, alpha={alpha})")
    plt.xlabel("update index")
    plt.ylabel("NIS")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def plot_nis_from_json(log_json_path: Path, out_path: Path, alpha: float = 0.95):
    data = json.loads(log_json_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        log_rows = data
    else:
        log_rows = data.get("log_rows") or []
    plot_nis_time_series(log_rows, out_path, alpha=alpha)


def save_nis_plot_if_available(log_rows: list, outdir: Path, stem: str, alpha: float = 0.95):
    if not log_rows:
        return
    outdir.mkdir(parents=True, exist_ok=True)
    plot_nis_time_series(log_rows, outdir / f"{stem}_nis.png", alpha=alpha)
