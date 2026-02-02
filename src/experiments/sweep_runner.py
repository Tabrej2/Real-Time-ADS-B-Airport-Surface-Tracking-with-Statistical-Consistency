"""Stress-test sweeps over radar degradations."""
import json
from pathlib import Path
from typing import List
import itertools

import numpy as np
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

from ..filter.kalman_cv import run_adsb_only_kf, rts_smoother
from ..sim.radar_simulator import RadarSimConfig, simulate_radar_from_reference
from ..filter.fusion import run_fusion
from ..experiments.metrics import compute_metrics
from ..utils import ensure_dir
from ..preprocess.enu import enu_frame_metadata


def _mean_metrics(rows: list) -> dict:
    out = {}
    if not rows:
        return out
    keys = sorted({k for r in rows for k in r.keys()})
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = float(np.nanmean(vals)) if vals else None
    return out


def _percent_improvement(fixed_avg: dict, other_avg: dict, higher_is_better: set) -> dict:
    out = {}
    for k, fv in fixed_avg.items():
        ov = other_avg.get(k)
        if not isinstance(fv, (int, float)) or not isinstance(ov, (int, float)) or fv == 0:
            continue
        if k in higher_is_better:
            out[k] = (ov - fv) / abs(fv) * 100.0
        else:
            out[k] = (fv - ov) / abs(fv) * 100.0
    return out


def sweep(tracklets: List[List[dict]], cfg_lists: dict, outdir: Path, R_adsb, R_radar_base, q_acc: float,
          ml_model=None, alpha_bounds=(0.5, 50.0), use_rts: bool = True, max_tracklets: int = 10,
          mode: str = "both", neg_control_alpha: float = 1.0, enu_lat0: float | None = None, enu_lon0: float | None = None):
    ensure_dir(outdir)
    k_list = cfg_lists["k_list"]
    drop_list = cfg_lists["dropout_list"]
    lat_list = cfg_lists["latency_list"]
    out_list = cfg_lists["outlier_list"]

    eval_tls = tracklets[:max_tracklets]
    results = []
    cfg_grid = list(itertools.product(k_list, drop_list, lat_list, out_list))
    for (k, p, lat, pout) in tqdm(cfg_grid, desc="sweep configs"):
        cfg = RadarSimConfig(R_base=R_radar_base, noise_scale_k=float(k), p_dropout=float(p), latency_s=float(lat), p_outlier=float(pout))
        m_fixed = []
        m_ml = []
        m_neg = []
        for tl in eval_tls:
            adsb_f = run_adsb_only_kf(tl, R_adsb=R_adsb, q_acc=q_acc)
            ref = rts_smoother(adsb_f, q_acc=q_acc) if use_rts else adsb_f
            radar = simulate_radar_from_reference(ref, cfg)
            # fixed
            est_fixed, log_fixed = run_fusion(tl, radar, R_adsb, R_radar_base, q_acc,
                                              ml_model=None)
            m_fixed.append(compute_metrics(est_fixed, ref, log_rows=log_fixed))
            # ml normal
            if mode in ("ml", "both") and ml_model is not None:
                est_ml, log_ml = run_fusion(tl, radar, R_adsb, R_radar_base, q_acc,
                                            ml_model=ml_model, alpha_bounds=alpha_bounds, ml_mode="normal")
                m_ml.append(compute_metrics(est_ml, ref, log_rows=log_ml))
            # negative control (frozen alpha)
            if mode == "negative_control":
                est_nc, log_nc = run_fusion(tl, radar, R_adsb, R_radar_base, q_acc,
                                            ml_model=ml_model, alpha_bounds=alpha_bounds,
                                            ml_mode="frozen", ml_alpha_frozen=neg_control_alpha)
                m_neg.append(compute_metrics(est_nc, ref, log_rows=log_nc))

        def agg(ms: List):
            if not ms:
                return {}
            rows = []
            for m in ms:
                rows.append(m.__dict__ if hasattr(m, "__dict__") else m)
            return _mean_metrics(rows)

        cfg_desc = {"k": k, "p_drop": p, "lat_s": lat, "p_out": pout}
        results.append({"mode": "fixed", "config": cfg_desc, "metrics": agg(m_fixed)})
        if m_ml:
            results.append({"mode": "ml", "config": cfg_desc, "metrics": agg(m_ml)})
        if m_neg:
            results.append({"mode": "negative_control", "config": cfg_desc, "metrics": agg(m_neg)})

        print(f"[sweep] k={k} drop={p} lat={lat} out={pout} fixed_rmse={agg(m_fixed).get('rmse_m')}")

    meta = None
    if enu_lat0 is not None and enu_lon0 is not None:
        meta = enu_frame_metadata(enu_lat0, enu_lon0, None)
    results_payload = {"enu_frame": meta, "results": results} if meta else results
    (outdir / "sweep_results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    # summary averages
    summary = {"avg": {}, "improvement_pct_vs_fixed": {}}
    modes_present = sorted({r["mode"] for r in results})
    metrics_by_mode = {m: [r["metrics"] for r in results if r["mode"] == m] for m in modes_present}
    avg_by_mode = {m: _mean_metrics(metrics_by_mode[m]) for m in modes_present}
    summary["avg"] = avg_by_mode
    higher_is_better = {"continuity", "nis_in_bounds_frac"}
    if "fixed" in avg_by_mode:
        base = avg_by_mode["fixed"]
        for m in modes_present:
            if m == "fixed":
                continue
            summary["improvement_pct_vs_fixed"][m] = _percent_improvement(base, avg_by_mode[m], higher_is_better)
    if meta:
        summary["enu_frame"] = meta
    (outdir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results
