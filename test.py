#!/usr/bin/env python3
"""Real-time ADSB.lol evaluation harness.

Polls ADSB.lol in a small radius, maintains rolling buffers per ICAO, and runs
fusion in two modes: fixed covariance and ML-adaptive (optional). Computes
metrics (including NIS) on a rolling basis and can emit JSONL logs.
"""
import argparse
import json
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List
import math

import numpy as np
import requests
from tqdm import tqdm

from src.config import load_defaults, load_airports
from src.filter.kalman_cv import run_adsb_only_kf, rts_smoother
from src.filter.fusion import run_fusion
from src.ml.train import load_mlp
from src.ml.inference import NormedML
from src.preprocess.enu import latlon_to_enu_m, enu_frame_metadata
from src.sim.radar_simulator import RadarSimConfig, simulate_radar_from_reference
from src.experiments.metrics import compute_metrics
from src.experiments.plot import save_nis_plot_if_available
from src.utils import set_seed

# Configurable defaults so you can run without flags
DEFAULT_AIRPORT = "OMDB"
DEFAULT_DIST_NM = 5.0
DEFAULT_POLL_S = 2.0
DEFAULT_DURATION_S = 180.0
DEFAULT_MODE = "both"  # fixed, ml, or both
DEFAULT_MODEL_PATH = "data/ATL/ml/mlp_logalpha.npz"
DEFAULT_RT_ROOT = "RT_OUT"


def parse_iso_z(s: str) -> float:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return dt.timestamp()


def adsblol_url(lat: float, lon: float, dist_nm: float) -> str:
    return f"https://api.adsb.lol/v2/lat/{lat:.5f}/lon/{lon:.5f}/dist/{dist_nm:.2f}"


def to_tracklet(buf: Deque[dict], lat0: float, lon0: float) -> List[dict]:
    pts = []
    for r in buf:
        t = r.get("t_server") or r.get("t_wall") or time.time()
        lat = r.get("lat")
        lon = r.get("lon")
        if lat is None or lon is None:
            continue
        x, y = latlon_to_enu_m(float(lat), float(lon), lat0, lon0)
        gs = r.get("gs_kt")
        speed_mps = float(gs) * 0.514444 if gs is not None else None
        heading = r.get("track_deg")
        pts.append({
            "t": float(t),
            "x": x,
            "y": y,
            "alt_m": None,
            "speed_mps": speed_mps,
            "heading_deg": heading if heading is None else float(heading),
            "icao24": r.get("icao24", ""),
        })
    return sorted(pts, key=lambda p: p["t"])


def run_eval(tracklet: List[dict], defaults: dict, ml_model: NormedML | None, alpha_bounds, radar_cfg: RadarSimConfig):
    if len(tracklet) < 5:
        return None
    R_adsb = np.diag(defaults.get("reference", {}).get("R_adsb_diag", [25.0, 25.0])).astype(float)
    R_radar_base = np.diag(defaults.get("radar", {}).get("R_radar_diag", [9.0, 9.0])).astype(float)
    q_acc = defaults.get("fusion", {}).get("q_acc", 2.0)

    adsb_f = run_adsb_only_kf(tracklet, R_adsb=R_adsb, q_acc=q_acc)
    ref = rts_smoother(adsb_f, q_acc=q_acc)
    radar = simulate_radar_from_reference(ref, radar_cfg)

    # fixed
    est_fixed, log_fixed = run_fusion(tracklet, radar, R_adsb, R_radar_base, q_acc, ml_model=None)
    m_fixed = compute_metrics(est_fixed, ref, log_rows=log_fixed)

    res = {
        "fixed": {
            "metrics": m_fixed.__dict__,
            "alpha_stats": {"mean": 1.0, "min": 1.0, "max": 1.0},
            "log_rows": log_fixed,
        }
    }

    if ml_model is not None:
        est_ml, log_ml = run_fusion(tracklet, radar, R_adsb, R_radar_base, q_acc,
                                    ml_model=ml_model, alpha_bounds=alpha_bounds)
        alphas = [r["alpha"] for r in log_ml if "alpha" in r]
        m_ml = compute_metrics(est_ml, ref, log_rows=log_ml)
        res["ml"] = {
            "metrics": m_ml.__dict__,
            "alpha_stats": {
                "mean": float(np.mean(alphas)) if alphas else None,
                "min": float(np.min(alphas)) if alphas else None,
                "max": float(np.max(alphas)) if alphas else None,
            },
            "log_rows": log_ml,
        }
    return res


def _mean_metrics(rows: List[dict], mode: str) -> dict | None:
    ms = [r.get(f"{mode}_metrics") for r in rows if r.get(f"{mode}_metrics")]
    if not ms:
        return None
    summary = {}
    keys = {
        k
        for m in ms
        for k, v in m.items()
        if isinstance(v, (int, float)) and not (math.isnan(v) if isinstance(v, float) else False)
    }
    for k in keys:
        vals = [
            m[k]
            for m in ms
            if isinstance(m.get(k), (int, float)) and not (math.isnan(m[k]) if isinstance(m[k], float) else False)
        ]
        if vals:
            summary[f"{k}_mean"] = float(np.mean(vals))
    return summary


def main():
    ap = argparse.ArgumentParser("adsb-realtime-test")
    ap.add_argument("--airport", type=str, default=DEFAULT_AIRPORT, help="Airport code (uses configs/airports.yaml lat0/lon0)")
    ap.add_argument("--lat", type=float, default=None, help="Center latitude (deg). Required if --airport not set.")
    ap.add_argument("--lon", type=float, default=None, help="Center longitude (deg). Required if --airport not set.")
    ap.add_argument("--dist-nm", type=float, default=DEFAULT_DIST_NM, help="Radius to poll (nautical miles).")
    ap.add_argument("--poll-s", type=float, default=DEFAULT_POLL_S)
    ap.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    ap.add_argument("--t0-iso", type=str, default=None, help="Deterministic log time origin, e.g. 2026-01-26T02:00:00Z")
    ap.add_argument("--rolling-n", type=int, default=60)
    ap.add_argument("--mode", choices=["fixed", "ml", "both"], default=DEFAULT_MODE, help="Which pipelines to run.")
    ap.add_argument("--use-ml", action="store_true", help="Deprecated; same as --mode ml/both. Kept for compatibility.")
    ap.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--out-jsonl", type=str, default=None)
    ap.add_argument("--plot-dir", type=str, default=None, help="Optional directory to save NIS plots.")
    ap.add_argument("--out-root", type=str, default=DEFAULT_RT_ROOT, help="Base directory for realtime outputs.")
    ap.add_argument("--noise-k", type=float, default=4.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--latency", type=float, default=1.0)
    ap.add_argument("--p-outlier", type=float, default=0.03)
    args = ap.parse_args()

    set_seed(0)
    defaults = load_defaults()
    alpha_bounds = tuple(defaults.get("fusion", {}).get("alpha_bounds", [0.5, 50.0]))

    # Resolve center location
    airports = load_airports()
    if args.lat is None or args.lon is None:
        if not args.airport:
            ap.error("Provide either --airport or both --lat and --lon.")
        ap_cfg = airports.get(args.airport)
        if not ap_cfg or "lat0" not in ap_cfg or "lon0" not in ap_cfg:
            ap.error(f"--airport {args.airport} missing lat0/lon0 in configs/airports.yaml")
        args.lat = float(ap_cfg["lat0"])
        args.lon = float(ap_cfg["lon0"])

    run_fixed = args.mode in ("fixed", "both")
    run_ml = args.mode in ("ml", "both") or args.use_ml

    ml_model = None
    if run_ml:
        ckpt = Path(args.model_path) if args.model_path else Path("data") / "ATL" / "ml" / "mlp_logalpha.npz"
        mlp, mu, sd = load_mlp(ckpt)
        mlp.feature_set = getattr(mlp, "feature_set", "full")
        ml_model = NormedML(mlp, mu, sd)

    url = adsblol_url(args.lat, args.lon, args.dist_nm)
    sess = requests.Session()
    t0 = parse_iso_z(args.t0_iso) if args.t0_iso else time.time()
    t_end = time.time() + args.duration_s

    # Prepare output dirs
    ap_code_for_path = args.airport or "custom"
    stamp = datetime.fromtimestamp(t0, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_out = Path(args.out_root) / ap_code_for_path / stamp
    base_out.mkdir(parents=True, exist_ok=True)
    if args.out_jsonl is None:
        args.out_jsonl = base_out / "realtime.jsonl"
    if args.plot_dir is None:
        args.plot_dir = base_out / "plots"

    buf: Dict[str, Deque[dict]] = defaultdict(lambda: deque(maxlen=args.rolling_n))
    out_f = open(args.out_jsonl, "a") if args.out_jsonl else None
    enu_meta = enu_frame_metadata(args.lat, args.lon, None)

    max_iters = max(1, math.ceil(args.duration_s / args.poll_s))
    poll_idx = 0
    radar_cfg = RadarSimConfig(
        R_base=np.diag(defaults.get("radar", {}).get("R_radar_diag", [9.0, 9.0])).astype(float),
        noise_scale_k=float(args.noise_k),
        p_dropout=float(args.dropout),
        latency_s=float(args.latency),
        p_outlier=float(args.p_outlier),
    )

    all_rows: List[dict] = []

    bar = tqdm(range(max_iters), desc="polls", unit="poll")
    for _ in bar:
        if time.time() >= t_end:
            break
        poll_idx += 1
        t_poll = time.time()
        try:
            r = sess.get(url, timeout=(5, 30))
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            bar.write(f"[test] poll error: {e}")
            time.sleep(max(0.0, args.poll_s - (time.time() - t_poll)))
            continue

        now_server = data.get("now", None)
        for s in data.get("ac", []):
            icao = s.get("hex")
            lat = s.get("lat")
            lon = s.get("lon")
            if icao is None or lat is None or lon is None:
                continue
            t_server = float(now_server) - float(s.get("seen_pos", 0.0)) if now_server is not None else time.time()
            buf[icao].append({
                "t_wall": time.time(),
                "t_server": t_server,
                "icao24": icao,
                "lat": lat,
                "lon": lon,
                "gs_kt": s.get("gs"),
                "track_deg": s.get("track"),
                "alt_baro": s.get("alt_baro"),
                "gnd": s.get("gnd"),
                "seen_pos": s.get("seen_pos"),
                "rssi": s.get("rssi"),
            })

        # evaluate periodically
        summary_rows = []
        for icao, dq in list(buf.items()):
            if len(dq) < 10:
                continue
            tl = to_tracklet(dq, args.lat, args.lon)
            res = run_eval(tl, defaults, ml_model if run_ml else None, alpha_bounds, radar_cfg)
            if res is None:
                continue
            row = {
                "t_log": t0 + (time.time() - t0),
                "icao24": icao,
                "fixed_metrics": res.get("fixed", {}).get("metrics") if res.get("fixed") else None,
                "ml_metrics": res.get("ml", {}).get("metrics") if res.get("ml") else None,
                "alpha_stats": res.get("ml", {}).get("alpha_stats") if res.get("ml") else None,
                "enu_frame": enu_meta,
            }
            summary_rows.append(row)
            all_rows.append(row)
            if out_f:
                out_f.write(json.dumps(row) + "\n")
            if args.plot_dir:
                plot_dir = Path(args.plot_dir)
                plot_dir.mkdir(parents=True, exist_ok=True)
                save_nis_plot_if_available(res["fixed"]["log_rows"], plot_dir, stem=f"{icao}_fixed", alpha=0.95)
                if res.get("ml"):
                    save_nis_plot_if_available(res["ml"]["log_rows"], plot_dir, stem=f"{icao}_ml", alpha=0.95)

        if summary_rows:
            bar.write(f"[test] polls={poll_idx} tracked={len(buf)} evaluated={len(summary_rows)} url={url}")
        bar.set_postfix(tracked=len(buf), evaluated=len(summary_rows))

        dt = time.time() - t_poll
        time.sleep(max(0.0, args.poll_s - dt))

    if out_f:
        out_f.close()

    # write summary means (fixed/ml) similar to sweep averages
    if all_rows:
        summary = {}
        fixed = _mean_metrics(all_rows, "fixed")
        if fixed:
            summary["fixed"] = fixed
        ml = _mean_metrics(all_rows, "ml")
        if ml:
            summary["ml"] = ml
        if summary:
            out_summary = base_out / "realtime_summary.json"
            out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[test] wrote summary {out_summary}")


if __name__ == "__main__":
    main()
