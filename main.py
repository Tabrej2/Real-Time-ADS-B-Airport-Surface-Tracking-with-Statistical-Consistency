#!/usr/bin/env python3
"""Entry-point CLI for ML-Assisted Multi-Sensor Fusion prototype.

Commands (CSV-first):
  import-csv  - Copy provided ADS-B CSV/meta/raw into data/<airport>/raw
  preprocess  - Build ENU tracklets from structured CSV (no network)
  reference   - Build ADS-B-only reference (KF + optional RTS)
  train-ml    - Train reliability model (log alpha) using radar simulation labels
  sweep       - Stress-test radar degradations with/without ML fusion
"""
import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import load_airports, load_defaults, load_sweeps
from src.io.csv_source import compute_enu, infer_airport_from_meta, load_csv
from src.preprocess.io import save_tracklets, load_tracklets
from src.preprocess.enu import enu_frame_metadata
from src.preprocess.reference import build_reference, save_reference, RefConsistencyConfig
from src.sim.radar_simulator import RadarSimConfig, simulate_radar_from_reference
from src.filter.fusion import run_fusion
from src.ml.train import train_mlp_dataset, load_mlp
from src.ml.inference import NormedML
from src.experiments.sweep_runner import sweep as sweep_runner
from src.experiments.export import write_fusion_log_with_plots
from src.utils import ensure_dir, set_seed

# Tunable defaults (edit here instead of hunting through argparse)
DEFAULT_DATA_ROOT = "data"
DEFAULT_AIRPORT = "ATL"  # e.g., "ATL"; set here to avoid repeating in CLI calls
DEFAULT_INPUT_CSV = "/Users/tabrej/ISRO/Sensor/data/atl_adsb_2026-01-24T204347Z.csv"
DEFAULT_INPUT_META = "/Users/tabrej/ISRO/Sensor/data/atl_adsb_2026-01-24T204347Z.meta.json"
DEFAULT_INPUT_RAW = "/Users/tabrej/ISRO/Sensor/data/atl_adsb_2026-01-24T204347Z.raw.jsonl"
DEFAULT_TRAIN_EPOCHS = 200
DEFAULT_TRAIN_LR = 1e-2
DEFAULT_TRAIN_HIDDEN = 16
DEFAULT_TRAIN_MAX_TRACKLETS = 50
DEFAULT_SWEEP_MAX_TRACKLETS = 10
DEFAULT_MIN_TRACKLET_LEN = 5  # minimum points per tracklet kept in preprocess
DEFAULT_GAP_S = 60.0  # default tracklet break gap seconds

def _airport_cfg(code: Optional[str]) -> Optional[dict]:
    if not code:
        return None
    airports = load_airports()
    return airports.get(code)


def _load_meta(meta_path: Optional[str]) -> Optional[Dict[str, Any]]:
    if meta_path is None:
        return None
    path = Path(meta_path)
    if not path.exists():
        print(f"[import-csv] WARN: meta file not found at {meta_path}; continuing without meta.")
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_airport(args: argparse.Namespace, meta: Optional[Dict[str, Any]]) -> str:
    meta_airport = infer_airport_from_meta(meta) if meta is not None else None
    code = args.airport or meta_airport or DEFAULT_AIRPORT
    if not code:
        raise SystemExit("Airport not provided; use --airport or supply meta.json with 'airport'.")
    return code


def _resolve_origin(meta: Optional[Dict[str, Any]], airport: str) -> Tuple[float, float]:
    if meta:
        if "lat0" in meta and "lon0" in meta:
            return float(meta["lat0"]), float(meta["lon0"])
        bbox = meta.get("bbox") if isinstance(meta, dict) else None
        if bbox and all(k in bbox for k in ["lat_min", "lat_max", "lon_min", "lon_max"]):
            lat0 = 0.5 * (float(bbox["lat_min"]) + float(bbox["lat_max"]))
            lon0 = 0.5 * (float(bbox["lon_min"]) + float(bbox["lon_max"]))
            return lat0, lon0
    ap_cfg = _airport_cfg(airport)
    if ap_cfg:
        if "lat0" in ap_cfg and "lon0" in ap_cfg:
            return float(ap_cfg["lat0"]), float(ap_cfg["lon0"])
        if all(k in ap_cfg for k in ["lat_min", "lat_max", "lon_min", "lon_max"]):
            lat0 = 0.5 * (float(ap_cfg["lat_min"]) + float(ap_cfg["lat_max"]))
            lon0 = 0.5 * (float(ap_cfg["lon_min"]) + float(ap_cfg["lon_max"]))
            return lat0, lon0
    raise SystemExit(
        "Could not determine ENU origin. Provide --input-meta with bbox or add lat0/lon0 to configs/airports.yaml."
    )


def _nan_to_none(v):
    return None if pd.isna(v) else v


def _write_tracklets(pre_dir: Path, tracklets: List[dict], enu_meta: dict | None = None):
    out_parquet = pre_dir / "tracklets_enu.parquet"
    out_json = pre_dir / "tracklets_enu.json"
    meta_path = pre_dir / "tracklets_enu.meta.json"
    try:
        rows = []
        for tl in tracklets:
            for p in tl["points"]:
                rows.append({"tracklet_id": tl["tracklet_id"], **p})
        df = pd.DataFrame(rows)
        df.to_parquet(out_parquet, index=False)
        print(f"[preprocess] wrote {out_parquet}")
    except Exception as e:  # pandas missing or failure
        save_tracklets(out_json, tracklets)
        print(f"[preprocess] pandas unavailable ({e}); wrote {out_json}")
    if enu_meta:
        meta_path.write_text(json.dumps({"enu_frame": enu_meta}, indent=2), encoding="utf-8")
        print(f"[preprocess] wrote {meta_path}")


def _segment_tracklets_from_df(df: pd.DataFrame, gap_s: float, min_len: int = DEFAULT_MIN_TRACKLET_LEN) -> List[List[dict]]:
    tracklets: List[List[dict]] = []
    for icao24, grp in df.groupby("icao24"):
        g = grp.sort_values(["t_server_ms", "snapshot_seq"])
        cur: List[dict] = []
        last_t = None
        last_callsign = None
        for row in g.itertuples(index=False):
            t_server_ms = _nan_to_none(getattr(row, "t_server_ms"))
            if t_server_ms is None:
                continue
            t_s = float(t_server_ms) / 1000.0
            callsign = getattr(row, "callsign", None)
            if last_t is not None and ((t_s - last_t) > gap_s or callsign != last_callsign):
                if cur and len(cur) >= min_len:
                    tracklets.append(cur)
                cur = []
            snapshot_seq_raw = _nan_to_none(getattr(row, "snapshot_seq"))
            snapshot_seq = int(snapshot_seq_raw) if snapshot_seq_raw is not None else None
            point = {
                "t": t_s,
                "icao24": row.icao24,
                "snapshot_seq": snapshot_seq,
                "t_server_ms": int(t_server_ms),
                "lat": _nan_to_none(getattr(row, "lat")),
                "lon": _nan_to_none(getattr(row, "lon")),
                "x": row.x,
                "y": row.y,
                "alt_m": _nan_to_none(getattr(row, "baroaltitude_m")),
                "speed_mps": _nan_to_none(getattr(row, "velocity_mps")),
                "heading_deg": _nan_to_none(getattr(row, "track_deg")),
                "on_ground": None if pd.isna(getattr(row, "onground")) else bool(getattr(row, "onground")),
                "seen_pos_s": _nan_to_none(getattr(row, "seen_pos_s")),
                "callsign": callsign,
            }
            cur.append(point)
            last_t = t_s
            last_callsign = callsign
        if cur and len(cur) >= min_len:
            tracklets.append(cur)
    return tracklets


def import_csv_into_data_root(
    csv_path: str,
    meta_path: Optional[str],
    raw_path: Optional[str],
    airport: Optional[str],
    data_root: str,
):
    meta = _load_meta(meta_path)
    airport_code = _resolve_airport(argparse.Namespace(airport=airport), meta)
    dest_raw = Path(data_root) / airport_code / "raw"
    ensure_dir(dest_raw)

    csv_src = Path(csv_path)
    if not csv_src.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    csv_dst = dest_raw / csv_src.name
    shutil.copy2(csv_src, csv_dst)
    print(f"[import-csv] copied CSV -> {csv_dst}")

    if meta_path:
        meta_src = Path(meta_path)
        meta_dst = dest_raw / meta_src.name
        shutil.copy2(meta_src, meta_dst)
        print(f"[import-csv] copied meta -> {meta_dst}")

    if raw_path:
        raw_src = Path(raw_path)
        if raw_src.exists():
            raw_dst = dest_raw / raw_src.name
            shutil.copy2(raw_src, raw_dst)
            print(f"[import-csv] copied raw -> {raw_dst}")
        else:
            print(f"[import-csv] WARN: raw jsonl not found at {raw_path}; skipping")


def cmd_import_csv(args: argparse.Namespace):
    import_csv_into_data_root(
        csv_path=args.csv,
        meta_path=args.meta,
        raw_path=args.raw,
        airport=args.airport,
        data_root=args.data_root,
    )


def _latest_csv_and_meta(data_root: str, airport: str) -> Tuple[Path, Optional[Path]]:
    raw_dir = Path(data_root) / airport / "raw"
    csv_candidates = sorted(raw_dir.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}. Run import-csv or supply --input-csv.")
    csv_path = csv_candidates[-1]
    meta_candidate = csv_path.with_suffix(".meta.json")
    meta_path = meta_candidate if meta_candidate.exists() else None
    return csv_path, meta_path


def preprocess_from_csv(
    csv_path: str,
    meta_path: Optional[str],
    airport: Optional[str],
    data_root: str,
    gap_s: float,
):
    meta = _load_meta(meta_path)
    airport_code = _resolve_airport(argparse.Namespace(airport=airport), meta)
    lat0, lon0 = _resolve_origin(meta, airport_code)
    enu_meta = enu_frame_metadata(lat0, lon0, None)

    df = load_csv(Path(csv_path))
    df = df.sort_values(["icao24", "t_server_ms", "snapshot_seq"])
    df = compute_enu(df, lat0, lon0)

    tracklets = _segment_tracklets_from_df(df, gap_s=gap_s, min_len=DEFAULT_MIN_TRACKLET_LEN)
    pre_dir = Path(data_root) / airport_code / "pre"
    ensure_dir(pre_dir)
    out = [{"tracklet_id": i, "icao24": tl[0]["icao24"] if tl else "", "points": tl} for i, tl in enumerate(tracklets)]
    _write_tracklets(pre_dir, out, enu_meta=enu_meta)
    print(f"[preprocess] airport={airport_code} tracklets={len(out)}")


def preprocess_from_data_root(
    airport: str,
    data_root: str,
    gap_s: float,
):
    if not airport:
        raise SystemExit("preprocess --source data-root requires --airport.")
    csv_path, meta_path = _latest_csv_and_meta(data_root, airport)
    preprocess_from_csv(str(csv_path), str(meta_path) if meta_path else None, airport, data_root, gap_s)


def cmd_preprocess(args: argparse.Namespace):
    defaults = load_defaults()
    gap_s = args.gap_s if args.gap_s is not None else defaults.get("preprocess", {}).get("gap_s", DEFAULT_GAP_S)

    if args.source == "csv":
        if args.input_csv is None:
            raise SystemExit("preprocess --source csv requires --input-csv.")
        preprocess_from_csv(
            csv_path=args.input_csv,
            meta_path=args.input_meta,
            airport=args.airport,
            data_root=args.data_root,
            gap_s=gap_s,
        )
    else:
        try:
            preprocess_from_data_root(
                airport=args.airport,
                data_root=args.data_root,
                gap_s=gap_s,
            )
        except FileNotFoundError:
            # fallback to default input CSV if data-root lacks files
            preprocess_from_csv(
                csv_path=DEFAULT_INPUT_CSV,
                meta_path=DEFAULT_INPUT_META,
                airport=args.airport,
                data_root=args.data_root,
                gap_s=gap_s,
            )


def _load_tracklets_any(ap_code: str, data_root: str):
    if not ap_code:
        raise SystemExit("Airport code required for downstream steps.")
    pre_dir = Path(data_root) / ap_code / "pre"
    pq = pre_dir / "tracklets_enu.parquet"
    js = pre_dir / "tracklets_enu.json"
    if pq.exists():
        import pandas as pd

        df = pd.read_parquet(pq)
        tracklets = []
        for tid, g in df.groupby("tracklet_id"):
            pts = g.sort_values("t")
            tracklets.append([{k: row[k] for k in ["t", "x", "y", "alt_m", "speed_mps", "heading_deg", "icao24"] if k in row}
                              for row in pts.to_dict(orient="records")])
        return tracklets
    if js.exists():
        blob = load_tracklets(js)
        return [[{**p} for p in tl] if isinstance(tl, list) else tl["points"] for tl in blob]
    raise FileNotFoundError(f"Missing preprocessed tracklets in {pre_dir}")


def cmd_reference(args: argparse.Namespace):
    defaults = load_defaults()
    q_acc = defaults.get("reference", {}).get("q_acc", 2.0)
    R_adsb_diag = defaults.get("reference", {}).get("R_adsb_diag", [25.0, 25.0])
    use_rts = args.method == "rts" or (args.method is None and defaults.get("reference", {}).get("use_rts", True))
    R_adsb = np.diag(R_adsb_diag).astype(float)

    airport = _resolve_airport(args, None)
    tls = _load_tracklets_any(airport, args.data_root)
    out_path = Path(args.data_root) / airport / "reference" / "reference.json"
    ensure_dir(out_path.parent)
    cons_cfg = RefConsistencyConfig(
        ref_low_speed_mps=defaults.get("reference", {}).get("ref_low_speed_mps", 8.0),
        ref_accel_gate_mps2=defaults.get("reference", {}).get("ref_accel_gate_mps2", 1.5),
        ref_turn_gate_deg_s=defaults.get("reference", {}).get("ref_turn_gate_deg_s", 25.0),
        ref_q_scale_noncv=defaults.get("reference", {}).get("ref_q_scale_noncv", 10.0),
    )
    refs, modes = build_reference(tls, R_adsb=R_adsb, q_acc=q_acc, use_rts=use_rts, consistency_cfg=cons_cfg)
    ap_cfg = _airport_cfg(airport)
    enu_meta = None
    if ap_cfg and "lat0" in ap_cfg and "lon0" in ap_cfg:
        enu_meta = {
            "enu_origin_lat": float(ap_cfg["lat0"]),
            "enu_origin_lon": float(ap_cfg["lon0"]),
            "enu_origin_alt_m": None,
            "x_east_y_north_z_up": True,
        }
    save_reference(out_path, refs, modes=modes, enu_meta=enu_meta)
    print(f"[reference] wrote {out_path}")


def cmd_train_ml(args: argparse.Namespace):
    defaults = load_defaults()
    R_adsb = np.diag(defaults.get("reference", {}).get("R_adsb_diag", [25.0, 25.0])).astype(float)
    R_radar_base = np.diag(defaults.get("radar", {}).get("R_radar_diag", [9.0, 9.0])).astype(float)
    q_acc = defaults.get("fusion", {}).get("q_acc", 2.0)
    ks = load_sweeps().get("noise_scale_k", [1, 2, 4, 8, 16])
    airport = _resolve_airport(args, None)
    tls = _load_tracklets_any(airport, args.data_root)
    save_path = Path(args.data_root) / airport / "ml" / "mlp_logalpha.npz"
    ensure_dir(save_path.parent)
    train_mlp_dataset(
        tracklets=tls,
        ks=ks,
        R_adsb=R_adsb,
        R_radar_base=R_radar_base,
        q_acc=q_acc,
        hidden=args.hidden,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
        use_rts=args.use_rts,
        max_tracklets=args.max_tracklets,
        save_path=save_path,
        feature_set=args.feature_set,
    )
    print(f"[train-ml] saved {save_path}")


def cmd_sweep(args: argparse.Namespace):
    defaults = load_defaults()
    sweeps = load_sweeps()
    R_adsb = np.diag(defaults.get("reference", {}).get("R_adsb_diag", [25.0, 25.0])).astype(float)
    R_radar_base = np.diag(defaults.get("radar", {}).get("R_radar_diag", [9.0, 9.0])).astype(float)
    q_acc = defaults.get("fusion", {}).get("q_acc", 2.0)
    alpha_bounds = tuple(defaults.get("fusion", {}).get("alpha_bounds", [0.5, 50.0]))

    airport = _resolve_airport(args, None)
    tls = _load_tracklets_any(airport, args.data_root)
    ml_model = None
    if args.use_ml or args.mode in ("ml", "both", "negative_control"):
        mlp, mu, sd = load_mlp(Path(args.data_root) / airport / "ml" / "mlp_logalpha.npz")
        ml_model = NormedML(mlp, mu, sd)

    outdir = Path(args.outdir)
    results = sweep_runner(
        tracklets=tls,
        cfg_lists={
            "k_list": sweeps.get("noise_scale_k", [1, 2, 4, 8, 16]),
            "dropout_list": sweeps.get("p_dropout", [0.0, 0.1]),
            "latency_list": sweeps.get("latency_s", [0.0, 1.0]),
            "outlier_list": sweeps.get("p_outlier", [0.0, 0.01]),
        },
        outdir=outdir,
        R_adsb=R_adsb,
        R_radar_base=R_radar_base,
        q_acc=q_acc,
        ml_model=ml_model,
        alpha_bounds=alpha_bounds,
        use_rts=args.use_rts,
        max_tracklets=args.max_tracklets,
        mode=args.mode,
        neg_control_alpha=args.neg_alpha,
        enu_lat0=_airport_cfg(airport).get("lat0") if _airport_cfg(airport) else None,
        enu_lon0=_airport_cfg(airport).get("lon0") if _airport_cfg(airport) else None,
    )

    # optionally compute a quick sample log & metrics for first grid point
    if args.export_logs and results:
        # use first config on first tracklet
        k0 = results[0]["k"]
        cfg = RadarSimConfig(R_base=R_radar_base, noise_scale_k=float(k0))
        tl0 = tls[0]
        adsb_f = sweep_runner.run_adsb_only_kf(tl0, R_adsb=R_adsb, q_acc=q_acc) if hasattr(sweep_runner, 'run_adsb_only_kf') else None
        # reuse utilities directly
        from src.filter.kalman_cv import run_adsb_only_kf, rts_smoother
        from src.filter.fusion import run_fusion
        ref = rts_smoother(run_adsb_only_kf(tl0, R_adsb=R_adsb, q_acc=q_acc), q_acc=q_acc) if args.use_rts else run_adsb_only_kf(tl0, R_adsb=R_adsb, q_acc=q_acc)
        radar = simulate_radar_from_reference(ref, cfg)
        est_fixed, log_fixed = run_fusion(tl0, radar, R_adsb, R_radar_base, q_acc, ml_model=None)
        log_path = outdir / "fusion_logs" / "sample_fixed.csv"
        write_fusion_log_with_plots(log_path, [dict(r) if isinstance(r, dict) else r.__dict__ for r in log_fixed], plot_dir=outdir / "fusion_logs")
        if ml_model:
            est_ml, log_ml = run_fusion(tl0, radar, R_adsb, R_radar_base, q_acc, ml_model=ml_model, alpha_bounds=alpha_bounds)
            write_fusion_log_with_plots(outdir / "fusion_logs" / "sample_ml.csv", [dict(r) if isinstance(r, dict) else r.__dict__ for r in log_ml], plot_dir=outdir / "fusion_logs")
        print(f"[sweep] sample fusion logs exported under {outdir/'fusion_logs'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("ml-fusion")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="Project data root (default: data/)")
    p.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (e.g., ATL). If omitted, infer from meta.json when available.")
    p.add_argument("--input-csv", default=DEFAULT_INPUT_CSV, help="Path to ADSB.lol structured CSV (disables any API collection).")
    p.add_argument("--input-meta", default=DEFAULT_INPUT_META, help="Path to matching meta.json (optional but recommended).")

    sub = p.add_subparsers(dest="cmd", required=True)

    imp = sub.add_parser("import-csv", help="Import already-collected ADS-B CSV/meta/raw into data/<airport>/raw/")
    imp.add_argument("--csv", default=DEFAULT_INPUT_CSV, help="Path to structured CSV")
    imp.add_argument("--meta", default=DEFAULT_INPUT_META, help="Path to meta.json")
    imp.add_argument("--raw", default=DEFAULT_INPUT_RAW, help="Path to raw.jsonl (optional)")
    imp.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (optional; defaults to DEFAULT_AIRPORT)")
    imp.set_defaults(func=cmd_import_csv)

    pr = sub.add_parser("preprocess", help="Build ENU tracklets from CSV (no API).")
    pr.add_argument(
        "--source",
        choices=["csv", "data-root"],
        default="csv",
        help="csv = use --input-csv directly; data-root = use imported raw files.",
    )
    pr.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S, help="Split tracklets if time gap exceeds this (seconds).")
    pr.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (optional; defaults to DEFAULT_AIRPORT)")
    pr.set_defaults(func=cmd_preprocess)

    ref = sub.add_parser("reference", help="Build ADS-B-only reference (KF or RTS).")
    ref.add_argument("--method", choices=["kf", "rts"], default=None)
    ref.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (optional; defaults to DEFAULT_AIRPORT)")
    ref.set_defaults(func=cmd_reference)

    tm = sub.add_parser("train-ml", help="Train reliability model from simulated radar labels.")
    tm.add_argument("--max-tracklets", type=int, default=DEFAULT_TRAIN_MAX_TRACKLETS)
    tm.add_argument("--hidden", type=int, default=DEFAULT_TRAIN_HIDDEN)
    tm.add_argument("--lr", type=float, default=DEFAULT_TRAIN_LR)
    tm.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_EPOCHS)
    tm.add_argument("--seed", type=int, default=0)
    tm.add_argument("--use-rts", action="store_true")
    tm.add_argument("--feature-set", choices=["full", "minimal"], default="full")
    tm.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (optional; defaults to DEFAULT_AIRPORT)")
    tm.set_defaults(func=cmd_train_ml)

    sw = sub.add_parser("sweep", help="Run radar degradation sweeps.")
    sw.add_argument("--outdir", required=True)
    sw.add_argument("--max-tracklets", type=int, default=DEFAULT_SWEEP_MAX_TRACKLETS)
    sw.add_argument("--mode", choices=["fixed", "ml", "both", "negative_control"], default="both")
    sw.add_argument("--neg-alpha", type=float, default=1.0, help="Frozen alpha for negative_control mode.")
    sw.add_argument("--use-ml", action="store_true")
    sw.add_argument("--use-rts", action="store_true")
    sw.add_argument("--export-logs", action="store_true")
    sw.add_argument("--airport", default=DEFAULT_AIRPORT, help="Airport code (optional; defaults to DEFAULT_AIRPORT)")
    sw.set_defaults(func=cmd_sweep)

    return p


def main():
    args = build_parser().parse_args()
    set_seed(0)
    args.func(args)


if __name__ == "__main__":
    main()
