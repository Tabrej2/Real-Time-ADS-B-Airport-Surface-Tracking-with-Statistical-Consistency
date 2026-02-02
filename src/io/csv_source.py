"""CSV-first ADS-B ingestion utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from ..preprocess.enu import latlon_to_enu_m

REQUIRED_COLUMNS = [
    "t_server_ms",
    "snapshot_seq",
    "icao24",
    "lat",
    "lon",
    "onground",
    "velocity_mps",
    "track_deg",
    "baroaltitude_m",
    "seen_pos_s",
]


def infer_airport_from_meta(meta: Union[str, Path, dict, None]) -> Optional[str]:
    """Return airport code from meta path or dict if available."""
    if meta is None:
        return None
    if isinstance(meta, (str, Path)):
        path = Path(meta)
        if not path.exists():
            return None
        try:
            meta_dict = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    elif isinstance(meta, dict):
        meta_dict = meta
    else:
        return None
    return meta_dict.get("airport")


def load_csv(csv_path: Path) -> pd.DataFrame:
    """Load ADSB.lol structured CSV and enforce required columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    df = df.copy()
    df = df.dropna(subset=["lat", "lon"])

    # normalize types
    df["icao24"] = df["icao24"].astype(str).str.strip()
    df = df[df["icao24"] != ""]
    df["t_server_ms"] = pd.to_numeric(df["t_server_ms"], errors="coerce")
    df["snapshot_seq"] = pd.to_numeric(df["snapshot_seq"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    for col in ["velocity_mps", "track_deg", "baroaltitude_m", "seen_pos_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["t_server_ms", "lat", "lon"])
    df = df.reset_index(drop=True)
    return df


def compute_enu(df: pd.DataFrame, lat0: float, lon0: float) -> pd.DataFrame:
    """Append local ENU coordinates (x, y meters) to dataframe."""
    xs = []
    ys = []
    for lat, lon in zip(df["lat"], df["lon"]):
        x, y = latlon_to_enu_m(float(lat), float(lon), float(lat0), float(lon0))
        xs.append(x)
        ys.append(y)
    out = df.copy()
    out["x"] = xs
    out["y"] = ys
    return out
