"""Build pseudo ground truth from ADS-B via KF + optional RTS smoothing."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..filter.kalman_cv import run_adsb_only_kf, rts_smoother
from ..utils import ensure_dir


@dataclass
class RefConsistencyConfig:
    ref_low_speed_mps: float = 8.0
    ref_accel_gate_mps2: float = 1.5
    ref_turn_gate_deg_s: float = 25.0
    ref_q_scale_noncv: float = 10.0


def _wrap_angle_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _estimate_velocity(pos_enu: np.ndarray, ts: np.ndarray) -> np.ndarray:
    v = np.zeros_like(pos_enu, dtype=float)
    for t in range(1, len(ts)):
        dt = max(1e-3, float(ts[t] - ts[t - 1]))
        v[t] = (pos_enu[t] - pos_enu[t - 1]) / dt
    if len(ts) > 1:
        v[0] = v[1]
    return v


def build_q_scale_from_consistency(vxy: np.ndarray, ts: np.ndarray, cfg: RefConsistencyConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      q_scale_t: (T,) floats scaling process noise per step.
      ref_mode_used: (T,) array of strings: "cv" or "cv_q_inflated".
    """
    T = len(ts)
    q_scale = np.ones(T, dtype=float)
    mode = np.array(["cv"] * T, dtype=object)

    speed = np.linalg.norm(vxy, axis=1)
    heading = np.degrees(np.arctan2(vxy[:, 0], vxy[:, 1]))  # east,north

    for t in range(1, T):
        dt = max(1e-3, float(ts[t] - ts[t - 1]))
        a = (vxy[t] - vxy[t - 1]) / dt
        a_mag = float(np.linalg.norm(a))
        dhead = _wrap_angle_deg(float(heading[t] - heading[t - 1]))
        turn_rate = abs(dhead) / dt  # deg/s
        low_speed = float(speed[t]) <= cfg.ref_low_speed_mps
        noncv = (low_speed and a_mag >= cfg.ref_accel_gate_mps2) or (turn_rate >= cfg.ref_turn_gate_deg_s)
        if noncv:
            q_scale[t] = cfg.ref_q_scale_noncv
            mode[t] = "cv_q_inflated"

    return q_scale, mode


def build_reference(tracklets: List[List[dict]], R_adsb: np.ndarray, q_acc: float, use_rts: bool = True,
                    consistency_cfg: Optional[RefConsistencyConfig] = None):
    refs = []
    modes = []
    cfg = consistency_cfg or RefConsistencyConfig()
    for tl in tracklets:
        ts = np.array([p["t"] for p in tl], dtype=float)
        pos = np.array([[p["x"], p["y"]] for p in tl], dtype=float)
        vxy = _estimate_velocity(pos, ts)
        q_scale_t, ref_mode_used = build_q_scale_from_consistency(vxy=vxy, ts=ts, cfg=cfg)
        filt = run_adsb_only_kf(tl, R_adsb=R_adsb, q_acc=q_acc, q_scale_t=q_scale_t)
        ref = rts_smoother(filt, q_acc=q_acc) if use_rts else filt
        refs.append(ref)
        modes.append(ref_mode_used)
    return refs, modes


def save_reference(path: Path, refs: List[List], modes: Optional[List[np.ndarray]] = None, enu_meta: Optional[Dict] = None):
    ensure_dir(path.parent)
    blob = []
    for i, ref in enumerate(refs):
        mode_arr = modes[i] if modes is not None and i < len(modes) else None
        states = []
        for j, s in enumerate(ref):
            row = {"t": s.t, "x": s.x.tolist(), "P": s.P.tolist()}
            if mode_arr is not None and j < len(mode_arr):
                row["ref_mode_used"] = str(mode_arr[j])
            states.append(row)
        item = {"tracklet_id": i, "states": states}
        if enu_meta:
            item["enu_frame"] = enu_meta
        blob.append(item)
    path.write_text(json.dumps(blob, indent=2), encoding="utf-8")
