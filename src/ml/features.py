"""Feature computation for radar reliability model."""
from dataclasses import dataclass
import numpy as np

from ..filter.kalman_cv import KFState

FEATURE_SET_FULL = ["innov_norm", "nis", "dt_since_radar", "speed", "snr_proxy"]
FEATURE_SET_MINIMAL = ["dt_since_radar", "speed", "nis"]


@dataclass
class ReliabilityFeatures:
    innov_norm: float
    nis: float
    dt_since_radar: float
    speed: float
    snr_proxy: float


def compute_features(nu: np.ndarray, S: np.ndarray, st: KFState, dt_since_radar: float, snr_proxy):
    innov_norm = float(np.linalg.norm(nu))
    nis = float(nu.T @ np.linalg.inv(S) @ nu)
    speed = float(np.linalg.norm(st.x[2:4]))
    snr = float(snr_proxy if snr_proxy is not None else 0.0)
    return ReliabilityFeatures(innov_norm=innov_norm, nis=nis, dt_since_radar=float(dt_since_radar), speed=speed, snr_proxy=snr)


def feature_names(feature_set: str) -> list:
    if feature_set == "full":
        return FEATURE_SET_FULL
    if feature_set == "minimal":
        return FEATURE_SET_MINIMAL
    raise ValueError(f"Unknown feature_set={feature_set}")


def feats_to_vec(f: ReliabilityFeatures, feature_set: str = "full"):
    names = feature_names(feature_set)
    vals = []
    for k in names:
        vals.append(float(getattr(f, k)))
    return np.array(vals, dtype=float)
