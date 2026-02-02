"""Generate synthetic surface radar measurements from reference trajectory."""
import dataclasses
import random
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..filter.kalman_cv import KFState


@dataclass
class RadarSimConfig:
    radar_rate_hz: float = 1.0
    R_base: np.ndarray = dataclasses.field(default_factory=lambda: np.diag([9.0, 9.0]).astype(float))
    noise_scale_k: float = 1.0
    p_dropout: float = 0.0
    latency_s: float = 0.0
    p_outlier: float = 0.0
    outlier_sigma_m: float = 80.0
    snr_on: bool = True


@dataclass
class RadarMeas:
    t: float
    x: float
    y: float
    is_valid: bool
    snr_proxy: Optional[float] = None


def simulate_radar_from_reference(ref_states: List[KFState], cfg: RadarSimConfig) -> List[RadarMeas]:
    if len(ref_states) == 0:
        return []

    t0 = ref_states[0].t
    t1 = ref_states[-1].t
    dt = 1.0 / max(1e-6, cfg.radar_rate_hz)

    ts_ref = np.array([s.t for s in ref_states], dtype=float)
    xs_ref = np.array([s.x[0] for s in ref_states], dtype=float)
    ys_ref = np.array([s.x[1] for s in ref_states], dtype=float)

    radar_times = np.arange(t0, t1 + 1e-6, dt)

    x_interp = np.interp(radar_times, ts_ref, xs_ref)
    y_interp = np.interp(radar_times, ts_ref, ys_ref)

    R = cfg.noise_scale_k * cfg.R_base
    L = np.linalg.cholesky(R + 1e-9 * np.eye(2))

    out: List[RadarMeas] = []
    for i, t in enumerate(radar_times):
        t_meas = t - cfg.latency_s
        if random.random() < cfg.p_dropout:
            out.append(RadarMeas(t=t_meas, x=0.0, y=0.0, is_valid=False, snr_proxy=None))
            continue
        z = np.array([x_interp[i], y_interp[i]], dtype=float)
        z = z + (L @ np.random.randn(2))
        if random.random() < cfg.p_outlier:
            z = z + cfg.outlier_sigma_m * np.random.randn(2)
        snr = None
        if cfg.snr_on:
            snr = float(1.0 / max(1e-6, cfg.noise_scale_k) + 0.1 * np.random.randn())
        out.append(RadarMeas(t=t_meas, x=float(z[0]), y=float(z[1]), is_valid=True, snr_proxy=snr))

    out.sort(key=lambda m: m.t)
    return out
