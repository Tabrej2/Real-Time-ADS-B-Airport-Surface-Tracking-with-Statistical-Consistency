"""Convenience helpers for radar degradation sweeps."""
from typing import Iterable, List

from .radar_simulator import RadarSimConfig


def sweep_profiles(k_list, drop_list, lat_list, out_list, base_R):
    profs: List[RadarSimConfig] = []
    for k in k_list:
        for p in drop_list:
            for lat in lat_list:
                for pout in out_list:
                    profs.append(RadarSimConfig(
                        R_base=base_R,
                        noise_scale_k=float(k),
                        p_dropout=float(p),
                        latency_s=float(lat),
                        p_outlier=float(pout),
                    ))
    return profs
