"""Fusion baseline + ML adaptive with interpretability logs."""
import numpy as np
from typing import List, Tuple

from .kalman_cv import KFState, kf_predict, kf_update_pos, H_pos
from .scheduler import build_event_queue
from ..ml.features import compute_features, feats_to_vec
from ..utils import clamp


def run_fusion(
    adsb_track: List[dict],
    radar: List,
    R_adsb: np.ndarray,
    R_radar_base: np.ndarray,
    q_acc: float,
    ml_model=None,
    alpha_bounds=(0.5, 50.0),
    outlier_md2_gate: float = 12.0,  # ~chi2 0.99 with dof=2
    outlier_action: str = "reject",
    outlier_inflate_R_scale: float = 100.0,
    ml_mode: str = "normal",
    ml_alpha_frozen: float = 1.0,
) -> Tuple[List[KFState], List[dict]]:
    if len(adsb_track) == 0:
        return [], []
    adsb_track = sorted(adsb_track, key=lambda p: p["t"])
    evq = build_event_queue(adsb_track, radar)
    p0 = adsb_track[0]
    st = KFState(x=np.array([p0["x"], p0["y"], 0.0, 0.0], dtype=float),
                 P=np.diag([25.0, 25.0, 10.0, 10.0]), t=p0["t"])
    last_radar_t = None
    states = [st]
    logs = []
    for e in evq[1:]:
        st = kf_predict(st, e.t, q_acc=q_acc)
        if e.kind == "adsb":
            z = np.array([e.payload["x"], e.payload["y"]], dtype=float)
            st, nu, S = kf_update_pos(st, z, R_adsb)
            logs.append(_log_row(st, "adsb", nu, S, alpha=1.0, outlier_info=None))
            states.append(st)
        elif e.kind == "radar":
            r = e.payload
            if not r.is_valid:
                logs.append(_log_row(st, "radar_miss", None, None, alpha=1.0, outlier_info=None))
                continue
            z = np.array([r.x, r.y], dtype=float)
            dt_since = 999.0 if last_radar_t is None else max(0.0, st.t - last_radar_t)
            alpha = 1.0
            if ml_mode == "frozen":
                alpha = float(ml_alpha_frozen)
            elif ml_model is not None:
                st_tmp, nu_tmp, S_tmp = kf_update_pos(KFState(st.x.copy(), st.P.copy(), st.t), z, R_radar_base)
                f = compute_features(nu_tmp, S_tmp, st, dt_since_radar=dt_since, snr_proxy=r.snr_proxy)
                feat = feats_to_vec(f, feature_set=getattr(ml_model, "feature_set", "full"))
                log_a = ml_model.predict_log_alpha(feat)
                alpha = clamp(float(np.exp(log_a)), alpha_bounds[0], alpha_bounds[1])

            # Outlier detection (Mahalanobis gate) before applying ML inflation
            # First, compute innovation with base R
            st_pred = KFState(st.x.copy(), st.P.copy(), st.t)
            nu_base = z - (H_pos @ st_pred.x)
            S_base = H_pos @ st_pred.P @ H_pos.T + R_radar_base
            md2 = float(nu_base.T @ np.linalg.inv(S_base) @ nu_base)
            is_outlier = md2 > outlier_md2_gate
            outlier_info = {
                "innovation_md2": md2,
                "gate_threshold": float(outlier_md2_gate),
                "outlier_flag": bool(is_outlier),
                "outlier_reason": "md2_gate" if is_outlier else "",
            }

            R_eff = R_radar_base
            if is_outlier:
                if outlier_action == "reject":
                    logs.append(_log_row(st, "radar_outlier_reject", nu_base, S_base, alpha=alpha, outlier_info=outlier_info))
                    continue
                elif outlier_action == "inflate_R":
                    R_eff = R_radar_base * float(outlier_inflate_R_scale)
                    outlier_info["outlier_action_taken"] = f"inflate_R_{outlier_inflate_R_scale:g}"
                else:
                    raise ValueError(f"Unknown outlier_action={outlier_action}")

            # Apply ML inflation as mitigation (never detection)
            R_eff = alpha * R_eff
            st, nu, S = kf_update_pos(st, z, R_eff)
            last_radar_t = st.t
            logs.append(_log_row(st, "radar", nu, S, alpha=alpha, outlier_info=outlier_info))
            states.append(st)
    return states, logs


def _log_row(st: KFState, kind: str, nu, S, alpha: float, outlier_info: dict | None) -> dict:
    innov_norm = float(np.linalg.norm(nu)) if nu is not None else 0.0
    nis = float(nu.T @ np.linalg.inv(S) @ nu) if nu is not None else 0.0
    nis_dof = int(len(nu)) if nu is not None else 0
    return {
        "t": st.t,
        "kind": kind,
        "x": float(st.x[0]),
        "y": float(st.x[1]),
        "vx": float(st.x[2]),
        "vy": float(st.x[3]),
        "innov_norm": innov_norm,
        "nis": nis,
        "nis_dof": nis_dof,
        "alpha": float(alpha),
        "R_scale": float(alpha),
        "outlier_flag": bool(outlier_info["outlier_flag"]) if outlier_info else False,
        "outlier_reason": outlier_info["outlier_reason"] if outlier_info else "",
        "innovation_md2": outlier_info.get("innovation_md2") if outlier_info else None,
        "gate_threshold": outlier_info.get("gate_threshold") if outlier_info else None,
        "outlier_action_taken": outlier_info.get("outlier_action_taken") if outlier_info else "",
    }
