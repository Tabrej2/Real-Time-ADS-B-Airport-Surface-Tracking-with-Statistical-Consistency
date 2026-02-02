"""Dataset builder and trainer for radar reliability model."""
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..filter.kalman_cv import run_adsb_only_kf, rts_smoother, KFState, kf_update_pos
from ..filter.scheduler import build_event_queue
from ..sim.radar_simulator import RadarSimConfig, simulate_radar_from_reference
from ..ml.features import compute_features, feats_to_vec, feature_names
from ..ml.model import TinyMLP
from ..utils import ensure_dir


def build_ml_dataset_from_run(adsb_track: List[dict], radar, R_adsb, R_radar_base, q_acc, true_alpha_label: float,
                              feature_set: str = "full"):
    evq = build_event_queue(adsb_track, radar)
    if len(adsb_track) == 0:
        return np.zeros((0, 5)), np.zeros((0,))

    p0 = sorted(adsb_track, key=lambda p: p["t"])[0]
    st = KFState(
        x=np.array([p0["x"], p0["y"], 0.0, 0.0], dtype=float),
        P=np.diag([25.0, 25.0, 10.0, 10.0]).astype(float),
        t=p0["t"],
    )

    last_radar_t = None
    X_list = []
    y_list = []
    for e in evq[1:]:
        st = run_predict(st, e.t, q_acc)
        if e.kind == "adsb":
            z = np.array([e.payload["x"], e.payload["y"]], dtype=float)
            st, _, _ = kf_update_pos(st, z, R_adsb)
        elif e.kind == "radar" and e.payload.is_valid:
            r = e.payload
            z = np.array([r.x, r.y], dtype=float)
            dt_since = 999.0 if last_radar_t is None else max(0.0, st.t - last_radar_t)
            st_tmp, nu, S = kf_update_pos(KFState(st.x.copy(), st.P.copy(), st.t), z, R_radar_base)
            f = compute_features(nu, S, st, dt_since_radar=dt_since, snr_proxy=r.snr_proxy)
            X_list.append(feats_to_vec(f, feature_set=feature_set))
            y_list.append(np.log(max(1e-6, true_alpha_label)))
            st = st_tmp
            last_radar_t = st.t
    if not X_list:
        return np.zeros((0, 5)), np.zeros((0,))
    return np.vstack(X_list), np.array(y_list, dtype=float)


def run_predict(st, t_new, q_acc):
    from ..filter.kalman_cv import kf_predict
    return kf_predict(st, t_new, q_acc)


def train_mlp_dataset(tracklets: List[List[dict]], ks: List[int], R_adsb, R_radar_base, q_acc: float,
                      hidden: int, lr: float, epochs: int, seed: int, use_rts: bool, max_tracklets: int,
                      save_path: Path, feature_set: str = "full"):
    X_all: List[np.ndarray] = []
    y_all: List[np.ndarray] = []
    for k in ks:
        cfg = RadarSimConfig(R_base=R_radar_base, noise_scale_k=float(k), p_dropout=0.2, latency_s=1.0, p_outlier=0.03)
        for tl in tracklets[:max_tracklets]:
            adsb_f = run_adsb_only_kf(tl, R_adsb=R_adsb, q_acc=q_acc)
            ref = rts_smoother(adsb_f, q_acc=q_acc) if use_rts else adsb_f
            radar = simulate_radar_from_reference(ref, cfg)
            X, y = build_ml_dataset_from_run(tl, radar, R_adsb, R_radar_base, q_acc, true_alpha_label=float(k), feature_set=feature_set)
            if X.shape[0] > 0:
                X_all.append(X)
                y_all.append(y)
    if not X_all:
        raise RuntimeError("No training samples produced")
    Xtr = np.vstack(X_all)
    ytr = np.concatenate(y_all)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0) + 1e-6
    Xn = (Xtr - mu) / sd
    mlp = TinyMLP(in_dim=Xn.shape[1], hidden=hidden, seed=seed)
    mlp.fit(Xn, ytr, lr=lr, epochs=epochs)
    ensure_dir(save_path.parent)
    np.savez(save_path, W1=mlp.W1, b1=mlp.b1, W2=mlp.W2, b2=mlp.b2, mu=mu, sd=sd,
             feature_set=feature_set, feature_names=np.array(feature_names(feature_set)))
    return mlp, mu, sd


def load_mlp(path: Path):
    d = np.load(path, allow_pickle=True)
    mu = d["mu"]
    sd = d["sd"]
    mlp = TinyMLP(in_dim=int(mu.shape[0]), hidden=int(d["W1"].shape[1]))
    mlp.W1 = d["W1"]; mlp.b1 = d["b1"]; mlp.W2 = d["W2"]; mlp.b2 = d["b2"]
    feature_set = str(d["feature_set"]) if "feature_set" in d else "full"
    feat_names = d["feature_names"].tolist() if "feature_names" in d else feature_names(feature_set)
    mlp.feature_set = feature_set
    mlp.feature_names = feat_names
    return mlp, mu, sd
