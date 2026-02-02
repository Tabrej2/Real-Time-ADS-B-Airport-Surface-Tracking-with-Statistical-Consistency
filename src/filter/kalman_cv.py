"""Constant-velocity Kalman filter utilities."""
from dataclasses import dataclass
import numpy as np


@dataclass
class KFState:
    x: np.ndarray  # state [x,y,vx,vy]
    P: np.ndarray  # covariance 4x4
    t: float


def cv_F(dt: float) -> np.ndarray:
    return np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)


H_pos = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)


def kf_predict(st: KFState, t_new: float, q_acc: float, q_scale: float = 1.0) -> KFState:
    dt = float(max(1e-6, t_new - st.t))
    F = cv_F(dt)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    q = q_acc * float(q_scale)
    Q = q * np.array([
        [dt4/4, 0, dt3/2, 0],
        [0, dt4/4, 0, dt3/2],
        [dt3/2, 0, dt2, 0],
        [0, dt3/2, 0, dt2],
    ], dtype=float)

    x = F @ st.x
    P = F @ st.P @ F.T + Q
    return KFState(x=x, P=P, t=t_new)


def kf_update_pos(st: KFState, z_xy: np.ndarray, R: np.ndarray):
    x, P = st.x, st.P
    nu = z_xy - (H_pos @ x)
    S = H_pos @ P @ H_pos.T + R
    K = P @ H_pos.T @ np.linalg.inv(S)
    x2 = x + K @ nu
    P2 = (np.eye(4) - K @ H_pos) @ P
    return KFState(x=x2, P=P2, t=st.t), nu, S


def run_adsb_only_kf(track: list, R_adsb: np.ndarray, q_acc: float, q_scale_t: np.ndarray | None = None) -> list:
    """
    Constant-velocity KF on ADS-B positions.
    q_scale_t optionally scales process noise per timestep (len = len(track)).
    """
    track = sorted(track, key=lambda p: p["t"])
    if len(track) == 0:
        return []

    x0, y0 = track[0]["x"], track[0]["y"]
    vx0, vy0 = 0.0, 0.0
    if len(track) >= 2:
        dt = max(1e-3, track[1]["t"] - track[0]["t"])
        vx0 = (track[1]["x"] - track[0]["x"]) / dt
        vy0 = (track[1]["y"] - track[0]["y"]) / dt

    st = KFState(
        x=np.array([x0, y0, vx0, vy0], dtype=float),
        P=np.diag([25.0, 25.0, 10.0, 10.0]).astype(float),
        t=track[0]["t"],
    )
    out = [st]

    if q_scale_t is None:
        q_scale_t = np.ones(len(track), dtype=float)
    else:
        q_scale_t = np.asarray(q_scale_t, dtype=float)
        if q_scale_t.shape != (len(track),):
            raise ValueError(f"q_scale_t must have shape ({len(track)},), got {q_scale_t.shape}")

    for idx, p in enumerate(track[1:], start=1):
        st = kf_predict(st, p["t"], q_acc=q_acc, q_scale=float(q_scale_t[idx]))
        z = np.array([p["x"], p["y"]], dtype=float)
        st, _, _ = kf_update_pos(st, z, R_adsb)
        out.append(st)
    return out


def rts_smoother(filtered: list, q_acc: float) -> list:
    if len(filtered) < 2:
        return filtered

    xs = [st.x.copy() for st in filtered]
    Ps = [st.P.copy() for st in filtered]
    ts = [st.t for st in filtered]

    x_s = xs.copy()
    P_s = Ps.copy()

    for k in range(len(filtered) - 2, -1, -1):
        dt = float(max(1e-6, ts[k+1] - ts[k]))
        F = cv_F(dt)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = q_acc
        Q = q * np.array([
            [dt4/4, 0, dt3/2, 0],
            [0, dt4/4, 0, dt3/2],
            [dt3/2, 0, dt2, 0],
            [0, dt3/2, 0, dt2],
        ], dtype=float)
        x_pred = F @ xs[k]
        P_pred = F @ Ps[k] @ F.T + Q
        Ck = Ps[k] @ F.T @ np.linalg.inv(P_pred)
        x_s[k] = xs[k] + Ck @ (x_s[k+1] - x_pred)
        P_s[k] = Ps[k] + Ck @ (P_s[k+1] - P_pred) @ Ck.T

    return [KFState(x=x_s[i], P=P_s[i], t=ts[i]) for i in range(len(filtered))]
