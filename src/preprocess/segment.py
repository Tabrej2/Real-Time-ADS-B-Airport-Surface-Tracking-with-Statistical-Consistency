"""Filter/segment ADS-B surface tracklets and convert to ENU."""
import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..utils import load_jsonl
from .enu import latlon_to_enu_m


@dataclass
class ADSBPoint:
    t: float
    icao24: str
    lat: float
    lon: float
    alt_m: Optional[float]
    vel_mps: Optional[float]
    heading_deg: Optional[float]
    on_ground: Optional[bool]


def parse_opensky_states_jsonl(raw_jsonl) -> List[ADSBPoint]:
    pts: List[ADSBPoint] = []
    rows = load_jsonl(raw_jsonl)
    for r in rows:
        resp = r.get("response", {})
        t_api = resp.get("time", None)
        states = resp.get("states", None)
        if t_api is None or states is None:
            continue
        for s in states:
            try:
                icao24 = (s[0] or "").strip()
                lon = s[5]
                lat = s[6]
                alt_m = s[7]
                on_ground = s[8]
                vel = s[9]
                trk = s[10]
                t = float(s[4] if s[4] is not None else t_api)
                if icao24 and lat is not None and lon is not None:
                    pts.append(ADSBPoint(
                        t=t,
                        icao24=icao24,
                        lat=float(lat),
                        lon=float(lon),
                        alt_m=(float(alt_m) if alt_m is not None else None),
                        vel_mps=(float(vel) if vel is not None else None),
                        heading_deg=(float(trk) if trk is not None else None),
                        on_ground=(bool(on_ground) if on_ground is not None else None),
                    ))
            except Exception:
                continue
    return pts


def in_bbox(p: ADSBPoint, ap: Dict[str, float]) -> bool:
    return (ap["lat_min"] <= p.lat <= ap["lat_max"]) and (ap["lon_min"] <= p.lon <= ap["lon_max"])


def is_surface_like(p: ADSBPoint, alt_ft_thresh: float = 1000.0) -> bool:
    if p.on_ground is True:
        return True
    if p.alt_m is None:
        return False
    alt_ft = p.alt_m * 3.28084
    return alt_ft <= alt_ft_thresh


def segment_tracklets(points: List[ADSBPoint], ap: Dict[str, float], gap_s: float = 30.0,
                      alt_ft_thresh: float = 1000.0) -> List[List[ADSBPoint]]:
    by_id: Dict[str, List[ADSBPoint]] = {}
    for p in points:
        by_id.setdefault(p.icao24, []).append(p)

    tracklets: List[List[ADSBPoint]] = []
    for icao24, pts in by_id.items():
        pts.sort(key=lambda z: z.t)
        cur: List[ADSBPoint] = []
        last_t: Optional[float] = None
        for p in pts:
            ok = in_bbox(p, ap) and is_surface_like(p, alt_ft_thresh=alt_ft_thresh)
            if not ok:
                if len(cur) >= 5:
                    tracklets.append(cur)
                cur = []
                last_t = None
                continue
            if last_t is not None and (p.t - last_t) > gap_s:
                if len(cur) >= 5:
                    tracklets.append(cur)
                cur = []
            cur.append(p)
            last_t = p.t
        if len(cur) >= 5:
            tracklets.append(cur)
    return tracklets


def to_enu_tracklet(tl: List[ADSBPoint], ap: Dict[str, float]):
    out = []
    for p in tl:
        x, y = latlon_to_enu_m(p.lat, p.lon, ap["lat0"], ap["lon0"])
        out.append({
            "t": p.t,
            "icao24": p.icao24,
            "x": x,
            "y": y,
            "alt_m": p.alt_m,
            "speed_mps": p.vel_mps,
            "heading_deg": p.heading_deg,
        })
    return out
