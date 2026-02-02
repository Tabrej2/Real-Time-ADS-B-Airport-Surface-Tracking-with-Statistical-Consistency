"""ADSB.lol REST client (bbox -> lat/lon/radius) with robust retries."""
import time
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import requests


def haversine_nm(lat1, lon1, lat2, lon2):
    R_m = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    meters = R_m * c
    return meters / 1852.0  # m -> nautical miles


def bbox_to_center_radius_nm(lamin, lamax, lomin, lomax, margin_nm: float = 1.0):
    latc = 0.5 * (lamin + lamax)
    lonc = 0.5 * (lomin + lomax)
    corners = [(lamin, lomin), (lamin, lomax), (lamax, lomin), (lamax, lomax)]
    r = max(haversine_nm(latc, lonc, la, lo) for la, lo in corners) + margin_nm
    return latc, lonc, r


def adsblol_url_from_bbox(bbox: Dict[str, float]):
    latc, lonc, rnm = bbox_to_center_radius_nm(bbox["lat_min"], bbox["lat_max"], bbox["lon_min"], bbox["lon_max"], margin_nm=1.0)
    url = f"https://api.adsb.lol/v2/lat/{latc:.5f}/lon/{lonc:.5f}/dist/{rnm:.2f}"
    return url, (latc, lonc, rnm)


@dataclass
class ADSBLolClient:
    timeout: Tuple[float, float] = (8.0, 45.0)  # (connect, read)
    retries: int = 5
    backoff_s: float = 2.0
    jitter_s: float = 0.5
    session: requests.Session = None  # type: ignore

    def __post_init__(self):
        if self.session is None:
            self.session = requests.Session()

    def fetch_states(self, bbox: Dict[str, float]) -> dict:
        url, _ = adsblol_url_from_bbox(bbox)
        last_err = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                status = resp.status_code
                if 400 <= status < 500 and status != 429:
                    raise RuntimeError(f"Fatal client error {status}: {url}")
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                last_err = e
                if isinstance(e, RuntimeError) and "Fatal client error" in str(e):
                    break
                if attempt == self.retries:
                    break
                sleep_d = self.backoff_s * attempt + random.uniform(0, self.jitter_s)
                print(f"[collect] retry {attempt}/{self.retries} after error: {e} (sleep {sleep_d:.1f}s)")
                time.sleep(sleep_d)
        raise last_err


def normalize_adsblol(raw: dict) -> List[dict]:
    """Convert ADSB.lol raw JSON to unified schema."""
    states = raw.get("ac") or raw.get("states") or []
    out: List[dict] = []
    ts = raw.get("now") or raw.get("time") or time.time()
    for s in states:
        try:
            icao = s.get("hex") or s.get("icao24")
            lat = s.get("lat")
            lon = s.get("lon")
            if icao is None or lat is None or lon is None:
                continue
            alt_baro = s.get("alt_baro") or s.get("alt")
            alt_m = float(alt_baro) * 0.3048 if alt_baro is not None else None
            gs = s.get("gs") or s.get("speed")
            speed_mps = float(gs) * 0.514444 if gs is not None else None
            hdg = s.get("track") or s.get("heading")
            on_ground = s.get("gnd") if s.get("gnd") is not None else None
            t_state = s.get("seen_pos")
            t = float(ts - t_state) if isinstance(t_state, (int, float)) else float(ts)
            out.append({
                "t": t,
                "icao24": str(icao).strip(),
                "lat": float(lat),
                "lon": float(lon),
                "alt_m": alt_m,
                "speed_mps": speed_mps,
                "heading_deg": float(hdg) if hdg is not None else None,
                "on_ground": bool(on_ground) if on_ground is not None else None,
                "source": "adsblol",
            })
        except Exception:
            continue
    return out
