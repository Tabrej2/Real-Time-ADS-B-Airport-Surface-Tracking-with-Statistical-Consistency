"""Local ENU conversion helpers."""
import math
from typing import Tuple

from ..utils import R_EARTH_M


def latlon_to_enu_m(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    lat0_r = math.radians(lat0)
    lon0_r = math.radians(lon0)

    dlat = lat_r - lat0_r
    dlon = lon_r - lon0_r

    x = R_EARTH_M * dlon * math.cos(lat0_r)
    y = R_EARTH_M * dlat
    return x, y


def enu_frame_metadata(lat0: float, lon0: float, alt0_m: float | None = None) -> dict:
    return {
        "enu_origin_lat": float(lat0),
        "enu_origin_lon": float(lon0),
        "enu_origin_alt_m": None if alt0_m is None else float(alt0_m),
        "x_east_y_north_z_up": True,
    }
