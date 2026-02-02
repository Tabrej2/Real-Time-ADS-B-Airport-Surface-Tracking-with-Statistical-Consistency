"""ADSB.lol OMDB (Dubai Intl) collector (surface-focused, resilient, timestamp-accurate).
- No auth required.
- Polls every 30s for 24h (configurable).
- Uses bbox->center/radius and /v2/lat/{lat}/lon/{lon}/dist/{nm} endpoint.
- Keeps on-ground or low-alt tracks; label taxi/takeoff offline.
- Captures request/response timing, dedup stats, quality flags.
- Writes CSV + raw JSONL + metadata sidecar.
"""
import csv
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Optional
import requests

# --- CONFIG ---
LAT_MIN, LAT_MAX = 25.20, 25.31
LON_MIN, LON_MAX = 55.33, 55.40
MARGIN_NM = 10.0

POLL_S = 30
DURATION_S = 24 * 3600
TIMEOUT = (8, 45)
RETRIES = 3
BACKOFF = 2.0
JITTER = 0.5

# collection gate (wider capture; refine taxi/takeoff offline)
ALT_MAX_FT = 500.0
SEEN_POS_MAX_S = 5.0
GS_MIN_KT = 2.0
GS_MAX_KT = 180.0

STAMP = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
OUTPUT_FILE = f"omdb_adsb_{STAMP}.csv"
META_FILE = OUTPUT_FILE.replace(".csv", ".meta.json")
RAW_JSONL = OUTPUT_FILE.replace(".csv", ".raw.jsonl")

FIELDS = [
    "snapshot_seq",
    "t_server_ms",
    "t_req_start_ms",
    "t_resp_ms",
    "t_parse_end_ms",
    "http_ms",
    "parse_ms",
    "total_ms",
    "icao24",
    "callsign",
    "registration",
    "type",
    "category",
    "lat",
    "lon",
    "velocity_mps",
    "track_deg",
    "baroaltitude_m",
    "baroaltitude_ft_raw",
    "geoaltitude_m",
    "onground",
    "seen_pos_s",
    "seen_s",
    "nic",
    "rc",
    "nac_p",
    "nac_v",
    "sil",
    "sil_type",
    "sda",
    "messages",
    "rssi",
    "squawk",
    "mlat_present",
    "tisb_present",
]

# --- HELPERS ---
def haversine_nm(lat1, lon1, lat2, lon2):
    R_m = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return (R_m * c) / 1852.0

def bbox_to_center_radius_nm(lamin, lamax, lomin, lomax, margin_nm=1.0):
    latc = 0.5 * (lamin + lamax)
    lonc = 0.5 * (lomin + lomax)
    corners = [(lamin, lomin), (lamin, lomax), (lamax, lomin), (lamax, lomax)]
    r = max(haversine_nm(latc, lonc, la, lo) for la, lo in corners) + margin_nm
    return latc, lonc, r

def adsblol_url(latc, lonc, rnm):
    return f"https://api.adsb.lol/v2/lat/{latc:.5f}/lon/{lonc:.5f}/dist/{rnm:.2f}"

def in_bbox(lat, lon):
    return LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX

def normalize_epoch_to_ms(x) -> int:
    x = float(x)
    if x < 1e11:      # seconds
        return int(x * 1000.0)
    elif x < 1e14:    # milliseconds
        return int(x)
    else:             # microseconds
        return int(x / 1000.0)

def parse_retry_after(h: Optional[str]) -> Optional[float]:
    if not h:
        return None
    try:
        return float(h)
    except Exception:
        return None

def parse_alt_baro_ft(alt_baro) -> Optional[float]:
    if alt_baro is None:
        return None
    if isinstance(alt_baro, str):
        if alt_baro.strip().lower() == "ground":
            return 0.0
        return None
    try:
        return float(alt_baro)
    except Exception:
        return None

def parse_callsign(s):
    cs = s.get("flight") or s.get("call") or s.get("callsign")
    if cs is None:
        return None
    cs = " ".join(str(cs).split()).upper()
    return cs if cs else None

def get_ground_flag(s):
    if "gnd" in s:
        return s.get("gnd")
    if "onground" in s:
        return s.get("onground")
    return None

def is_onground_proxy(s, alt_ft):
    gnd = get_ground_flag(s)
    if isinstance(gnd, bool):
        return gnd
    alt_baro = s.get("alt_baro")
    if isinstance(alt_baro, str) and alt_baro.strip().lower() == "ground":
        return True
    if alt_ft is not None and alt_ft <= 50.0:
        return True
    return False

def keep_surface(alt_ft, onground, seen_pos_s, gs_kt):
    if seen_pos_s is None or seen_pos_s > SEEN_POS_MAX_S:
        return False
    if gs_kt is not None and (gs_kt < GS_MIN_KT or gs_kt > GS_MAX_KT):
        return False
    if onground:
        return True
    if gs_kt is None:
        return False
    return (alt_ft is not None and alt_ft <= ALT_MAX_FT)

def ft_to_m(x_ft: Optional[float]) -> Optional[float]:
    return None if x_ft is None else (x_ft * 0.3048)

def kt_to_mps(x_kt: Optional[float]) -> Optional[float]:
    return None if x_kt is None else (x_kt * 0.514444)

def present_flag(v) -> int:
    if isinstance(v, bool):
        return 1 if v else 0
    if v is None:
        return 0
    if isinstance(v, (list, dict, set, tuple, str)):
        return 1 if len(v) > 0 else 0
    return 1

def dedup_freshest(ac_list):
    best = {}
    for s in ac_list:
        h = s.get("hex")
        if not h:
            continue
        sp = s.get("seen_pos")
        try:
            sp = float(sp) if sp is not None else None
        except Exception:
            sp = None
        msgs = s.get("messages")
        try:
            msgs = int(msgs) if msgs is not None else None
        except Exception:
            msgs = None
        if h not in best:
            best[h] = (sp, msgs, s)
        else:
            old_sp, old_msgs, _ = best[h]
            better = False
            if old_sp is None and sp is not None:
                better = True
            elif sp is not None and old_sp is not None and sp < old_sp:
                better = True
            elif sp is not None and old_sp is not None and abs(sp - old_sp) < 1e-6:
                if (msgs or 0) > (old_msgs or 0):
                    better = True
            if better:
                best[h] = (sp, msgs, s)
    out = [v[2] for v in best.values()]
    out.sort(key=lambda s: (s.get("hex") or ""))
    return out

# --- MAIN ---
latc, lonc, rnm = bbox_to_center_radius_nm(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, margin_nm=MARGIN_NM)
url = adsblol_url(latc, lonc, rnm)
session = requests.Session()
session.headers.update({"User-Agent": "adsb-dataset-collector/1.0"})

print(f"[collect] ADSB.lol OMDB url={url} poll={POLL_S}s duration_h={DURATION_S/3600:.1f}")

start = time.time()
end = start + DURATION_S
snapshot_seq = 0
rows_written = 0
snapshots_total = 0
snapshots_kept0 = 0
snapshots_429 = 0

with open(RAW_JSONL, "w", encoding="utf-8") as raw_handle:
    try:
        with open(OUTPUT_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)

            while time.time() < end:
                snapshots_total += 1
                t_loop_start = time.monotonic()
                t_req_start_ms = int(time.time() * 1000)

                try:
                    data = None
                    last_err = None
                    t_resp_ms = None

                    for attempt in range(1, RETRIES + 1):
                        try:
                            resp = session.get(url, timeout=TIMEOUT)
                            t_resp_ms = int(time.time() * 1000)

                            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                                raise RuntimeError(f"Fatal client error {resp.status_code}: {url}")

                            if resp.status_code == 429:
                                snapshots_429 += 1
                                ra = parse_retry_after(resp.headers.get("Retry-After"))
                                sleep_s = ra if ra is not None else (BACKOFF * attempt + JITTER * attempt)
                                print(f"[collect] 429 rate-limited; sleeping {sleep_s:.1f}s")
                                time.sleep(sleep_s)
                                continue

                            resp.raise_for_status()
                            data = resp.json()
                            raw_handle.write(json.dumps({
                                "t_req_start_ms": t_req_start_ms,
                                "t_resp_ms": t_resp_ms,
                                "response": data
                            }) + "\n")
                            if snapshots_total % 60 == 0:
                                raw_handle.flush()
                                os.fsync(raw_handle.fileno())
                            break

                        except Exception as e:
                            last_err = e
                            if isinstance(e, RuntimeError) and "Fatal client error" in str(e):
                                raise
                            if attempt == RETRIES:
                                raise
                            sleep_d = BACKOFF * attempt + JITTER * attempt
                            print(f"[collect] retry {attempt}/{RETRIES} after error: {e} (sleep {sleep_d:.1f}s)")
                            time.sleep(sleep_d)

                    if data is None:
                        raise RuntimeError(f"No data after retries: {last_err}")

                    now_s = data.get("now", time.time())
                    t_server_ms = normalize_epoch_to_ms(now_s)
                    if t_server_ms < 946684800000:
                        raise RuntimeError(f"Unexpected server time: {now_s}")

                    ac_raw = data.get("ac", []) or []
                    ac = dedup_freshest(ac_raw)

                    kept_rows = []
                    for s in ac:
                        try:
                            lat = s.get("lat")
                            lon = s.get("lon")
                            if lat is None or lon is None:
                                continue
                            if not in_bbox(lat, lon):
                                continue

                            seen_pos = s.get("seen_pos")
                            try:
                                seen_pos = float(seen_pos) if seen_pos is not None else None
                            except Exception:
                                seen_pos = None

                            seen = s.get("seen")
                            try:
                                seen = float(seen) if seen is not None else None
                            except Exception:
                                seen = None

                            alt_ft = parse_alt_baro_ft(s.get("alt_baro"))
                            baro_m = ft_to_m(alt_ft)

                            alt_geom_ft = None
                            try:
                                if s.get("alt_geom") is not None and not isinstance(s.get("alt_geom"), str):
                                    alt_geom_ft = float(s.get("alt_geom"))
                            except Exception:
                                alt_geom_ft = None
                            geo_m = ft_to_m(alt_geom_ft)

                            onground = is_onground_proxy(s, alt_ft)

                            gs_kt = s.get("gs")
                            try:
                                gs_kt = float(gs_kt) if gs_kt is not None else None
                            except Exception:
                                gs_kt = None
                            vel_mps = kt_to_mps(gs_kt)

                            track = s.get("track")
                            try:
                                track = float(track) if track is not None else None
                            except Exception:
                                track = None

                            if not keep_surface(alt_ft, onground, seen_pos, gs_kt):
                                continue

                            kept_rows.append([
                                None,  # snapshot_seq placeholder
                                t_server_ms,
                                t_req_start_ms,
                                t_resp_ms,
                                None,  # t_parse_end_ms
                                None,  # http_ms
                                None,  # parse_ms
                                None,  # total_ms
                                s.get("hex"),
                                parse_callsign(s),
                                s.get("r"),
                                s.get("t"),
                                s.get("category"),
                                lat,
                                lon,
                                vel_mps,
                                track,
                                baro_m,
                                alt_ft,
                                geo_m,
                                onground,
                                seen_pos,
                                seen,
                                s.get("nic"),
                                s.get("rc"),
                                s.get("nac_p"),
                                s.get("nac_v"),
                                s.get("sil"),
                                s.get("sil_type"),
                                s.get("sda"),
                                s.get("messages"),
                                s.get("rssi"),
                                s.get("squawk"),
                                present_flag(s.get("mlat")),
                                present_flag(s.get("tisb")),
                            ])

                        except Exception:
                            continue

                    t_parse_end_ms = int(time.time() * 1000)
                    http_ms = t_resp_ms - t_req_start_ms if t_resp_ms is not None else None
                    total_ms = max(0, t_parse_end_ms - t_req_start_ms)
                    parse_ms = (t_parse_end_ms - t_resp_ms) if t_resp_ms is not None else None

                    # count successful snapshot
                    snapshot_seq += 1

                    for row in kept_rows:
                        row[0] = snapshot_seq
                        row[4] = t_parse_end_ms
                        row[5] = http_ms
                        row[6] = parse_ms
                        row[7] = total_ms
                        writer.writerow(row)
                    rows_written += len(kept_rows)
                    if len(kept_rows) == 0:
                        snapshots_kept0 += 1

                    f.flush()
                    if snapshot_seq % 60 == 0:
                        os.fsync(f.fileno())

                    print(f"[collect] {datetime.now(timezone.utc).isoformat()} snapshot={snapshot_seq} total={len(ac_raw)} dedup={len(ac)} kept={len(kept_rows)}")

                except Exception as e:
                    print(f"[collect] WARN: {e}")

                loop_end = time.monotonic()
                elapsed = loop_end - t_loop_start
                sleep_s = max(0.0, POLL_S - elapsed)
                time.sleep(sleep_s)

    finally:
        pass

# write metadata sidecar
meta = {
    "airport": "OMDB",
    "bbox": {
        "lat_min": LAT_MIN,
        "lat_max": LAT_MAX,
        "lon_min": LON_MIN,
        "lon_max": LON_MAX,
    },
    "radius_nm": rnm,
    "poll_s": POLL_S,
    "duration_s": DURATION_S,
    "margin_nm": MARGIN_NM,
    "filters": {
        "alt_max_ft": ALT_MAX_FT,
        "seen_pos_max_s": SEEN_POS_MAX_S,
        "gs_min_kt": GS_MIN_KT,
        "gs_max_kt": GS_MAX_KT,
    },
    "fields": FIELDS,
    "url": url,
    "time_utc": datetime.now(timezone.utc).isoformat(),
    "rows_written": rows_written,
    "snapshots_total": snapshots_total,
    "snapshots_kept0": snapshots_kept0,
    "snapshots_429": snapshots_429,
}
try:
    with open(META_FILE, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print(f"[collect] wrote metadata {META_FILE}")
except Exception as e:
    print(f"[collect] WARN meta write failed: {e}")
