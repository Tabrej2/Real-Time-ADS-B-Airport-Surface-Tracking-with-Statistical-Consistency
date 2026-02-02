"""Event-based sensor scheduler for asynchronous fusion."""
from dataclasses import dataclass
from typing import List


@dataclass
class Event:
    t: float
    kind: str  # 'adsb' or 'radar'
    payload: object


def build_event_queue(adsb_track: List[dict], radar: List[object]) -> List[Event]:
    ev: List[Event] = []
    for p in adsb_track:
        ev.append(Event(t=p["t"], kind="adsb", payload=p))
    for r in radar:
        ev.append(Event(t=r.t, kind="radar", payload=r))
    ev.sort(key=lambda e: e.t)
    return ev
