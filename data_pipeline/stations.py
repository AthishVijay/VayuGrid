"""Canonical Bengaluru CAAQMS station registry + name/coordinate matching for dedup.

CPCB-operated: Peenya, BTM Layout, BWSSB Kadabesanahalli (Peenya / BTM / Shivapura coordinates taken
from the live data.gov.in feed, 2026-12-05).

Coordinates are approximate (geocoded from station addresses published by KSPCB/CPCB).
When the data.gov.in feed returns coordinates for a matched station they take precedence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class StationMeta:
    station_id: str
    name: str
    operator: str          # agency operating the station (KSPCB / CPCB)
    lat: float
    lon: float
    zone: str
    aliases: tuple[str, ...] = field(default_factory=tuple)


REGISTRY: list[StationMeta] = [
    StationMeta("blr_city_railway", "City Railway Station", "KSPCB", 12.9776, 77.5713, "Central", ("city railway", "railway station", "majestic")),
    StationMeta("blr_saneguravahalli", "Saneguravahalli (Nisarga Bhavan)", "KSPCB", 12.9903, 77.5431, "Industrial", ("sanegurava", "saneguruvanahalli", "nisarga bhavan")),
    StationMeta("blr_hebbal", "Hebbal (Veterinary College)", "KSPCB", 13.0292, 77.5859, "Ring Road", ("hebbal", "veterinary college")),
    StationMeta("blr_jayanagar", "Jayanagar 5th Block", "KSPCB", 12.9209, 77.5849, "Central", ("jayanagar", "shalini ground")),
    StationMeta("blr_mysore_road", "Mysore Road (KAVIKA)", "KSPCB", 12.9547, 77.5310, "Industrial", ("kavika", "mysore road")),
    StationMeta("blr_nimhans", "NIMHANS", "KSPCB", 12.9406, 77.5966, "Central", ("nimhans",)),
    StationMeta("blr_silk_board", "Silk Board (HSR Layout)", "KSPCB", 12.9173, 77.6228, "IT Corridor", ("silk board", "silkboard", "h.s.r", "hsr layout")),
    StationMeta("blr_jigani", "Jigani Industrial Area", "KSPCB", 12.7863, 77.6354, "Industrial", ("jigani", "anekal")),
    StationMeta("blr_rvce", "RVCE Mailasandra (Kengeri)", "KSPCB", 12.9237, 77.4987, "Ring Road", ("rvce", "r.v.college", "r.v. college", "mailasandra", "kengeri")),
    StationMeta("blr_kasturinagar", "Kasturi Nagar (RTO)", "KSPCB", 13.0036, 77.6627, "Ring Road", ("kasturi", "kasturinagar")),
    StationMeta("blr_peenya_nttf", "Shivapura Peenya (NTTF)", "KSPCB", 13.0246, 77.5080, "Industrial", ("nttf peenya", "nttf", "shivapura")),
    StationMeta("blr_peenya", "Peenya (CPCB)", "CPCB", 13.0270, 77.4941, "Industrial", ("peenya",)),
    StationMeta("blr_btm", "BTM Layout (CPCB)", "CPCB", 12.9135, 77.5951, "Ring Road", ("btm",)),
    StationMeta("blr_kadabesanahalli", "BWSSB Kadabesanahalli (CPCB)", "CPCB", 12.9355, 77.6814, "IT Corridor", ("kadabesanahalli", "kadabesanhalli", "bwssb")),
    StationMeta("blr_bapuji_nagar", "Bapuji Nagar", "KSPCB", 12.9519, 77.5398, "Industrial", ("bapuji",)),
    StationMeta("blr_hombegowda", "Hombegowda Nagar", "KSPCB", 12.9385, 77.5901, "Central", ("hombegowda",)),
]
BY_ID = {s.station_id: s for s in REGISTRY}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9. ]", " ", text.lower())).strip()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def match_station(name: str, lat: float | None = None, lon: float | None = None, max_km: float = 0.35) -> StationMeta | None:
    """Match a raw station name (and optionally coordinates) to the registry.

    Longest alias wins (so 'Shivapura_Peenya' → NTTF, plain 'Peenya' → CPCB Peenya).
    Falls back to nearest registry station within `max_km`.
    """
    n = _norm(name.replace("_", " "))
    best: tuple[int, StationMeta] | None = None
    for s in REGISTRY:
        for alias in s.aliases:
            if alias in n and (best is None or len(alias) > best[0]):
                best = (len(alias), s)
    if best:
        return best[1]
    if lat is not None and lon is not None:
        near = min(REGISTRY, key=lambda s: haversine_km(lat, lon, s.lat, s.lon))
        if haversine_km(lat, lon, near.lat, near.lon) <= max_km:
            return near
    return None


def slug_station_id(name: str) -> str:
    return "ka_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:48]
