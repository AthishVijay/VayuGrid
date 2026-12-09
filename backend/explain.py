"""'Why this AQI?' — explanations for a point prediction, built only from facts the server already holds.

`build_drivers` is deterministic (always available, used by /api/v1/aqi/point). `gemini_explain` optionally
rephrases the same facts in plain language when GEMINI_API_KEY is set; it is told to use nothing else, and any
failure falls back to the rule-based summary. The key is read server-side only and never sent to the browser.
"""
from __future__ import annotations

import logging
import math
import time

import httpx

log = logging.getLogger(__name__)

POLLUTANT_LABEL = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂"}
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
ROAD_LABEL = {"motorway": "a motorway", "trunk": "a trunk road", "primary": "a primary arterial", "secondary": "a secondary road",
              "tertiary": "a tertiary road", "residential": "a residential street", "unclassified": "a minor road"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 11.25) // 22.5) % 16]


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def build_drivers(f: dict) -> tuple[list[dict], str]:
    """f: facts dict assembled by GraphManager.point. Returns (drivers, one-paragraph summary)."""
    drivers: list[dict] = []
    near = f.get("nearest_station")
    if near and near.get("aqi") is not None:
        d = near["distance_km"]
        drivers.append({"kind": "station", "label": "Nearest monitor",
                        "detail": (f"{near['name']} has no live reading right now; its estimated AQI is {near['aqi']}, {d:.1f} km away."
                                   if near["source"] == "ESTIMATED" else
                                   f"{near['name']} ({near['source']}) reads AQI {near['aqi']}, {d:.1f} km away.")})

    spd, frm = f.get("wind_speed_ms"), f.get("wind_from_deg")
    if spd is not None:
        if spd < 1.0:
            drivers.append({"kind": "wind", "label": "Calm wind",
                            "detail": f"Wind is only {spd:.1f} m/s, so pollution disperses slowly and builds up locally."})
        else:
            txt = f"Wind {spd:.1f} m/s from the {compass(frm)}."
            if near and near.get("distance_km", 0) >= 0.3:
                to = (frm + 180) % 360
                align = math.cos(math.radians(bearing_deg(near["lat"], near["lon"], f["lat"], f["lon"]) - to))
                if align > 0.5:
                    txt += f" This point is downwind of {near['name']}, so air from there drifts here."
                elif align < -0.5:
                    txt += f" This point is upwind of {near['name']}, so it gets less of that station's air."
            drivers.append({"kind": "wind", "label": "Wind", "detail": txt})

    road = f.get("road_class")
    if road:
        name = f.get("road_name")
        drivers.append({"kind": "road", "label": "Road",
                        "detail": f"Nearest road segment is {ROAD_LABEL.get(road, road)}" + (f" ({name})." if name else ".")})

    t = f.get("traffic_proxy")
    if t is not None:
        level = "heavy" if t >= 0.66 else "moderate" if t >= 0.33 else "light"
        drivers.append({"kind": "traffic", "label": "Traffic (assumed)",
                        "detail": f"Time-of-day profile puts traffic here at {level} ({t:.0%}). This is an assumed profile, not measured traffic."})

    dom = f.get("dominant_pollutant")
    if dom:
        drivers.append({"kind": "pollutant", "label": "Main pollutant",
                        "detail": f"{POLLUTANT_LABEL.get(dom, dom)} drives the AQI (sub-index {f['dominant_sub_index']:.0f})."})

    idw_aqi, aqi = f.get("idw_baseline_aqi"), f["aqi"]
    if idw_aqi is not None and f.get("within_graph") and f.get("model_mode") == "gnn":
        delta = aqi - idw_aqi
        if abs(delta) >= 5:
            word = "higher" if delta > 0 else "lower"
            drivers.append({"kind": "model", "label": "GNN vs IDW",
                            "detail": f"The GNN is {abs(delta)} AQI {word} than plain distance-weighting of stations ({idw_aqi}), "
                                      "because it also uses wind direction and the road network."})
        else:
            drivers.append({"kind": "model", "label": "GNN vs IDW",
                            "detail": f"The GNN agrees with plain distance-weighting of stations ({idw_aqi}) to within {abs(delta)} AQI."})

    c = f.get("confidence", 0)
    conf_word = "high" if c >= 0.7 else "medium" if c >= 0.4 else "low"
    reason = "" if c >= 0.7 else " because the nearest monitor is far away" if near and near.get("distance_km", 0) > 3 else ""
    drivers.append({"kind": "confidence", "label": "Confidence", "detail": f"{conf_word.capitalize()} ({c:.0%}){reason}."})

    lead = f"Predicted AQI {aqi} ({f['naqi_band']})."
    key = [d["detail"] for d in drivers if d["kind"] in ("station", "wind", "pollutant")]
    return drivers, " ".join([lead, *key])


# ---------------------------------------------------------------------- optional Gemini rephrasing
_cache: dict[tuple, tuple[float, str]] = {}
_CACHE_TTL_S = 15 * 60


def _prompt(f: dict, drivers: list[dict]) -> str:
    facts = "\n".join(f"- {d['label']}: {d['detail']}" for d in drivers)
    return ("You explain air quality to residents of Bengaluru. Using ONLY the facts below (do not add numbers, places or causes "
            "that are not listed), write 2-3 short plain-English sentences explaining why the air at this spot is the way it is, "
            "then one practical health tip for this AQI level. No headings, no bullet points.\n\n"
            f"Predicted AQI: {f['aqi']} (Indian NAQI, band {f['naqi_band']}).\n{facts}")


async def gemini_explain(f: dict, drivers: list[dict], api_key: str, model: str, timeout_s: float = 12.0) -> str | None:
    """Returns Gemini's text, or None on any failure (caller falls back to the rule-based summary)."""
    if not api_key:
        return None
    key = (f.get("segment_id") if f.get("within_graph") else (round(f["lat"], 3), round(f["lon"], 3)), f.get("rebuilt_at"))
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < _CACHE_TTL_S:
        return hit[1]
    body = {"contents": [{"role": "user", "parts": [{"text": _prompt(f, drivers)}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 400}}
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.post(GEMINI_URL.format(model=model), json=body, headers={"x-goog-api-key": api_key})
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
    except Exception as exc:  # noqa: BLE001
        log.warning("Gemini explain failed (%s); using rule-based summary", type(exc).__name__)
        return None
    if not text:
        return None
    if len(_cache) > 2000:
        _cache.clear()
    _cache[key] = (time.monotonic(), text)
    return text
