"""Indian National Air Quality Index (CPCB NAQI, 2014).

Breakpoint conversion is ONLY for physical concentrations (value_type="concentration").
data.gov.in records are already sub-indices (value_type="naqi_subindex"); use
`aqi_from_subindices` for those and never `sub_index`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

CONCENTRATION = "concentration"
NAQI_SUBINDEX = "naqi_subindex"
VALUE_TYPES = (CONCENTRATION, NAQI_SUBINDEX)

# (C_lo, C_hi, I_lo, I_hi) — official CPCB table. Units µg/m³ except CO (mg/m³).
# PM10/PM2.5/NO2/SO2/NH3 are 24-h; O3 and CO are 8-h averages.
BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200), (251, 350, 201, 300), (351, 430, 301, 400), (431, 600, 401, 500)],
    "pm25": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200), (91, 120, 201, 300), (121, 250, 301, 400), (251, 500, 401, 500)],
    "no2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200), (181, 280, 201, 300), (281, 400, 301, 400), (401, 800, 401, 500)],
    "o3": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200), (169, 208, 201, 300), (209, 748, 301, 400), (749, 1000, 401, 500)],
    "co": [(0, 1.0, 0, 50), (1.1, 2.0, 51, 100), (2.1, 10, 101, 200), (10.1, 17, 201, 300), (17.1, 34, 301, 400), (34.1, 50, 401, 500)],
    "so2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200), (381, 800, 201, 300), (801, 1600, 301, 400), (1601, 2400, 401, 500)],
    "nh3": [(0, 200, 0, 50), (201, 400, 51, 100), (401, 800, 101, 200), (801, 1200, 201, 300), (1201, 1800, 301, 400), (1801, 2400, 401, 500)],
}
UNITS = {p: ("mg/m3" if p == "co" else "ug/m3") for p in BREAKPOINTS}

POLLUTANT_ALIASES = {
    "pm2.5": "pm25", "pm25": "pm25", "pm 2.5": "pm25", "pm10": "pm10", "no2": "no2", "so2": "so2",
    "co": "co", "o3": "o3", "ozone": "o3", "nh3": "nh3",
}


def canonical_pollutant(name: str) -> str | None:
    return POLLUTANT_ALIASES.get(name.strip().lower().replace("_", "."))


def sub_index(pollutant: str, concentration: float) -> float:
    """CPCB linear sub-index for a physical concentration. Raises for unknown pollutants."""
    table = BREAKPOINTS[pollutant]
    c = max(0.0, float(concentration))
    for c_lo, c_hi, i_lo, i_hi in table:
        if c <= c_hi:
            if c < c_lo:  # falls in the rounding gap between segments (e.g. PM2.5 30.4)
                return float(i_lo)
            return i_lo + (i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo)
    return 500.0


def concentration_from_sub_index(pollutant: str, index: float) -> float:
    """Inverse of `sub_index` (estimate only, used to derive model features from sub-indices)."""
    idx = min(max(0.0, float(index)), 500.0)
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[pollutant]:
        if idx <= i_hi:
            if idx < i_lo:
                return float(c_lo)
            return c_lo + (c_hi - c_lo) / (i_hi - i_lo) * (idx - i_lo)
    return float(BREAKPOINTS[pollutant][-1][1])


def _composite(sub_indices: Mapping[str, float]) -> int | None:
    valid = {p: v for p, v in sub_indices.items() if v is not None}
    if len(valid) < 3 or not ({"pm25", "pm10"} & valid.keys()):
        return None
    return int(round(min(500.0, max(valid.values()))))


def aqi_from_concentrations(conc: Mapping[str, float | None]) -> tuple[int | None, dict[str, float]]:
    """Composite AQI from raw concentrations (value_type="concentration")."""
    subs = {p: sub_index(p, v) for p, v in conc.items() if v is not None and p in BREAKPOINTS}
    return _composite(subs), subs


def aqi_from_subindices(subs: Mapping[str, float | None]) -> int | None:
    """Composite AQI from pre-computed NAQI sub-indices (value_type="naqi_subindex").

    AQI = max sub-index, valid only with >=3 pollutants including PM2.5 or PM10.
    """
    return _composite({p: (float(v) if v is not None else None) for p, v in subs.items() if p in BREAKPOINTS})


@dataclass(frozen=True)
class Band:
    name: str
    lo: int
    hi: int
    color: str
    advisory: str


BANDS = [
    Band("Good", 0, 50, "#00B050", "Minimal impact."),
    Band("Satisfactory", 51, 100, "#92D050", "Minor breathing discomfort to sensitive people."),
    Band("Moderate", 101, 200, "#FFFF00", "Breathing discomfort to people with lung disease such as asthma, and discomfort to people with heart disease, children and older adults."),
    Band("Poor", 201, 300, "#FF9900", "Breathing discomfort to most people on prolonged exposure, and discomfort to people with heart disease."),
    Band("Very Poor", 301, 400, "#FF0000", "Respiratory illness on prolonged exposure. Effect may be more pronounced in people with lung and heart diseases."),
    Band("Severe", 401, 500, "#800000", "Affects healthy people and seriously impacts those with existing diseases. Avoid outdoor activity."),
]


def band_for(aqi: float | None) -> Band:
    if aqi is None:
        return BANDS[0]
    a = round(float(aqi))
    for b in BANDS:
        if a <= b.hi:
            return b
    return BANDS[-1]


# ---------------------------------------------------------------------------- vectorised (numpy)
def sub_index_vec(pollutant: str, conc):
    """Vectorised `sub_index` (identical piecewise rule, incl. rounding gaps and the 500 cap). NaN → NaN."""
    import numpy as np

    c = np.maximum(np.asarray(conc, dtype=np.float64), 0.0)
    out = np.full(c.shape, 500.0)
    done = np.isnan(c)
    out[done] = np.nan
    for c_lo, c_hi, i_lo, i_hi in BREAKPOINTS[pollutant]:
        sel = ~done & (c <= c_hi)
        lin = i_lo + (i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo)
        out[sel] = np.where(c[sel] < c_lo, float(i_lo), lin[sel])
        done |= sel
    return out


def aqi_vec(pm25, pm10, no2):
    """Vectorised 3-pollutant NAQI: max sub-index of PM2.5/PM10/NO2, defined only where ALL three are
    present (the ≥3-pollutants-incl-PM rule); NaN elsewhere."""
    import numpy as np

    subs = np.stack([sub_index_vec("pm25", pm25), sub_index_vec("pm10", pm10), sub_index_vec("no2", no2)])
    return np.where(np.isnan(subs).any(axis=0), np.nan, np.nanmax(np.where(np.isnan(subs), -1, subs), axis=0))


def band_index_vec(aqi):
    """0..5 NAQI band per AQI value (NaN → -1)."""
    import numpy as np

    a = np.asarray(aqi, dtype=np.float64)
    idx = np.digitize(np.round(a), [50.5, 100.5, 200.5, 300.5, 400.5])
    return np.where(np.isnan(a), -1, idx)


# ---------------------------------------------------------------------------- US EPA AQI (display only)
# For the NAQI / US AQI switch: most consumer apps (Google, IQAir, Apple Weather, AccuWeather) show US AQI.
# US EPA breakpoints (PM2.5 revised Feb 2024). Input concentrations are µg/m³; NO2 is converted to ppb
# (25 °C, 1 atm: 1 ppb = 1.88 µg/m³). Never used for training or for the official NAQI value.
US_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm25": [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
             (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)],
    "pm10": [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
             (355, 424, 201, 300), (425, 604, 301, 500)],
    "no2": [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
            (650, 1249, 201, 300), (1250, 2049, 301, 500)],   # ppb
}
NO2_UG_PER_PPB = 1.88


def us_sub_index_vec(pollutant: str, conc):
    """Vectorised US EPA sub-index. Concentrations are truncated to the EPA reporting precision; NaN → NaN."""
    import numpy as np

    c = np.asarray(conc, dtype=np.float64)
    if pollutant == "no2":
        c = c / NO2_UG_PER_PPB
    c = np.floor(np.maximum(c, 0.0) * 10) / 10 if pollutant == "pm25" else np.floor(np.maximum(c, 0.0))
    out = np.full(c.shape, 500.0)
    done = np.isnan(c)
    out[done] = np.nan
    for c_lo, c_hi, i_lo, i_hi in US_BREAKPOINTS[pollutant]:
        sel = ~done & (c <= c_hi)
        lin = i_lo + (i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo)
        out[sel] = np.where(c[sel] < c_lo, float(i_lo), lin[sel])
        done |= sel
    return out


def us_aqi_vec(pm25, pm10, no2=None):
    """Vectorised US AQI = max available sub-index of PM2.5 / PM10 / NO2 (needs PM2.5 or PM10); NaN otherwise."""
    import numpy as np

    pm25 = np.asarray(pm25, dtype=np.float64)
    no2 = np.full(pm25.shape, np.nan) if no2 is None else no2
    subs = np.stack([us_sub_index_vec("pm25", pm25), us_sub_index_vec("pm10", pm10), us_sub_index_vec("no2", no2)])
    has_pm = ~np.isnan(subs[:2]).all(axis=0)
    best = np.nanmax(np.where(np.isnan(subs), -1.0, subs), axis=0)
    return np.where(has_pm, np.round(best), np.nan)


def us_aqi(pm25: float | None, pm10: float | None, no2: float | None = None) -> int | None:
    import numpy as np

    v = us_aqi_vec(*(np.nan if x is None else float(x) for x in (pm25, pm10, no2)))
    return None if np.isnan(v) else int(v)
