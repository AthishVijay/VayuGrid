"""Experimental traffic proxy features (major-road distance and rush-hour indicator)."""
import numpy as np
import pandas as pd

from graph_engine.road_graph import load_static_graph
from graph_engine.traffic_proxy import MajorRoadIndex, peak_indicator, proxy_features


# ---------------------------------------------------------------- experimental traffic proxy
def test_peak_indicator_weekday_rush_hours_only():
    t = pd.DatetimeIndex(["2026-12-07 09:00", "2026-12-07 13:00", "2026-12-07 18:30", "2026-12-12 09:00"], tz="Asia/Kolkata").tz_convert("UTC")
    assert peak_indicator(t).tolist() == [1.0, 0.0, 1.0, 0.0]        # Mon 09:00, Mon 13:00, Mon 18:30, Sat 09:00


def test_major_road_proxy_features_on_dev_graph():
    g = load_static_graph("dev")
    idx = MajorRoadIndex(g)
    assert len(idx.xy) > 0
    lon, lat = g.proj.to_lonlat(idx.xy[:1])[0]
    d_on, km_on = idx.static_features(lat, lon)
    assert d_on < 0.01 and km_on > 0
    t = pd.date_range("2026-12-07", periods=48, freq="h", tz="UTC")
    f = proxy_features(idx, 12.975, 77.595, t)
    assert f.shape == (48, 4) and np.isfinite(f).all()
    assert set(np.unique(f[:, 2])) <= {0.0, 1.0} and (f[:, 3] <= f[:, 2] + 1e-9).all()
