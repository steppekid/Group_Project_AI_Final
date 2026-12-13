"""Forecast interface used by the dashboard (Aidar) and the health advisor / chatbot (Kairat).

    from src.forecast import get_forecast
    fc = get_forecast()                                   # live, next 72 h
    fc = get_forecast(mode="replay", issue_time="2025-12-20 08:00")   # offline demo from history

Returns a DataFrame, one row per hour ahead:
    time         target hour (Asia/Bishkek local time)
    horizon      hours ahead (1..72)
    pm25         forecast PM2.5, µg/m³ (ML corrected model)
    pm25_low     10th percentile  } uncertainty band
    pm25_high    90th percentile  }
    cams_pm25    raw CAMS forecast for comparison
    aqi          US AQI of pm25
    category     AQI category name (see src/aqi.py)
    actual       measured value (replay mode only, else NaN)
Attributes: fc.attrs["issue_time"], fc.attrs["mode"], fc.attrs["latest_obs"]

Live mode needs internet. If anything fails it falls back to replay of the latest cached day,
so the demo never breaks.
"""
import datetime as dt
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src import config as C
from src.aqi import pm25_to_aqi, pm25_to_category
from src.data_pipeline import AQ_URL, EMBASSY_URLS, load_embassy
from src.features import make_supervised
from src.train import load_meta, load_model, predict

FORECAST_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _predict_from_frame(frame: pd.DataFrame, issue_time: pd.Timestamp, hours: int) -> pd.DataFrame:
    sup = make_supervised(frame, horizons=list(range(1, hours + 1)))
    sup = sup[sup.issue_time == issue_time].copy()
    feats = load_meta()["models"]["corrected"]["features"]
    X = sup[feats]
    med = predict(load_model("corrected"), X)
    lo = predict(load_model("corrected", "q10"), X)
    hi = predict(load_model("corrected", "q90"), X)
    out = pd.DataFrame({
        "time": sup.target_time.values,
        "horizon": sup.horizon.values,
        "pm25": med.round(1),
        "pm25_low": np.minimum(lo, med).round(1),
        "pm25_high": np.maximum(hi, med).round(1),
        "cams_pm25": sup.cams_target.round(1).values,
        "actual": sup.y_true.values,
    })
    out["aqi"] = out.pm25.map(pm25_to_aqi)
    out["category"] = out.pm25.map(pm25_to_category)
    return out.reset_index(drop=True)


def _live_frame():
    params = {"latitude": C.LAT, "longitude": C.LON, "timezone": C.TIMEZONE,
              "past_days": 4, "forecast_days": 4}
    aq = requests.get(AQ_URL, params={**params, "hourly": ",".join(C.AQ_VARS), "domains": "cams_global"},
                      timeout=30).json()["hourly"]
    wx = requests.get(FORECAST_WEATHER_URL, params={**params, "hourly": ",".join(C.WEATHER_VARS)},
                      timeout=30).json()["hourly"]
    aq = pd.DataFrame(aq).assign(time=lambda d: pd.to_datetime(d.time)).set_index("time").add_prefix("cams_")
    wx = pd.DataFrame(wx).assign(time=lambda d: pd.to_datetime(d.time)).set_index("time")
    # latest embassy readings (current-year file)
    y = dt.date.today().year
    tmp = Path(tempfile.mkdtemp())
    for url in EMBASSY_URLS:
        r = requests.get(url.format(y=y), timeout=30)
        if r.ok and "Date" in r.text[:500]:
            (tmp / "live.csv").write_text(r.text, encoding="utf-8")
            break
    obs = load_embassy(tmp)
    frame = aq.join(wx, how="outer").join(obs, how="left")
    frame = frame.interpolate(limit=3, limit_area="inside")
    frame["pm25_obs"] = frame["pm25_obs"].where(frame.index <= obs.index.max())
    return frame, obs.dropna().index.max()


def get_forecast(mode="live", issue_time=None, hours=72) -> pd.DataFrame:
    hours = int(min(max(hours, 1), 72))
    if mode == "live":
        try:
            frame, last_obs = _live_frame()
            now = pd.Timestamp.now(tz=C.TIMEZONE).tz_localize(None).floor("h")
            issue = min(now, last_obs)
            fc = _predict_from_frame(frame, issue, hours)
            fc["actual"] = np.nan
            fc.attrs.update(mode="live", issue_time=issue, latest_obs=float(frame.pm25_obs.loc[issue]))
            return fc
        except Exception as e:  # noqa: BLE001
            print(f"Live forecast unavailable ({e}); using replay mode.")
    hist = pd.read_csv(C.PROCESSED, parse_dates=["time"], index_col="time")
    if issue_time is None:
        issue = hist.pm25_obs.dropna().index[-1] - pd.Timedelta(hours=hours)
    else:
        issue = pd.Timestamp(issue_time).floor("h")
    fc = _predict_from_frame(hist, issue, hours)
    fc.attrs.update(mode="replay", issue_time=issue, latest_obs=float(hist.pm25_obs.get(issue, np.nan)))
    return fc


def current_conditions() -> dict:
    """Latest measured value - handy for the dashboard header and the chatbot context."""
    fc = get_forecast(hours=1)
    v = fc.attrs["latest_obs"]
    return {"time": fc.attrs["issue_time"], "pm25": v, "aqi": pm25_to_aqi(v),
            "category": pm25_to_category(v), "mode": fc.attrs["mode"]}


def forecast_summary_for_llm(fc: pd.DataFrame) -> str:
    """Compact text version of the forecast for the chatbot prompt (Kairat)."""
    lines = [f"Forecast issued {fc.attrs['issue_time']:%Y-%m-%d %H:%M} (Bishkek time), "
             f"latest measured PM2.5 {fc.attrs['latest_obs']:.0f} µg/m³."]
    for _, r in fc.iloc[::3].iterrows():
        lines.append(f"{r.time:%a %d %b %H:%M}: PM2.5 {r.pm25:.0f} "
                     f"(range {r.pm25_low:.0f}-{r.pm25_high:.0f}), AQI {r.aqi}, {r.category}")
    return "\n".join(lines)


if __name__ == "__main__":
    f = get_forecast()
    print(f"mode={f.attrs['mode']} issued={f.attrs['issue_time']}")
    print(f.head(24).to_string(index=False))
