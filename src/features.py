"""Step 2 - feature engineering without data leakage.

Every row is one forecast: issued at hour t ("issue time") for hour t+h ("target time").

CAUSAL features  -> only what is known at issue time t:
    recent embassy readings, recent CAMS values, current weather, calendar of the target hour.
FORECAST features -> what forecast services publish at time t for the target hour
    (CAMS PM2.5 forecast, weather forecast). Used only by the "CAMS-corrected" model.

Leakage note for the report: Open-Meteo's history contains CAMS/ERA5 values *for* each hour,
not the forecasts that were *issued* before that hour. So in back-testing, FORECAST features are
slightly better than a real forecast would be. The raw-CAMS baseline gets exactly the same
advantage, so the corrected-model vs CAMS comparison stays fair. The causal model never uses them.
"""
import numpy as np
import pandas as pd

from src import config as C

OBS = "pm25_obs"


def _past_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features at issue time t (do not depend on horizon)."""
    y = df[OBS]
    f = pd.DataFrame(index=df.index)
    for lag in [0, 1, 2, 3, 6, 12, 24, 48]:
        f[f"obs_lag{lag}"] = y.shift(lag)
    for w in [6, 24, 72]:
        f[f"obs_mean{w}"] = y.rolling(w, min_periods=max(1, w // 3)).mean()
    f["obs_max24"] = y.rolling(24, min_periods=8).max()
    f["obs_trend3"] = y - y.shift(3)

    f["cams_now"] = df["cams_pm2_5"]
    f["cams_mean24"] = df["cams_pm2_5"].rolling(24, min_periods=8).mean()
    # how wrong CAMS has been recently -> lets the model learn a local bias correction
    f["cams_bias24"] = (df["cams_pm2_5"] - y).rolling(24, min_periods=8).mean()

    f["temp_now"] = df["temperature_2m"]
    f["temp_mean24"] = df["temperature_2m"].rolling(24, min_periods=8).mean()
    f["rh_now"] = df["relative_humidity_2m"]
    f["wind_now"] = df["wind_speed_10m"]
    f["wind_mean24"] = df["wind_speed_10m"].rolling(24, min_periods=8).mean()
    f["pressure_now"] = df["surface_pressure"]
    f["pressure_chg24"] = df["surface_pressure"] - df["surface_pressure"].shift(24)
    f["precip24"] = df["precipitation"].rolling(24, min_periods=8).sum()
    return f


FORECAST_COLS = ["cams_target", "temp_target", "wind_target", "rh_target",
                 "precip_target", "cloud_target", "cams_target_minus_bias"]


def make_supervised(df: pd.DataFrame, horizons=C.HORIZONS) -> pd.DataFrame:
    """Long table: one row per (issue time, horizon)."""
    past = _past_features(df)
    y = df[OBS]
    rows = []
    for h in horizons:
        f = past.copy()
        target_time = df.index + pd.Timedelta(hours=h)
        f["horizon"] = h
        f["target_time"] = target_time
        # same clock hour as the target, on the latest day already observed
        back = 24 * int(np.ceil(h / 24))
        f["obs_same_hour_prev_day"] = y.shift(back - h)
        # calendar of the target hour (always known)
        hr = target_time.hour
        doy = target_time.dayofyear
        f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        f["weekday"] = target_time.dayofweek
        f["heating_season"] = target_time.month.isin([10, 11, 12, 1, 2, 3, 4]).astype(int)
        # forecast-service values for the target hour (corrected model only)
        f["cams_target"] = df["cams_pm2_5"].shift(-h)
        f["temp_target"] = df["temperature_2m"].shift(-h)
        f["wind_target"] = df["wind_speed_10m"].shift(-h)
        f["rh_target"] = df["relative_humidity_2m"].shift(-h)
        f["precip_target"] = df["precipitation"].shift(-h)
        f["cloud_target"] = df["cloud_cover"].shift(-h)
        f["cams_target_minus_bias"] = f["cams_target"] - f["cams_bias24"]
        # label + baselines
        f["y_true"] = y.shift(-h)
        f["pred_persistence"] = y               # "PM2.5 in h hours = PM2.5 now"
        f["pred_cams"] = df["cams_pm2_5"].shift(-h)
        rows.append(f)
    out = pd.concat(rows).rename_axis("issue_time").reset_index()
    return out


def feature_lists(sup: pd.DataFrame):
    non_features = {"issue_time", "target_time", "y_true", "pred_persistence", "pred_cams"}
    all_feats = [c for c in sup.columns if c not in non_features]
    causal = [c for c in all_feats if c not in FORECAST_COLS]
    corrected = all_feats
    return causal, corrected


def chronological_split(sup: pd.DataFrame):
    """Split by TARGET time so no test hour is ever seen in training.
    A gap of max(horizon) hours is dropped at each boundary to stop overlap."""
    gap = pd.Timedelta(hours=max(C.HORIZONS))
    val_start, test_start = pd.Timestamp(C.VAL_START), pd.Timestamp(C.TEST_START)
    t = sup["target_time"]
    i = sup["issue_time"]
    train = sup[(t < val_start - gap)]
    val = sup[(i >= val_start) & (t < test_start - gap)]
    test = sup[(i >= test_start)]
    return train, val, test
