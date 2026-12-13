"""Step 1 - build the hourly dataset.

Sources
  * US Embassy Bishkek PM2.5 monitor (AirNow / State Dept.)  -> ground truth target
  * Open-Meteo Air Quality API (CAMS global model)            -> model estimate, used as a feature and baseline
  * Open-Meteo Historical Weather API (ERA5)                   -> weather features

Run:  python -m src.data_pipeline
If the embassy download fails, download the yearly CSV files by hand from
https://www.airnow.gov/international/us-embassies-and-consulates/  (Kyrgyzstan -> Bishkek)
and put them in data/raw/embassy/ . Any file name works.
"""
import datetime as dt
import io
import time

import numpy as np
import pandas as pd
import requests

from src import config as C

EMBASSY_URLS = [
    "https://dosairnowdata.org/dos/historical/Bishkek/{y}/Bishkek_PM2.5_{y}_YTD.csv",
    "https://dosairnowdata.org/dos/historical/Bishkek/{y}/Bishkek_PM2.5_{y}.csv",
]
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


# ---------------------------------------------------------------- embassy
def download_embassy(years=C.EMBASSY_YEARS):
    C.EMBASSY_DIR.mkdir(parents=True, exist_ok=True)
    for y in years:
        target = C.EMBASSY_DIR / f"Bishkek_PM2.5_{y}.csv"
        if target.exists():
            print(f"  embassy {y}: cached")
            continue
        for url in EMBASSY_URLS:
            try:
                r = requests.get(url.format(y=y), timeout=60)
                if r.ok and "Date" in r.text[:500]:
                    target.write_text(r.text, encoding="utf-8")
                    print(f"  embassy {y}: downloaded")
                    break
            except requests.RequestException:
                pass
        else:
            print(f"  embassy {y}: NOT downloaded - add the file to {C.EMBASSY_DIR} manually")


def load_embassy(folder=None) -> pd.Series:
    """Parse every AirNow CSV in data/raw/embassy into one hourly PM2.5 series (µg/m³)."""
    folder = folder or C.EMBASSY_DIR
    frames = []
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        date_col = next(c for c in df.columns if c.lower().startswith("date"))
        conc_col = next((c for c in df.columns if c.lower().startswith("raw conc")), None) \
            or next(c for c in df.columns if "conc" in c.lower())
        if {"Year", "Month", "Day", "Hour"}.issubset(df.columns):  # most reliable in AirNow files
            t = pd.to_datetime(df[["Year", "Month", "Day", "Hour"]].rename(columns=str.lower), errors="coerce")
        else:
            t = pd.to_datetime(df[date_col], format="mixed", errors="coerce")
        out = pd.DataFrame({
            "time": t,
            "pm25_obs": pd.to_numeric(df[conc_col], errors="coerce"),
        })
        if "QC Name" in df.columns:  # keep only rows the State Dept. marked valid
            out.loc[df["QC Name"].astype(str).str.strip().str.lower() != "valid", "pm25_obs"] = np.nan
        frames.append(out)
    if not frames:
        raise FileNotFoundError(f"No embassy CSV files in {folder}")
    s = pd.concat(frames).dropna(subset=["time"])
    s.loc[(s.pm25_obs < 0) | (s.pm25_obs > 1000), "pm25_obs"] = np.nan  # -999 = missing
    s = s.groupby("time")["pm25_obs"].mean()
    return s.sort_index()


# ---------------------------------------------------------------- open-meteo
def _year_chunks(start, end):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    while s <= e:
        ce = min(pd.Timestamp(year=s.year, month=12, day=31), e)
        yield s.date().isoformat(), ce.date().isoformat()
        s = ce + pd.Timedelta(days=1)


def _fetch(url, params, name):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            h = r.json()["hourly"]
            df = pd.DataFrame(h)
            df["time"] = pd.to_datetime(df["time"])
            return df.set_index("time")
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: attempt {attempt + 1} failed ({e})")
            time.sleep(3)
    raise RuntimeError(f"Could not download {name}")


def download_openmeteo(start=C.START_DATE, end=C.END_DATE):
    C.OPENMETEO_DIR.mkdir(parents=True, exist_ok=True)
    end = end or (dt.date.today() - dt.timedelta(days=6)).isoformat()  # ERA5 lags ~5 days
    for s, e in _year_chunks(start, end):
        for kind, url, vars_, extra in [
            ("cams", AQ_URL, C.AQ_VARS, {"domains": "cams_global"}),
            ("weather", WEATHER_URL, C.WEATHER_VARS, {}),
        ]:
            target = C.OPENMETEO_DIR / f"{kind}_{s}_{e}.csv"
            if target.exists():
                print(f"  {kind} {s}..{e}: cached")
                continue
            params = {"latitude": C.LAT, "longitude": C.LON, "timezone": C.TIMEZONE,
                      "hourly": ",".join(vars_), "start_date": s, "end_date": e, **extra}
            _fetch(url, params, f"{kind} {s}").to_csv(target)
            print(f"  {kind} {s}..{e}: downloaded")


def load_openmeteo(kind):
    files = sorted(C.OPENMETEO_DIR.glob(f"{kind}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No {kind} files in {C.OPENMETEO_DIR}")
    df = pd.concat(pd.read_csv(f, parse_dates=["time"], index_col="time") for f in files)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if kind == "cams":
        df = df.add_prefix("cams_")
    return df


# ---------------------------------------------------------------- merge
def build_dataset():
    obs = load_embassy()
    cams = load_openmeteo("cams")
    wx = load_openmeteo("weather")
    idx = pd.date_range(max(cams.index.min(), wx.index.min()),
                        min(cams.index.max(), wx.index.max()), freq="h")
    df = pd.DataFrame(index=idx).rename_axis("time")
    df = df.join(obs).join(cams).join(wx)
    # Open-Meteo CAMS global is 3-hourly underneath; fill short holes only.
    model_cols = [c for c in df.columns if c != "pm25_obs"]
    df[model_cols] = df[model_cols].interpolate(limit=3, limit_area="inside")
    C.PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED)

    cov = df["pm25_obs"].notna().mean() * 100
    both = df[["pm25_obs", "cams_pm2_5"]].dropna()
    print(f"\nSaved {C.PROCESSED}  ({len(df):,} hours, {df.index.min()} -> {df.index.max()})")
    print(f"Embassy coverage: {cov:.1f}% of hours")
    if len(both):
        bias = (both.cams_pm2_5 - both.pm25_obs).mean()
        r = both.corr().iloc[0, 1]
        print(f"CAMS vs embassy: mean bias {bias:+.1f} µg/m³, correlation {r:.2f}")
    return df


if __name__ == "__main__":
    print("Downloading embassy data ...")
    download_embassy()
    print("Downloading Open-Meteo data ...")
    download_openmeteo()
    build_dataset()
