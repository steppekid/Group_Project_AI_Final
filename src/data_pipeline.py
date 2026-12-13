"""Step 1 - build the hourly dataset.

Sources
  * US Embassy Bishkek PM2.5 monitor (AirNow / State Dept.)  -> ground truth target
  * Open-Meteo Air Quality API (CAMS global model)            -> model estimate, used as a feature and baseline
  * Open-Meteo Historical Weather API (ERA5)                   -> weather features

Run:  python -m src.data_pipeline

Embassy data source
  The State Dept. site that used to host the yearly embassy CSVs (dosairnowdata.org) went
  offline when the embassy air-quality programme was shut down in March 2025. The same hourly
  readings are still in the public AirNow archive (files.airnowtech.org), site 417BI1010001
  "U.S. Department of State Kyrgyzstan - Bishkek". Each archive file holds one hour for the
  whole AirNow network (~0.7 MB) and is sorted by site ID, so we fetch only a few KB around
  the Bishkek row with HTTP range requests. Times in the archive are UTC; we convert to
  Asia/Bishkek (UTC+6, no daylight saving).
  Results are cached per month in data/raw/embassy/airnow_YYYY-MM.csv. Any other CSV with a
  Date column and a concentration column (e.g. an old AirNow yearly file) is read as well.
"""
import datetime as dt
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from src import config as C

AIRNOW_URL = "https://files.airnowtech.org/airnow/{t:%Y}/{t:%Y%m%d}/HourlyData_{t:%Y%m%d%H}.dat"
AIRNOW_SITE = "417BI1010001"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


# ---------------------------------------------------------------- embassy
_local = threading.local()


def _session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def _get_range(url, a, b):
    """Return (text, first_byte, total_size) for bytes a..b, or None if the file does not exist."""
    for attempt in range(4):
        try:
            r = _session().get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 206:
                m = re.match(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                return r.content.decode("latin-1"), int(m.group(1)), int(m.group(3))
            if r.status_code == 200:  # server ignored the range
                return r.content.decode("latin-1"), 0, len(r.content)
            if r.status_code == 416:  # range past end of file
                total = int(r.headers.get("Content-Range", "*/0").split("/")[-1])
                return "", total, total
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    raise RuntimeError(f"AirNow request failed: {url}")


def _airnow_hour(t_utc, guess=0.66, window=16384):
    """PM2.5 value of the embassy site for one UTC hour: float, NaN if not reported, None if no file."""
    url = AIRNOW_URL.format(t=t_utc)
    lo, hi, total = 0, None, None
    pos = None
    for _ in range(12):
        if pos is None:
            pos = int(guess * 720_000)
        got = _get_range(url, max(pos - window // 2, 0), max(pos - window // 2, 0) + window - 1)
        if got is None:
            return None
        text, first, total = got
        if hi is None:
            hi = total
        lines = text.split("\n")
        if first > 0:
            lines = lines[1:]          # first line may be cut
        if first + len(text) < total:
            lines = lines[:-1]         # last line may be cut
        ids = [ln.split("|")[2] for ln in lines if ln.count("|") >= 8]
        for ln in lines:
            f = ln.split("|")
            if len(f) >= 8 and f[2] == AIRNOW_SITE and f[5].strip().upper() == "PM2.5":
                return float(f[7])
        if not ids:
            if first >= total:     # past the end
                hi = min(hi, first)
            else:
                window *= 2
            pos = (lo + hi) // 2
            continue
        if ids[-1] < AIRNOW_SITE:
            lo = max(lo, first + len(text))
        elif ids[0] > AIRNOW_SITE:
            hi = min(hi, first)
        else:
            return np.nan              # window straddles where the site would be: not reported
        if hi - lo <= 0:
            return np.nan
        pos = (lo + hi) // 2
    return np.nan


def download_embassy(start=C.START_DATE, end=C.EMBASSY_END, workers=32):
    """Download the embassy hourly series from the AirNow archive, cached by month."""
    C.EMBASSY_DIR.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    this_month = pd.Timestamp.now().to_period("M")
    for m in months:
        target = C.EMBASSY_DIR / f"airnow_{m}.csv"
        if target.exists():
            print(f"  embassy {m}: cached")
            continue
        # local-time month -> UTC hours
        hours_local = pd.date_range(m.start_time, m.end_time.floor("h"), freq="h")
        hours_utc = hours_local - pd.Timedelta(hours=C.UTC_OFFSET_HOURS)
        with ThreadPoolExecutor(workers) as ex:
            vals = list(ex.map(_airnow_hour, hours_utc))
        conc = [np.nan if v is None else v for v in vals]
        df = pd.DataFrame({
            "Date (LT)": hours_local.strftime("%Y-%m-%d %H:%M"),
            "Year": hours_local.year, "Month": hours_local.month,
            "Day": hours_local.day, "Hour": hours_local.hour,
            "Raw Conc.": conc,
        })
        n = int(df["Raw Conc."].notna().sum())
        missing_files = sum(v is None for v in vals)
        if m < this_month:  # don't cache a month that is still running
            df.to_csv(target, index=False)
        print(f"  embassy {m}: {n}/{len(df)} hours"
              + (f" ({missing_files} archive files missing)" if missing_files else ""))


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
        if f.name.startswith("airnow_"):
            # The AirNow archive has no QC flag. The monitor reports whole numbers; from Apr 2023 the
            # feed also contains decimal readings that are mostly dropouts (median 1.2 µg/m³, typically
            # 4-25% of the whole-number readings either side of them). Drop decimal readings < 5 µg/m³.
            v = out["pm25_obs"]
            out.loc[(v % 1 != 0) & (v < 5), "pm25_obs"] = np.nan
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
    # Stop at the last embassy reading: without ground truth there is nothing to train or score.
    idx = pd.date_range(max(cams.index.min(), wx.index.min()),
                        min(cams.index.max(), wx.index.max(), obs.dropna().index.max()), freq="h")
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
        heat = both.index.month.isin([10, 11, 12, 1, 2, 3, 4])
        for name, part in [("heating season Oct-Apr", both[heat]), ("rest of year May-Sep", both[~heat])]:
            if len(part):
                print(f"  {name}: embassy mean {part.pm25_obs.mean():.1f}, CAMS mean {part.cams_pm2_5.mean():.1f}, "
                      f"bias {(part.cams_pm2_5 - part.pm25_obs).mean():+.1f} µg/m³, "
                      f"correlation {part.corr().iloc[0, 1]:.2f}")
    return df


if __name__ == "__main__":
    print("Downloading embassy data ...")
    download_embassy()
    print("Downloading Open-Meteo data ...")
    download_openmeteo()
    build_dataset()
