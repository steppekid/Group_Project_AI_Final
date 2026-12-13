"""TESTING ONLY - creates fake data in the real file formats so the pipeline can be tested offline.
Never use results from synthetic data in the report or slides.

Run:  python -m tools.make_synthetic     then the normal steps (build, train, evaluate).
Delete data/raw/*, data/processed/*, models/*, reports/* before running on real data.
"""
import numpy as np
import pandas as pd

from src import config as C

rng = np.random.default_rng(0)
idx = pd.date_range("2022-08-01", "2026-12-05 23:00", freq="h")
n = len(idx)
doy, hr = idx.dayofyear.to_numpy(), idx.hour.to_numpy()

season = np.cos(2 * np.pi * (doy - 15) / 365.25)          # +1 mid-January, -1 mid-July
temp = 12 - 16 * season + 6 * np.sin(2 * np.pi * (hr - 9) / 24) + np.cumsum(rng.normal(0, 0.3, n)) * 0.05
temp += pd.Series(rng.normal(0, 2, n)).rolling(48, min_periods=1).mean().to_numpy() * 3
wind = np.clip(2.5 + 1.5 * np.sin(2 * np.pi * (hr - 14) / 24) + rng.gamma(2, 0.8, n) - 1.5, 0.2, None)
wind = pd.Series(wind).rolling(6, min_periods=1).mean().to_numpy()
rh = np.clip(60 + 15 * season - 1.5 * (temp - temp.mean()) + rng.normal(0, 8, n), 10, 100)
pressure = 915 + 6 * season + pd.Series(rng.normal(0, 1, n)).rolling(72, min_periods=1).sum().to_numpy() * 0.3
precip = np.where(rng.random(n) < 0.04, rng.gamma(1, 1.2, n), 0)
cloud = np.clip(50 + 20 * season + rng.normal(0, 25, n), 0, 100)

heating = np.clip(season + 0.2, 0, None)                   # heating demand
evening = np.exp(-((hr - 21) % 24 - 0) ** 2 / 18) + 0.6 * np.exp(-((hr - 8) ** 2) / 8)
inversion = np.clip(3.5 - wind, 0, None) * np.clip(5 - temp, 0, None) / 10
noise = np.zeros(n)
for i in range(1, n):
    noise[i] = 0.93 * noise[i - 1] + rng.normal(0, 0.12)
true = (10 + 70 * heating * (0.5 + evening) * (1 + inversion)) * np.exp(noise) * (1 - 0.3 * (precip > 0))
true = np.clip(true, 2, 600)

cams = pd.Series(true).rolling(9, center=True, min_periods=1).mean().to_numpy()
cams = 6 + 0.55 * cams * np.exp(rng.normal(0, 0.25, n))   # CAMS underestimates winter peaks
obs = true * np.exp(rng.normal(0, 0.08, n))
gaps = rng.random(n) < 0.03
obs[gaps] = -999

C.EMBASSY_DIR.mkdir(parents=True, exist_ok=True)
C.OPENMETEO_DIR.mkdir(parents=True, exist_ok=True)
emb = pd.DataFrame({
    "Site": "Bishkek", "Parameter": "PM2.5 - Principal",
    "Date (LT)": idx.strftime("%Y-%m-%d %I:%M %p"),
    "Year": idx.year, "Month": idx.month, "Day": idx.day, "Hour": idx.hour,
    "NowCast Conc.": np.round(obs, 1), "AQI": -999, "AQI Category": "",
    "Raw Conc.": np.round(obs, 1), "Conc. Unit": "UG/M3", "Duration": "1 Hr",
    "QC Name": np.where(gaps, "Missing", "Valid"),
})
for y, g in emb.groupby("Year"):
    g.to_csv(C.EMBASSY_DIR / f"Bishkek_PM2.5_{y}.csv", index=False)

aq = pd.DataFrame({"time": idx, "pm2_5": cams.round(1), "pm10": (cams * 1.4).round(1),
                   "nitrogen_dioxide": (20 + 15 * heating + rng.normal(0, 4, n)).round(1),
                   "carbon_monoxide": (300 + 400 * heating + rng.normal(0, 50, n)).round(0)})
wx = pd.DataFrame({"time": idx, "temperature_2m": temp.round(1), "relative_humidity_2m": rh.round(0),
                   "wind_speed_10m": (wind * 3.6).round(1), "wind_direction_10m": rng.integers(0, 360, n),
                   "surface_pressure": pressure.round(1), "precipitation": precip.round(1),
                   "cloud_cover": cloud.round(0)})
for y in idx.year.unique():
    m = idx.year == y
    s, e = idx[m].min().date(), idx[m].max().date()
    aq[m].to_csv(C.OPENMETEO_DIR / f"cams_{s}_{e}.csv", index=False)
    wx[m].to_csv(C.OPENMETEO_DIR / f"weather_{s}_{e}.csv", index=False)
print(f"Synthetic data written ({n:,} hours). TESTING ONLY.")
