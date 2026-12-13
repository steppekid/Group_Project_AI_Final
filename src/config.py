"""Central settings for BishkekAir. Edit dates here, nothing else needs to change."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
EMBASSY_DIR = DATA_RAW / "embassy"
OPENMETEO_DIR = DATA_RAW / "openmeteo"
PROCESSED = ROOT / "data" / "processed" / "hourly.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# US Embassy Bishkek monitor (ground truth). Coordinates are approximate (south Bishkek).
LAT, LON = 42.84, 74.60
TIMEZONE = "Asia/Bishkek"  # UTC+6, same as the AirNow "Date (LT)" column

# Open-Meteo CAMS global history starts around August 2022, so this is the usable overlap.
START_DATE = "2022-08-01"
END_DATE = None            # None = up to a few days ago
EMBASSY_YEARS = [2022, 2023, 2024, 2025, 2026]

# Chronological split (no shuffling). Everything before VAL_START trains the model,
# VAL_START..TEST_START is used for early stopping / sanity checks,
# TEST_START onwards is touched only once, in evaluate.py.
VAL_START = "2025-01-01"
TEST_START = "2025-07-01"

# Forecast horizons (hours ahead) the model is trained and evaluated on.
HORIZONS = [1, 3, 6, 12, 18, 24, 36, 48, 60, 72]
EVAL_HORIZONS = [1, 6, 12, 24, 48, 72]

AQ_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"]
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                "wind_direction_10m", "surface_pressure", "precipitation", "cloud_cover"]

RANDOM_STATE = 42
