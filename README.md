# BishkekAir

COMP3071, Group AKA. This folder holds the data pipeline, the PM2.5 forecasting models and their evaluation, plus the Streamlit dashboard.

## Start the dashboard
After the 3 commands below have run once:
```bash
streamlit run app.py
```
Use **Replay** mode for the presentation. It runs the model on a past day (the default is the most polluted day of the test period) and shows the forecast next to what was actually measured. It doesn't need internet, except for the map background.

## Integration contract (advisor and assistant)
The dashboard connects these two files automatically if they exist, so no changes to `app.py` are needed.

**`src/advisor.py`** (health advisor):
```python
def advise(forecast: pd.DataFrame, profile: dict) -> list[dict]:
    # forecast: output of get_forecast() (columns time, pm25, aqi, category, ...)
    # profile:  {"age_group": "adult"|"child"|"senior",
    #            "conditions": list of "asthma"|"heart"|"pregnant",
    #            "activity": "walk"|"run"|"commute"|"outdoor_kids"|"none"}
    return [{"title": "Avoid outdoor running", "advice": "...",
             "rule": "R3: IF category >= Unhealthy AND activity = run THEN ...",
             "severity": 3,          # 0-1 green, 2 yellow, 3+ red
             "time": "18:00-23:00"}] # optional
```

**`src/assistant.py`** (LLM assistant):
```python
def answer(question: str, forecast_text: str, advice: list[dict], forecast=None) -> str:
    # forecast_text: from forecast_summary_for_llm(fc); advice: output of advise(); forecast: the DataFrame
    return "..."
```
Keep API keys in an environment variable (for example `OPENAI_API_KEY`), never in the code.

## Setup
```bash
pip install -r requirements.txt
```

## Run with real data (3 commands)
```bash
python -m src.data_pipeline    # downloads embassy + Open-Meteo data → data/processed/hourly.csv
python -m src.train            # trains the models → models/
python -m src.evaluate         # test results → reports/metrics.md, reports/figures/*.png
```
Run all commands from this folder, the one that contains `src/`.

**If the embassy download fails**, download the yearly CSV files for Bishkek by hand from
https://www.airnow.gov/international/us-embassies-and-consulates/ (Kyrgyzstan → Bishkek, years 2022–2026).
Put them in `data/raw/embassy/` and run `python -m src.data_pipeline` again. Any file name works.

Downloaded files are cached, so running the scripts a second time skips the download.

## Using the forecast (for the dashboard and advisor)
```python
from src.forecast import get_forecast, current_conditions, forecast_summary_for_llm
from src.aqi import pm25_to_aqi, pm25_to_category, COLORS

fc = get_forecast()                                              # live, next 72 hours
fc = get_forecast(mode="replay", issue_time="2025-12-20 08:00")  # offline demo from history
```
Columns: `time, horizon, pm25, pm25_low, pm25_high, cams_pm25, aqi, category, actual`.
- `pm25_low` / `pm25_high` are the 10% / 90% band.
- `actual` holds the measured value in replay mode, and is empty in live mode.
- `forecast_summary_for_llm(fc)` gives a text version you can put in the chatbot prompt.
- If live mode fails (for example, no internet), it falls back to replay automatically.
- For the live demo, use replay on a polluted winter day. It shows the forecast next to what actually happened.

`src/aqi.py` holds the US EPA PM2.5 AQI breakpoints (2024 revision). The health advisor should use the same module, so the whole app shares one definition of the categories.

## What is in each file
| File | Purpose |
|---|---|
| `src/config.py` | Location, dates, train/validation/test split, forecast horizons |
| `src/data_pipeline.py` | Downloads, cleans and merges embassy, CAMS and weather data |
| `src/features.py` | Feature engineering and the chronological split |
| `src/train.py` | Trains the gradient-boosted tree models and the quantile models |
| `src/evaluate.py` | Fair comparison with the baselines, tables and the 6 figures |
| `src/forecast.py` | Live and replay forecast API for the rest of the app |
| `src/aqi.py` | PM2.5 → AQI value and category |
| `tools/make_synthetic.py` | **Testing only.** Creates fake data in the real formats |

## Method summary (for the report)
- **Ground truth:** hourly PM2.5 from the US Embassy Bishkek monitor, an EPA-approved instrument. Only rows marked "Valid" are kept.
- **Inputs:**
  - recent embassy readings
  - the CAMS model estimate from Open-Meteo
  - ERA5 weather: temperature, wind, humidity, pressure, precipitation and cloud cover
  - calendar features: hour, day of year, weekday and heating season
- **Two models,** both scikit-learn `HistGradientBoostingRegressor` trained on log(1 + PM2.5), one row per (issue hour, horizon), with horizons from 1 to 72 h:
  - *ML causal:* uses only information known at the time the forecast is made.
  - *ML corrected:* also uses the CAMS and weather values for the target hour, so it learns a local bias correction of CAMS.
- **Chronological split:** training data ends before 2025, validation covers Jan–Jun 2025, and testing starts July 2025.
  - A 72-hour gap at each boundary keeps target hours from overlapping between sets.
  - The number of boosting rounds is chosen on the validation period, and the model is then refit on training + validation.
  - The test set is used only once, in `evaluate.py`.
- **Fair evaluation:**
  - Persistence, raw CAMS and both ML models are scored on identical rows, against the same embassy measurements.
  - Metrics: MAE, RMSE, AQI category accuracy and detection of unhealthy hours (≥ 55.5 µg/m³).
  - Results are reported for each horizon and for the heating season (Oct–Apr) separately.
- **Data limitation to state in the report:** Open-Meteo's history contains CAMS/ERA5 values *for* each hour, not the forecasts *issued* before it. As a result:
  - The back-test of the corrected model is slightly optimistic.
  - The raw-CAMS baseline has the same advantage, so the comparison between the two stays fair.
  - The causal model is not affected.
  - The embassy monitor is a single site, so it may not represent districts that heat with coal.

## Testing without internet
```bash
python -m tools.make_synthetic && python -m src.data_pipeline && python -m src.train && python -m src.evaluate
```
The pipeline was tested this way. **Never put results from synthetic data in the report or slides.** Before running on real data, delete `data/raw/*`, `data/processed/*`, `models/*` and `reports/*`.
