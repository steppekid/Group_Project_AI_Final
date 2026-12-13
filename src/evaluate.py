"""Step 4 - fair evaluation on the held-out test period + figures for slides/report.

Fairness rules (as required by the instructor):
  * every method is scored on exactly the same (issue time, horizon) rows
  * the reference is always the embassy ground-station measurement
  * the test period starts after all training/validation data (chronological)

Methods compared
  persistence      PM2.5 in h hours = PM2.5 now
  CAMS (raw)       Open-Meteo / CAMS value for the target hour
  ML causal        our model, issue-time information only
  ML corrected     our model, issue-time information + CAMS/weather for the target hour

Run:  python -m src.evaluate      -> reports/metrics.csv, reports/metrics.md, reports/figures/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

from src import config as C
from src.aqi import CATEGORIES, category_index
from src.features import chronological_split, make_supervised
from src.train import load_meta, load_model, predict

METHODS = {"pred_persistence": "Persistence", "pred_cams": "CAMS (raw)",
           "pred_causal": "ML causal", "pred_corrected": "ML corrected"}
STYLE = {"Persistence": ("#9e9e9e", "--"), "CAMS (raw)": ("#555555", "-."),
         "ML causal": ("#6a8caf", "-"), "ML corrected": ("#1f3b57", "-")}
LABELS = {
    "cams_target": "CAMS forecast for target hour", "cams_target_minus_bias": "CAMS forecast minus recent bias",
    "cams_now": "CAMS now", "cams_mean24": "CAMS 24 h mean", "cams_bias24": "CAMS recent bias (24 h)",
    "obs_lag0": "Measured PM2.5 now", "obs_mean24": "Measured 24 h mean", "obs_mean6": "Measured 6 h mean",
    "obs_mean72": "Measured 72 h mean", "obs_same_hour_prev_day": "Measured, same hour previous day",
    "obs_max24": "Measured 24 h max", "hour_sin": "Hour of day (sin)", "hour_cos": "Hour of day (cos)",
    "doy_sin": "Day of year (sin)", "doy_cos": "Day of year (cos)", "weekday": "Weekday",
    "wind_target": "Wind forecast", "temp_target": "Temperature forecast", "rh_target": "Humidity forecast",
    "precip_target": "Precipitation forecast", "cloud_target": "Cloud forecast", "temp_mean24": "Temperature 24 h mean",
    "wind_now": "Wind now", "temp_now": "Temperature now", "horizon": "Hours ahead",
    "heating_season": "Heating season", "pressure_chg24": "Pressure change 24 h", "precip24": "Precipitation 24 h",
}
UNHEALTHY = 55.5  # µg/m³, start of "Unhealthy"

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})


def _metrics(g: pd.DataFrame) -> dict:
    out = {}
    yt = g["y_true"].to_numpy()
    cat_t = np.array([category_index(v) for v in yt])
    for col, name in METHODS.items():
        yp = g[col].to_numpy()
        err = yp - yt
        cat_p = np.array([category_index(v) for v in yp])
        bad = yt >= UNHEALTHY
        out[f"{name}|MAE"] = np.mean(np.abs(err))
        out[f"{name}|RMSE"] = np.sqrt(np.mean(err ** 2))
        out[f"{name}|Bias"] = np.mean(err)
        out[f"{name}|CatAcc"] = np.mean(cat_p == cat_t) * 100
        out[f"{name}|UnhealthyRecall"] = np.mean(yp[bad] >= UNHEALTHY) * 100 if bad.any() else np.nan
    out["n"] = len(g)
    return out


def evaluate():
    df = pd.read_csv(C.PROCESSED, parse_dates=["time"], index_col="time")
    sup = make_supervised(df)
    _, _, test = chronological_split(sup)
    meta = load_meta()
    for name in ("causal", "corrected"):
        feats = meta["models"][name]["features"]
        test[f"pred_{name}"] = predict(load_model(name), test[feats])
    # same rows for every method
    test = test.dropna(subset=["y_true", "pred_persistence", "pred_cams"])
    test = test[test.horizon.isin(C.EVAL_HORIZONS)]
    print(f"Test rows: {len(test):,}  ({test.target_time.min():%Y-%m-%d} -> {test.target_time.max():%Y-%m-%d})")

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for label, subset in [("all", test), ("heating_season", test[test.heating_season == 1])]:
        rows = [{"horizon": h, **_metrics(g)} for h, g in subset.groupby("horizon")]
        rows.append({"horizon": "all", **_metrics(subset)})
        tables[label] = pd.DataFrame(rows).set_index("horizon")
    long = pd.concat(tables, names=["period"])
    long.to_csv(C.REPORTS_DIR / "metrics.csv", float_format="%.3f")
    _write_markdown(tables, test)
    _figures(df, test, meta)
    print(f"Saved {C.REPORTS_DIR / 'metrics.md'} and figures in {C.FIGURES_DIR}")
    print((C.REPORTS_DIR / "metrics.md").read_text())


def _table(t: pd.DataFrame, metric: str) -> str:
    names = list(METHODS.values())
    lines = ["| Horizon (h) | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for h, r in t.iterrows():
        vals = [r[f"{n}|{metric}"] for n in names]
        best = np.nanargmin(vals) if metric in ("MAE", "RMSE") else np.nanargmax(vals)
        cells = [f"**{v:.1f}**" if i == best else f"{v:.1f}" for i, v in enumerate(vals)]
        lines.append(f"| {h} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_markdown(tables, test):
    t = tables["all"]
    a = t.loc["all"]
    md = [
        "# BishkekAir - test-period results",
        f"Test period: {test.target_time.min():%d %b %Y} to {test.target_time.max():%d %b %Y}, "
        f"{len(test):,} forecasts, scored against US Embassy ground-station PM2.5.",
        "Best value per row in bold. All methods are scored on identical rows.\n",
        "## MAE (µg/m³, lower is better)", _table(t, "MAE"),
        "\n## RMSE (µg/m³, lower is better)", _table(t, "RMSE"),
        "\n## AQI category accuracy (%, higher is better)", _table(t, "CatAcc"),
        "\n## Unhealthy-hour detection: share of hours ≥55.5 µg/m³ the method also flagged (%)",
        _table(t, "UnhealthyRecall"),
        "\n## Heating season only (Oct-Apr) - MAE", _table(tables["heating_season"], "MAE"),
        "\n## Headline (all horizons together)",
        *[f"- {n}: MAE {a[f'{n}|MAE']:.1f}, bias {a[f'{n}|Bias']:+.1f} µg/m³, "
          f"category accuracy {a[f'{n}|CatAcc']:.1f}%" for n in METHODS.values()],
        f"- ML corrected improves MAE over raw CAMS by "
        f"{(1 - a['ML corrected|MAE'] / a['CAMS (raw)|MAE']) * 100:.0f}% "
        f"and over persistence by {(1 - a['ML corrected|MAE'] / a['Persistence|MAE']) * 100:.0f}%.",
    ]
    (C.REPORTS_DIR / "metrics.md").write_text("\n".join(md), encoding="utf-8")


def _figures(df, test, meta):
    t = test.groupby("horizon")
    # 1. error by horizon
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, name in METHODS.items():
        mae = t.apply(lambda g: np.mean(np.abs(g[col] - g.y_true)))
        c, ls = STYLE[name]
        ax.plot(mae.index, mae.values, marker="o", color=c, linestyle=ls, label=name)
    ax.set(xlabel="Forecast horizon (hours ahead)", ylabel="MAE (µg/m³)",
           title="Forecast error vs. embassy measurements (test period)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "1_mae_by_horizon.png"); plt.close(fig)

    # 2. 24 h-ahead forecast vs actual, most polluted 30 days of the test period
    d24 = test[test.horizon == 24].set_index("target_time").sort_index()
    if len(d24):
        daily = d24.y_true.resample("D").mean()
        # most polluted 30-day window among those with >= 70% of hours present (the record has gaps)
        hours = d24.y_true.resample("D").count().reindex(daily.index, fill_value=0)
        roll_mean = daily.rolling(30, min_periods=1).mean()
        ok = hours.rolling(30, min_periods=1).sum() >= 0.7 * 30 * 24
        start = (roll_mean[ok] if ok.any() else roll_mean).idxmax() - pd.Timedelta(days=29)
        win = d24.loc[start:start + pd.Timedelta(days=30)]
        win = win.reindex(pd.date_range(win.index.min(), win.index.max(), freq="h"))  # break lines at gaps
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(win.index, win.y_true, color="black", lw=1.2, label="Embassy measured")
        ax.plot(win.index, win.pred_cams, color=STYLE["CAMS (raw)"][0], lw=1, ls="-.", label="CAMS (raw)")
        ax.plot(win.index, win.pred_corrected, color=STYLE["ML corrected"][0], lw=1.2, label="ML corrected")
        ax.axhline(UNHEALTHY, color="#b22222", lw=0.8, ls=":", label="Unhealthy threshold")
        ax.set(ylabel="PM2.5 (µg/m³)", title="24-hour-ahead forecasts vs. measurements (30 most polluted days in test)")
        ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
        ax.set_title(ax.get_title(), pad=26)
        fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "2_forecast_vs_actual_24h.png"); plt.close(fig)

    # 3. hour x weekday heat map of measured PM2.5 (heating season, whole dataset)
    obs = df["pm25_obs"].dropna()
    obs = obs[obs.index.month.isin([10, 11, 12, 1, 2, 3, 4])]
    piv = obs.groupby([obs.index.dayofweek, obs.index.hour]).mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(piv.values, aspect="auto", cmap="Greys")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.grid(False)
    ax.set_title("Average measured PM2.5 by hour and weekday, heating season (Oct-Apr)")
    fig.colorbar(im, ax=ax, label="µg/m³")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "3_heatmap_hour_weekday.png"); plt.close(fig)

    # 4. CAMS vs embassy, monthly means (shows the bias our model corrects)
    m = df[["pm25_obs", "cams_pm2_5"]].dropna().resample("MS").mean()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(m.index, m.pm25_obs, color="black", marker="o", ms=3, label="Embassy measured")
    ax.plot(m.index, m.cams_pm2_5, color="#777777", ls="-.", marker="s", ms=3, label="CAMS model estimate")
    ax.set(ylabel="Monthly mean PM2.5 (µg/m³)", title="CAMS model estimates vs. ground-station measurements, Bishkek")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "4_cams_vs_embassy_monthly.png"); plt.close(fig)

    # 5. feature importance (permutation, corrected model, 24 h horizon)
    feats = meta["models"]["corrected"]["features"]
    sample = test[test.horizon == 24].dropna(subset=["y_true"])
    sample = sample.sample(min(4000, len(sample)), random_state=C.RANDOM_STATE)
    model = load_model("corrected")
    imp = permutation_importance(model, sample[feats], np.log1p(sample.y_true), n_repeats=5,
                                 random_state=C.RANDOM_STATE, scoring="neg_mean_absolute_error")
    s = pd.Series(imp.importances_mean, index=feats).sort_values().tail(12)
    s.index = [LABELS.get(f, f) for f in s.index]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(s.index, s.values, color="#1f3b57")
    ax.set(xlabel="Increase in error when feature is shuffled", title="What drives the 24 h forecast (top 12 features)")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "5_feature_importance.png"); plt.close(fig)
    s.sort_values(ascending=False).to_csv(C.REPORTS_DIR / "feature_importance_24h.csv", header=["importance"])

    # 6. AQI category confusion matrix, corrected model, 24 h
    yt = [category_index(v) for v in sample.y_true]
    yp = [category_index(v) for v in sample.pred_corrected]
    cm = confusion_matrix(yt, yp, labels=range(len(CATEGORIES)))
    short = ["Good", "Moderate", "USG", "Unhealthy", "V. Unhealthy", "Hazardous"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Greys")
    ax.grid(False)
    ax.set_xticks(range(6), short, rotation=35, ha="right"); ax.set_yticks(range(6), short)
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set(xlabel="Predicted category", ylabel="Measured category",
           title="AQI category, ML corrected, 24 h ahead")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "6_category_confusion_24h.png"); plt.close(fig)


if __name__ == "__main__":
    evaluate()
