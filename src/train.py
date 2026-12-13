"""Step 3 - train the forecasters on chronological data.

Two models, both gradient-boosted trees (scikit-learn HistGradientBoostingRegressor):
  * causal     - uses only information available at issue time (strict, no forecast inputs)
  * corrected  - causal features + the CAMS / weather forecast for the target hour,
                 i.e. it learns to correct CAMS towards what the embassy sensor measures
The corrected model also gets 10% / 90% quantile models for the uncertainty band.

Target is log(1 + PM2.5): pollution is very skewed (summer ~10, winter peaks >200).
Number of boosting rounds is chosen on the validation period (chronological early stopping),
then the model is refit on train + validation.

Run:  python -m src.train
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from src import config as C
from src.features import chronological_split, feature_lists, make_supervised


def _model(loss="squared_error", quantile=None, max_iter=800):
    kw = dict(loss=loss, learning_rate=0.05, max_iter=max_iter, max_leaf_nodes=31,
              min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
              random_state=C.RANDOM_STATE)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def _best_iterations(X_tr, y_tr, X_va, y_va_raw):
    m = _model().fit(X_tr, np.log1p(y_tr))
    scores = [mean_absolute_error(y_va_raw, np.expm1(p)) for p in m.staged_predict(X_va)]
    best = int(np.argmin(scores)) + 1
    return max(best, 50), scores[best - 1]


def train_all():
    df = pd.read_csv(C.PROCESSED, parse_dates=["time"], index_col="time")
    sup = make_supervised(df)
    sup = sup[sup["y_true"].notna()]
    train, val, _ = chronological_split(sup)
    causal, corrected = feature_lists(sup)
    print(f"Train rows {len(train):,}  ({train.target_time.min():%Y-%m-%d} -> {train.target_time.max():%Y-%m-%d})")
    print(f"Val rows   {len(val):,}  ({val.target_time.min():%Y-%m-%d} -> {val.target_time.max():%Y-%m-%d})")

    C.MODELS_DIR.mkdir(exist_ok=True)
    full = pd.concat([train, val])
    meta = {"train_end": str(train.target_time.max()), "val_end": str(val.target_time.max()),
            "test_start": C.TEST_START, "horizons": C.HORIZONS, "models": {}}

    for name, feats in [("causal", causal), ("corrected", corrected)]:
        n_iter, val_mae = _best_iterations(train[feats], train.y_true, val[feats], val.y_true)
        print(f"[{name}] best rounds {n_iter}, validation MAE {val_mae:.2f} µg/m³")
        med = _model(max_iter=n_iter).fit(full[feats], np.log1p(full.y_true))
        joblib.dump(med, C.MODELS_DIR / f"{name}_median.joblib")
        meta["models"][name] = {"features": feats, "n_iter": n_iter, "val_mae": round(val_mae, 3)}
        if name == "corrected":
            for q in (0.1, 0.9):
                qm = _model(loss="quantile", quantile=q, max_iter=n_iter).fit(full[feats], np.log1p(full.y_true))
                joblib.dump(qm, C.MODELS_DIR / f"corrected_q{int(q * 100)}.joblib")
            print("[corrected] 10% / 90% quantile models saved")

    (C.MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Models saved to {C.MODELS_DIR}")


def load_model(name="corrected", part="median"):
    return joblib.load(C.MODELS_DIR / f"{name}_{part}.joblib")


def load_meta():
    return json.loads((C.MODELS_DIR / "meta.json").read_text())


def predict(model, X):
    return np.clip(np.expm1(model.predict(X)), 0, None)


if __name__ == "__main__":
    train_all()
