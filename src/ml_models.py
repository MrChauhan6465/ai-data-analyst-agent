"""ML + small neural-net forecasting and anomaly detection (honest version).

ALL models run in PARALLEL (ThreadPoolExecutor) and are compared on the
SAME backtest (train on all but the last 3 months, predict those 3
recursively, report MAE/RMSE/MAPE). Results come back as a leaderboard
sorted by MAPE (rank 1 = winner); the agent forecasts with the winner:
  1. Baseline trend        — linear trend (the simple model to beat)
  2. Linear Regression     — sklearn, on lag features (scaled)
  3. Ridge                 — regularized linear model (scaled)
  4. Random Forest         — sklearn RandomForestRegressor on lag features
  5. Gradient Boosting     — sklearn HistGradientBoostingRegressor
  6. XGBoost               — xgboost XGBRegressor (optional dependency:
                             xgboost-cpu in requirements.txt; if it is not
                             installed the row is marked skipped and every
                             other model still runs — honest fallback)
  7. Neural net (MLP)      — sklearn MLPRegressor, 2 hidden layers (16, 8).
                             This is a SMALL neural network demo, not large
                             deep learning. It needs scaling (pipeline) and
                             more data than tree models; with few months it
                             often loses to the baseline — the backtest table
                             shows that honestly instead of hiding it.

Features (past-only, no leakage): lag1, lag2, lag3, rolling mean of last 3,
month-of-year sin/cos, time index. Future months are predicted recursively
(each prediction becomes the next month's lag).

Driver features: if the file has numeric driver columns (marketing spend,
discount, price, competitor pressure, temperature, holiday, promo, traffic,
inventory, ... — matched by name hints, never the measure itself and never
outcome columns like profit/quantity), they are aggregated by month and
added as LAGGED features: to predict month t the model sees each driver at
month t-1 only. Same-month drivers are never used (in a real forecast next
month's marketing/discount is not known yet, so using it would be leakage
and would fake a better backtest). For future months the last observed
driver value is carried forward unchanged — an explicit assumption stated
in the result, because the agent cannot know future campaigns/prices.

The agent picks the model with the lowest backtest MAPE. With only
12 months of data the backtest is 3 points, so "best" is indicative,
not proof — that limit is stated in every result.

Degenerate flat forecasts: recursive tree models (Random Forest /
Gradient Boosting / XGBoost) often reach a fixed point — each
prediction fed back as lag1/2/3 reproduces itself, so every future
month is identical even when history varies month to month. The flat
LEVEL is often good (that is why the model won the backtest), so the
model is not penalised or replaced; instead a defined shape
correction borrows only the monthly SHAPE from a shrunk
trend + month-of-year seasonal profile estimated on the training
history, recentered to zero mean over the horizon so the model's
level and period total/average are preserved. The identical
correction is applied inside the backtest (profile/trend from the
training months only, no leakage), so the reported MAPE is the error
of the forecast actually shown. No correction when history is
(near-)constant — flat is then the honest forecast — or when the
raw forecast already varies, or when trend/seasonal evidence itself
is flat (no invented wiggle).

Anomaly: IsolationForest on numeric columns (row level).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.analyzer import (dataset_fingerprint, format_number,
                          pick_measure, pretty_label, profile)
from src.forecast import (MAX_TRUSTED_MAPE_PCT, clamp_horizon,
                          forecast_totals, measure_aggregation,
                          measure_bounds, monthly_series,
                          partial_month_scale, round_forecast_values)

MIN_MONTHS_ML = 9       # need >=9 months to backtest ML at all
MIN_MONTHS_MLP = 12     # neural net only when at least a year of months


# Numeric columns that can plausibly DRIVE the measure (inputs decided
# before/at the start of a month), matched by name hint. Outcome columns
# (profit, quantity sold, revenue...) are deliberately NOT here: they are
# results of the same month, so feeding them would leak the answer.
DRIVER_HINTS = ["marketing", "advertis", "ad_spend", "adspend", "campaign",
                "discount", "promo", "price", "competitor", "temperature",
                "temp", "holiday", "traffic", "footfall", "inventory",
                "stock", "spend", "budget"]
# Drivers aggregated by SUM per month (flows/counts); the rest by MEAN
# (rates/levels like discount %, price index, temperature).
_DRIVER_SUM_HINTS = ["spend", "budget", "holiday", "traffic", "footfall",
                     "campaign", "advertis"]
MAX_DRIVERS = 8


def detect_drivers(df: pd.DataFrame, measure: str | None) -> list[str]:
    """Numeric driver columns present in df (hints only, measure excluded)."""
    prof = profile(df)
    derived_measure = bool(measure and "(derived)" in measure.lower())
    drivers = []
    for col in prof.numeric_cols:
        if col == measure:
            continue
        # When sales was derived from price x quantity x discount,
        # those inputs are components of the target, not external
        # drivers — using them would dress up leakage as insight.
        if derived_measure and any(h in col.lower() for h in
                                   ("price", "discount", "cost")):
            continue
        name = col.lower()
        if any(hint in name for hint in DRIVER_HINTS):
            # nunique >= 2 keeps binary drivers like holiday_flag (monthly
            # holiday count still varies); constant columns are excluded.
            if df[col].notna().sum() >= 6 and df[col].nunique() >= 2:
                drivers.append(col)
    return drivers[:MAX_DRIVERS]


def monthly_drivers(df: pd.DataFrame, drivers: list[str],
                    months: pd.DatetimeIndex) -> dict[str, list[float]]:
    """Aggregate each driver by month, aligned to the measure's months.

    Returns {driver: [monthly values aligned to `months`]}. Months with no
    driver data are forward/back-filled from neighbours (never from the
    future target); a driver that cannot be aligned is dropped.
    """
    prof = profile(df)
    if not drivers or not prof.date_cols:
        return {}
    date_col = prof.date_cols[0]
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    if work.empty:
        return {}
    out: dict[str, list[float]] = {}
    month_keys = pd.PeriodIndex(months, freq="M")
    for col in drivers:
        agg = "sum" if any(h in col.lower() for h in _DRIVER_SUM_HINTS) else "mean"
        series = work.groupby(pd.Grouper(key=date_col, freq="ME"))[col].agg(agg)
        series.index = pd.PeriodIndex(series.index, freq="M")
        if agg == "sum":
            # Partial edge month: full-month run-rate, like the measure.
            for period, factor in partial_month_scale(df).items():
                key = pd.Period(period, freq="M")
                if key in series.index:
                    series.loc[key] = series.loc[key] * factor
        aligned = series.reindex(month_keys)
        aligned = aligned.ffill().bfill()
        if aligned.isna().all():
            continue
        out[col] = aligned.astype(float).tolist()
    return out


def _features(values: list[float], month_numbers: list[int], t: int,
              driver_lags: list[float] | None = None) -> list[float]:
    """Feature row for predicting values[t] from past values only.

    driver_lags = each driver's value at month t-1 (already lagged by the
    caller) — never the same month's driver.
    """
    lag1, lag2, lag3 = values[t - 1], values[t - 2], values[t - 3]
    roll3 = float(np.mean(values[t - 3:t]))
    m = month_numbers[t]
    row = [lag1, lag2, lag3, roll3,
           np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12), float(t)]
    if driver_lags:
        row.extend(driver_lags)
    return row


def _training_matrix(values, month_numbers, driver_series=None):
    """driver_series: {name: monthly values aligned to values} or None.

    Row for target month t uses driver values from month t-1 (lagged).
    """
    driver_cols = list(driver_series.values()) if driver_series else []
    X = [_features(values, month_numbers, t,
                   [col[t - 1] for col in driver_cols] or None)
         for t in range(3, len(values))]
    y = values[3:]
    return np.array(X, dtype=float), np.array(y, dtype=float)


def _make_models():
    """Fresh model instances + list of (name, reason) unavailable models."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest (ML)": RandomForestRegressor(
            n_estimators=200, max_depth=5, random_state=42),
        "Gradient Boosting (ML)": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=3, random_state=42),
        # Scale X and y: neural nets fail badly on raw lakh-scale targets.
        "Neural Net MLP (small DL demo)": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=2000,
                             early_stopping=False, random_state=42)),
            transformer=StandardScaler()),
    }
    unavailable = []
    try:
        from xgboost import XGBRegressor
        models["XGBoost (ML)"] = XGBRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=42, n_jobs=1, verbosity=0)
    except Exception:  # not installed / broken install: fallback, keep going
        unavailable.append(("XGBoost (ML)",
                            "skipped: xgboost not installed "
                            "(pip install xgboost-cpu) — other models still ran"))
    return models, unavailable


def _clip(value: float, bounds: tuple = (None, None)) -> float:
    lower, upper = bounds
    if lower is not None:
        value = max(lower, value)
    if upper is not None:
        value = min(upper, value)
    return float(value)


def _predict_recursive(model, values, month_numbers, horizon,
                       last_driver_lags=None, bounds: tuple = (None, None)):
    """Recursive forecast. Future drivers are unknown, so the last observed
    driver value is carried forward for every horizon step (stated in the
    result limits), unless what-if driver overrides supply a per-step
    lag sequence. Actual future/test-period drivers are never read."""
    vals = list(values)
    months = list(month_numbers)
    preds = []
    per_step = bool(last_driver_lags) and isinstance(
        last_driver_lags[0], (list, tuple))
    for h in range(horizon):
        t = len(vals)
        next_month = months[-1] % 12 + 1
        lags = (list(last_driver_lags[min(h, len(last_driver_lags) - 1)])
                if per_step else last_driver_lags)
        x = np.array([_features(vals, months + [next_month], t,
                                lags)], dtype=float)
        pred = _clip(float(model.predict(x)[0]), bounds)
        preds.append(pred)
        vals.append(pred)
        months.append(next_month)
    return preds


def _trend_predict(values, horizon, bounds: tuple = (None, None)):
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    future_x = np.arange(len(values), len(values) + horizon, dtype=float)
    return [_clip(float(v), bounds)
            for v in intercept + slope * future_x]


# --- Degenerate flat-forecast shape correction -----------------------
# Thresholds are relative so every data kind works the same way
# (sales in crores, temperature, a 0-1 rate, negative profit):
# history must genuinely vary (std >= 2% of mean |value|) while the
# forecast is (near-)identical month to month (std <= 0.1% of scale
# AND <= 5% of the historical std; segment steps <= 0.05% of scale).
# Deliberately tight: a gently sloping trend forecast is a real,
# varying forecast and must not be reshaped — only the identical-
# value fixed-point collapse is corrected. A truly constant series
# therefore never triggers either.
_FLAT_HISTORY_CV_MIN = 0.02
_FLAT_PRED_CV_MAX = 0.001
_FLAT_PRED_STD_RATIO_MAX = 0.05
_FLAT_STEP_CV_MAX = 0.0005
# One observation per calendar month cannot separate seasonality from
# noise, so a single-year profile is shrunk halfway to flat. With
# 2+ years an empirical-Bayes weight (profile variance vs within-
# month variance) is used, capped so the shape never fully replaces
# the winning model's own level.
_SINGLE_YEAR_SEASONAL_SHRINK = 0.5
_MAX_SEASONAL_SHRINK = 0.9


def _flat_shape_correction(preds, values, month_numbers,
                           bounds: tuple = (None, None)):
    """Borrow monthly shape when a forecast degenerates to flat.

    `preds` is one model's raw forecast, `values`/`month_numbers` the
    history it was trained on (training months only in a backtest).
    Returns (corrected_preds, info|None). The correction is the
    zero-mean deviation of a trend + shrunk month-of-year profile
    over each degenerate flat segment, so sum/mean of the forecast
    is unchanged (before bounds clipping, which always wins) and
    months the model already varies are untouched. info is None
    when no correction was needed or no shape evidence exists.
    """
    preds = np.asarray(preds, dtype=float)
    values = np.asarray(values, dtype=float)
    horizon = len(preds)
    if horizon < 2 or len(values) < 6:
        return [float(p) for p in preds], None
    scale = float(np.mean(np.abs(values)))
    hist_std = float(np.std(values))
    if scale <= 0 or hist_std <= 0:
        return [float(p) for p in preds], None
    if hist_std / scale < _FLAT_HISTORY_CV_MIN:
        return [float(p) for p in preds], None
    # Degenerate segments: either the whole horizon barely moves, or
    # a run of consecutive months is (near-)identical (a tree fixed
    # point that later months escape when month features cross a
    # split). Only those segments borrow shape; months the model
    # already varies are left exactly as predicted.
    pred_std = float(np.std(preds))
    if pred_std / scale <= _FLAT_PRED_CV_MAX \
            and pred_std <= _FLAT_PRED_STD_RATIO_MAX * hist_std:
        segments = [(0, horizon)]
    else:
        segments = []
        start = 0
        for i in range(1, horizon + 1):
            if i == horizon or abs(preds[i] - preds[i - 1]) \
                    > _FLAT_STEP_CV_MAX * scale:
                if i - start >= 2:
                    segments.append((start, i))
                start = i
        if not segments:
            return [float(p) for p in preds], None

    n = len(values)
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    # Cap the trend shape at one historical std per month so a steep
    # or outlier-driven slope cannot invent an explosive shape.
    slope = float(np.clip(slope, -hist_std, hist_std))
    resid = values - (intercept + slope * x)
    future_months = [(int(month_numbers[-1]) + h) % 12 + 1
                     for h in range(horizon)]
    seasonal = np.zeros(horizon)
    seasonal_alpha = 0.0
    if n >= 12:
        profile = np.zeros(12)
        for m in range(1, 13):
            month_resid = resid[np.asarray(month_numbers) == m]
            profile[m - 1] = float(np.mean(month_resid)) \
                if len(month_resid) else 0.0
        profile = profile - float(np.mean(profile))
        if n >= 24:
            within = resid - profile[np.asarray(month_numbers) - 1] \
                - float(np.mean(resid))
            profile_var = float(np.var(profile))
            within_var = float(np.var(within))
            obs_per_month = n / 12.0
            seasonal_alpha = (profile_var
                              / (profile_var + within_var / obs_per_month)
                              if profile_var > 0 else 0.0)
            seasonal_alpha = float(min(seasonal_alpha,
                                       _MAX_SEASONAL_SHRINK))
        else:
            seasonal_alpha = _SINGLE_YEAR_SEASONAL_SHRINK
        seasonal = seasonal_alpha * profile[np.asarray(future_months) - 1]
    steps = np.arange(horizon, dtype=float)
    raw_shape = slope * steps + seasonal
    corrected = preds.copy()
    corrected_segments = []
    for seg_start, seg_end in segments:
        shape = raw_shape[seg_start:seg_end]
        shape = shape - float(np.mean(shape))  # preserve segment total
        # Never let borrowed shape exceed the variation history
        # itself shows; then recenter again after capping.
        shape = np.clip(shape, -1.5 * hist_std, 1.5 * hist_std)
        shape = shape - float(np.mean(shape))
        if float(np.std(shape)) <= 0.01 * hist_std:
            # Trend and seasonal profile are themselves flat for
            # these months: flat is the evidence-based answer.
            continue
        corrected[seg_start:seg_end] = \
            preds[seg_start:seg_end] + shape
        corrected_segments.append((seg_start, seg_end))
    if not corrected_segments:
        return [float(p) for p in preds], None
    corrected = [_clip(float(p), bounds) for p in corrected]
    flat_months = sum(end - start for start, end in corrected_segments)
    info = {
        "raw_range": float(max(
            np.max(preds[s:e]) - np.min(preds[s:e])
            for s, e in corrected_segments)),
        "corrected_range": float(max(corrected) - min(corrected)),
        "flat_months": flat_months,
        "history_cv_pct": round(100.0 * hist_std / scale, 1),
        "seasonal_alpha": round(seasonal_alpha, 2),
        "seasonal_used": bool(n >= 12 and seasonal_alpha > 0),
        "trend_per_month": float(slope),
        "note": (
            "Flat-forecast correction: the winning model's raw "
            f"recursive forecast was (near-)identical for "
            f"{flat_months} consecutive month(s) although history "
            f"varies (CV {100.0 * hist_std / scale:.1f}%) "
            "— a known fixed-point collapse when tree predictions "
            "feed back as lags. Monthly shape was blended from the "
            + (f"shrunk month-of-year profile (weight "
               f"{seasonal_alpha:.2f}) plus trend"
               if n >= 12 else "trend (under 12 months, so no "
               "seasonal profile is claimed)")
            + ", recentered so the model's level and period "
            "total/average are unchanged; the same correction was "
            "applied in the backtest, so the reported MAPE covers "
            "the forecast shown."),
    }
    return corrected, info


def _metrics(actual, predicted):
    actual, predicted = np.array(actual, float), np.array(predicted, float)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mape = float(np.mean(np.abs((actual - predicted) /
                                 np.where(actual == 0, np.nan, actual))) * 100)
    # No false precision: money errors to whole units, MAPE to 0.1
    # point; small measures (rates) keep decimals or RMSE becomes 0/1.
    decimals = 3 if max(mae, rmse) < 10 else 2 if max(mae, rmse) < 100 else 0
    return round(mae, decimals), round(rmse, decimals), round(mape, 1)


SEASONAL_NAIVE = "Seasonal naive (same month last year)"


def seasonal_naive_predict(values, horizon, bounds: tuple = (None, None)):
    """Benchmark: next January = last January, etc. Needs 12+ months."""
    values = list(values)
    if len(values) < 12:
        return None
    return [_clip(float(values[-12 + (h % 12)]), bounds)
            for h in range(horizon)]


_COMPARISON_CACHE: dict = {}


_ML_CACHE: dict = {}


def ml_forecast_comparison(df: pd.DataFrame, horizon: int = 3,
                           measure: str | None = None,
                           driver_overrides: dict | None = None,
                           backtest_df: pd.DataFrame | None = None) -> dict:
    """Cached wrapper (plain calls only; what-if/backtest bypass)."""
    if driver_overrides is None and backtest_df is None:
        key = (dataset_fingerprint(df), horizon, measure)
        if key[0] is not None and key in _ML_CACHE:
            return _ML_CACHE[key]
        result = _ml_forecast_comparison_uncached(df, horizon, measure)
        if key[0] is not None:
            if len(_ML_CACHE) > 8:
                _ML_CACHE.clear()
            _ML_CACHE[key] = result
        return result
    return _ml_forecast_comparison_uncached(
        df, horizon, measure, driver_overrides, backtest_df)


def _ml_forecast_comparison_uncached(
        df: pd.DataFrame, horizon: int = 3,
        measure: str | None = None,
        driver_overrides: dict | None = None,
        backtest_df: pd.DataFrame | None = None) -> dict:
    """Backtest baseline vs ML vs neural net; forecast with the winner.

    Any numeric measure, horizon 1-12. `driver_overrides` is the
    what-if input: {driver column: value for every future month, or
    [value per future month]}. Drivers enter lagged one month (as
    trained), so an override for month M affects month M+1 onward.
    Overrides for columns that are not detected drivers are reported
    as ignored, never silently applied.
    """
    horizon = clamp_horizon(horizon)
    prof = profile(df)
    if measure not in prof.numeric_cols:
        measure = pick_measure(df, prof)
    aggregation = measure_aggregation(df, measure)
    hist = monthly_series(df, measure, aggregation)
    base = {"measure": measure, "history": hist, "horizon": horizon,
            "driver_overrides": driver_overrides or {},
            **forecast_totals(None, horizon, aggregation)}
    if not prof.date_cols or not measure:
        reason = ("No date column found, so ML forecasting over time is "
                  "not possible; numeric measures exist." if measure else
                  "No numeric measure found, so ML forecasting is not possible.")
        return {**base, "ok": False, "reason": reason}
    if len(hist) < MIN_MONTHS_ML:
        return {**base, "ok": False,
                "reason": f"Only {len(hist)} month(s) of history. ML comparison needs at least "
                          f"{MIN_MONTHS_ML} months (train + 3-month backtest). "
                          "Use the simple trend forecast or collect more months."}
    try:
        models, unavailable = _make_models()
    except ImportError:
        return {**base, "ok": False,
                "reason": "scikit-learn is not installed. Run: pip install -r requirements.txt"}

    values = hist["value"].to_numpy(dtype=float)
    month_numbers = pd.DatetimeIndex(hist["month"]).month.tolist()
    # What-if scenario months are future inputs, not history: model
    # selection/backtest must use actual history only, while the
    # winner refits on all values incl. scenario for the forecast.
    bt_hist = (monthly_series(backtest_df, measure, aggregation)
               if backtest_df is not None else hist)
    bt_values = bt_hist["value"].to_numpy(dtype=float)
    bt_month_numbers = pd.DatetimeIndex(bt_hist["month"]).month.tolist()
    train_values, test_values = bt_values[:-3], bt_values[-3:]
    train_months = bt_month_numbers[:-3]
    # Driver features (lagged one month, no leakage). Backtest training
    # rows only ever see drivers from inside the training period; the
    # recursive backtest carries the last TRAIN driver forward instead of
    # reading actual test-period drivers.
    drivers = detect_drivers(df, measure)
    driver_series = monthly_drivers(df, drivers,
                                    pd.DatetimeIndex(hist["month"]))
    bt_driver_series = (monthly_drivers(
        backtest_df, drivers, pd.DatetimeIndex(bt_hist["month"]))
        if backtest_df is not None else driver_series)
    drivers_used = list(driver_series.keys())
    train_drivers = {k: v[:-3] for k, v in bt_driver_series.items()}
    last_train_driver_lags = [v[-1] for v in train_drivers.values()] or None
    last_driver_lags = [v[-1] for v in driver_series.values()] or None
    bounds = measure_bounds(df, measure, values)
    # What-if driver overrides -> per-step lag sequence. Step h (future
    # month h+1) sees driver values from month h: the last actual month
    # for h=0, then the override for future months 1..h.
    overrides = driver_overrides or {}
    applied_overrides = {k: v for k, v in overrides.items()
                         if k in drivers_used}
    ignored_overrides = [k for k in overrides if k not in drivers_used]
    future_driver_lags = last_driver_lags
    if applied_overrides and drivers_used:
        def _override_at(col, step):
            raw = applied_overrides.get(col)
            if raw is None:
                return driver_series[col][-1]
            if isinstance(raw, (list, tuple)):
                return float(raw[min(step, len(raw) - 1)]) if raw \
                    else driver_series[col][-1]
            return float(raw)
        future_driver_lags = [
            [driver_series[col][-1] if h == 0
             else _override_at(col, h - 1) for col in drivers_used]
            for h in range(horizon)]
    X_train, y_train = _training_matrix(train_values.tolist(), train_months,
                                        train_drivers or None)
    _cache_key = (measure, horizon, tuple(u[0] for u in unavailable),
                  tuple(np.round(values, 2)), tuple(np.round(bt_values, 2)),
                  tuple(drivers_used),
                  tuple(tuple(np.round(v, 4)) for v in driver_series.values()),
                  tuple(sorted((k, str(v)) for k, v in overrides.items())))
    if _cache_key in _COMPARISON_CACHE:
        return _COMPARISON_CACHE[_cache_key]

    def run_one(item):
        """Fit + backtest one model. Runs in a worker thread."""
        name, model = item
        if name == SEASONAL_NAIVE:
            bt = seasonal_naive_predict(
                list(bt_values[:-3]) if len(bt_values) >= 15 else [], 3, bounds)
            if bt is None:
                return {"model": name, "backtest_mae": None,
                        "backtest_rmse": None, "backtest_mape_pct": None,
                        "note": "benchmark needs 15+ months to backtest "
                                "(12 for seasonality + 3 test)"}
            mae, rmse, mape = _metrics(test_values, bt)
            return {"model": name, "backtest_mae": mae,
                    "backtest_rmse": rmse, "backtest_mape_pct": mape,
                    "note": "benchmark: same month last year — a model "
                            "that cannot beat this adds no value"}
        if model is None:  # baseline trend, no fitting on lag features
            bt, flat_info = _flat_shape_correction(
                _trend_predict(train_values, 3, bounds),
                train_values, train_months, bounds)
            mae, rmse, mape = _metrics(test_values, bt)
            return {"model": name, "backtest_mae": mae, "backtest_rmse": rmse,
                    "backtest_mape_pct": mape,
                    "note": "simple linear trend — the model ML must beat"
                            + ("; flat forecast shape-corrected from "
                               "trend/seasonal profile (same correction "
                               "as the shown forecast)"
                               if flat_info else "")}
        if "Neural" in name and len(bt_hist) < MIN_MONTHS_MLP:
            return {"model": name, "backtest_mae": None, "backtest_rmse": None,
                    "backtest_mape_pct": None,
                    "note": f"skipped: neural net needs >= {MIN_MONTHS_MLP} months, "
                            f"data has {len(bt_hist)}"}
        try:
            model.fit(X_train, y_train)
            bt, flat_info = _flat_shape_correction(
                _predict_recursive(model, train_values.tolist(),
                                   train_months, 3,
                                   last_train_driver_lags, bounds),
                train_values, train_months, bounds)
            mae, rmse, mape = _metrics(test_values, bt)
            note = "lag1/2/3 + rolling mean + month sin/cos features"
            if drivers_used:
                note += f" + lagged drivers {drivers_used}"
            if flat_info:
                note += ("; flat recursive forecast shape-corrected "
                         "from trend/seasonal profile (same correction "
                         "as the shown forecast)")
            return {"model": name, "backtest_mae": mae, "backtest_rmse": rmse,
                    "backtest_mape_pct": mape, "note": note}
        except Exception as exc:  # honest failure, not a crash
            return {"model": name, "backtest_mae": None, "backtest_rmse": None,
                    "backtest_mape_pct": None,
                    "note": f"failed: {type(exc).__name__}"}

    # All models in parallel on the identical backtest split.
    jobs = [("Baseline trend", None), (SEASONAL_NAIVE, None)] + list(models.items())
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        rows = list(pool.map(run_one, jobs))
    for name, reason in unavailable:
        rows.append({"model": name, "backtest_mae": None, "backtest_rmse": None,
                     "backtest_mape_pct": None, "note": reason})

    # Leaderboard: scored first, lowest MAPE first; skipped last.
    # Equal MAPE = a tie, not a win: simplest model (seasonal-naive
    # benchmark, then baseline) is listed/selected first on a tie,
    # and no row is flagged winner unless it beats the runner-up.
    _simple = {SEASONAL_NAIVE: 0, "Baseline trend": 1}
    rows.sort(key=lambda r: (r["backtest_mape_pct"] is None,
                             r["backtest_mape_pct"] if r["backtest_mape_pct"] is not None else 0,
                             _simple.get(r["model"], 2)))
    _scored_mapes = [r["backtest_mape_pct"] for r in rows
                     if r["backtest_mape_pct"] is not None]
    _tied = (len(_scored_mapes) > 1
             and abs(_scored_mapes[0] - _scored_mapes[1]) < 0.05)
    for i, row in enumerate(rows, 1):
        row["rank"] = i if row["backtest_mape_pct"] is not None else None
        row["winner"] = bool(i == 1 and not _tied
                             and row["backtest_mape_pct"] is not None)
        row["tied"] = bool(_tied and row["backtest_mape_pct"] is not None
                           and abs(row["backtest_mape_pct"]
                                   - _scored_mapes[0]) < 0.05)
    rows = [{k: row[k] for k in ("rank", "model", "winner", "tied",
                                  "backtest_mae", "backtest_rmse",
                                  "backtest_mape_pct", "note")}
            for row in rows]

    comparison = pd.DataFrame(rows)
    scored = comparison.dropna(subset=["backtest_mape_pct"])
    if scored.empty:
        return {**base, "ok": False,
                "reason": "No model could be backtested on this history "
                          "(MAPE unavailable), so no winner is claimed.",
                "comparison": comparison, "best_model": None,
                "best_mape_pct": None, "forecast": None,
                "benchmark": {"model": SEASONAL_NAIVE,
                              "backtest_mape_pct": None}}
    best_row = scored.loc[scored["backtest_mape_pct"].idxmin()]
    best = str(best_row["model"])
    _bench = comparison[comparison["model"] == SEASONAL_NAIVE]
    benchmark = ({"model": SEASONAL_NAIVE,
                  "backtest_mape_pct": (None if _bench.empty or
                                        pd.isna(_bench.iloc[0]["backtest_mape_pct"])
                                        else float(_bench.iloc[0]["backtest_mape_pct"]))})
    if float(best_row["backtest_mape_pct"]) >= MAX_TRUSTED_MAPE_PCT:
        # Every model missed by more than the actual value on the
        # backtest: a forecast number here would be fiction. Refuse
        # honestly, keep the leaderboard as evidence.
        return {**base, "ok": False, "refused_mape": True,
                "reason":
                f"Forecast refused for {pretty_label(measure)}: even "
                f"the best model ({best}) missed the last 3 months by "
                f"MAPE {float(best_row['backtest_mape_pct']):.1f}% "
                f"(>= {MAX_TRUSTED_MAPE_PCT:.0f}%), so its future "
                "numbers cannot be trusted for planning. The history "
                "changed regime (e.g. a wave/peak that has passed) — "
                "use the latest level and recent trend, and re-check "
                "when more stable months arrive.",
                "comparison": comparison, "best_model": best,
                "best_mape_pct": float(best_row["backtest_mape_pct"]),
                "forecast": None, "benchmark": benchmark,
                "drivers_used": drivers_used,
                "limits": "Leaderboard shown for transparency; no "
                          "forecast numbers are claimed at this "
                          "backtest error."}

    # Refit winner on ALL data, forecast horizon. The seasonal-naive
    # benchmark stays pure (its definition is the benchmark); every
    # other winner gets the same flat-shape correction that was
    # applied to its backtest above, so MAPE and shown forecast match.
    flat_correction = None
    if best == "Baseline trend":
        preds, flat_correction = _flat_shape_correction(
            _trend_predict(values, horizon, bounds),
            values, month_numbers, bounds)
    elif best == SEASONAL_NAIVE:
        preds = seasonal_naive_predict(values, horizon, bounds)
    else:
        model = _make_models()[0][best]
        X, y = _training_matrix(values.tolist(), month_numbers,
                                driver_series or None)
        model.fit(X, y)
        preds, flat_correction = _flat_shape_correction(
            _predict_recursive(model, values.tolist(), month_numbers,
                               horizon, future_driver_lags, bounds),
            values, month_numbers, bounds)
    if flat_correction:
        # Transparency on the leaderboard too, even when only the
        # future (not the backtest window) degenerated to flat.
        _win = comparison["model"] == best
        if _win.any() and "shape-corrected" not in \
                str(comparison.loc[_win, "note"].iloc[0]):
            comparison.loc[_win, "note"] = (
                str(comparison.loc[_win, "note"].iloc[0])
                + "; flat recursive forecast shape-corrected from "
                  "trend/seasonal profile (see limits)")
    future_months = pd.date_range(pd.DatetimeIndex(hist["month"])[-1] +
                                  pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    # Interval from the winner's own backtest RMSE, widening with horizon.
    _rmse = float(best_row["backtest_rmse"] or 0)
    _widths = 1.96 * _rmse * np.sqrt(np.arange(1, horizon + 1)) / np.sqrt(3)
    _pred = np.array(preds, dtype=float)
    _lower, _upper = _pred - _widths, _pred + _widths
    if bounds[0] is not None:
        _lower = np.maximum(_lower, bounds[0])
    if bounds[1] is not None:
        _upper = np.minimum(_upper, bounds[1])
    forecast_table = pd.DataFrame({
        "month": future_months.strftime("%Y-%m"),
        "predicted": round_forecast_values(_pred),
        "lower": round_forecast_values(_lower),
        "upper": round_forecast_values(_upper),
        "model": best})
    totals = forecast_totals(forecast_table, horizon, aggregation)
    _tie_note = (" Top models tied on backtest MAPE, so there is no "
                 "clear winner; the simplest tied model is used."
                 if _tied else "")
    limits = ("Backtest is only the last 3 months, so the selected model is indicative, not proof. "
              "ML/MLP use lag features; with ~12 months they have very few training rows and "
              "can lose to the simple baseline — that is normal and shown in the table. "
              "The MLP is a small 2-hidden-layer neural net demo, not large deep learning. "
              "Forecast assumes past pattern continues."
              + (f" {flat_correction['note']}" if flat_correction else ""))
    if drivers_used:
        limits += (f" Driver features {drivers_used} are lagged one month (no same-month "
                   "leakage); future driver values are unknown, so the last observed "
                   "value is carried forward — if next month's marketing/discount/price "
                   "changes a lot, the forecast will miss that effect.")
    if applied_overrides:
        limits += (f" What-if driver override(s) applied: {applied_overrides} "
                   "(lagged one month, so the effect starts the month "
                   "after the override month).")
        if best in ("Baseline trend", SEASONAL_NAIVE):
            limits += (" Note: the winning model does not use drivers, "
                       "so the override does not change this forecast.")
    if ignored_overrides:
        limits += (f" What-if override(s) ignored (not detected driver "
                   f"columns for this measure): {ignored_overrides}.")
    driver_text = (f" Lagged driver features used: {drivers_used}."
                   if drivers_used else
                   " No driver columns (marketing/discount/price/...) found, "
                   "so models used measure lags only.")
    _period_word = totals.get("period_word", "average" if aggregation != "sum" else "total")
    result = {**base, "ok": True, "comparison": comparison, "best_model": best,
            "benchmark": benchmark, **totals,
            "best_mape_pct": float(best_row["backtest_mape_pct"]),
            "forecast": forecast_table, "limits": limits + _tie_note,
            "tied": _tied, "flat_correction": flat_correction,
            "drivers_used": drivers_used,
            "summary": (f"Ran {len(scored)} model(s) in parallel on the same 3-month backtest for {pretty_label(measure)}. "
                       + (f"Tied best (no clear winner), using simplest: {best} "
                        f"(MAPE {float(best_row['backtest_mape_pct'])}%). "
                        if _tied else
                        f"Best: {best} (MAPE {float(best_row['backtest_mape_pct'])}%). ")
                       + f"{pretty_label(measure)} {totals['period_label']} "
                       f"predicted {_period_word} "
                       f"{format_number(totals['total_predicted'])} "
                       f"(range {format_number(totals['total_lower'])}–"
                       f"{format_number(totals['total_upper'])}). "
                       f"Monthly forecast with {best} "
                       f"(single forecast used everywhere). Seasonal-naive "
                       "benchmark MAPE: "
                       + (f"{benchmark['backtest_mape_pct']}%"
                          if benchmark["backtest_mape_pct"] is not None
                          else "not available")
                       + f".{driver_text}"
                       + (" Raw recursive forecast was flat despite "
                          "varying history, so monthly shape was "
                          "blended from the shrunk trend/seasonal "
                          "profile (level/total unchanged; see limits)."
                          if flat_correction else ""))}
    _COMPARISON_CACHE[_cache_key] = result
    return result


def anomaly_detection(df: pd.DataFrame, contamination: float = 0.02,
                      top_n: int = 10) -> dict:
    """IsolationForest row-level anomaly detection on numeric columns."""
    prof = profile(df)
    # Meaningful measures only: profile already excludes IDs/postal;
    # derived columns would double-count their inputs.
    numeric = [c for c in prof.numeric_cols
               if df[c].nunique() > 3 and "(derived)" not in c.lower()]
    if not numeric or len(df) < 30:
        return {"ok": False,
                "reason": "Anomaly detection needs numeric columns and at least 30 rows."}
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {"ok": False,
                "reason": "scikit-learn is not installed. Run: pip install -r requirements.txt"}
    # Huge data: score an even 50k-row sample (stated in the summary)
    # instead of making the dashboard wait on 1M-row IsolationForest.
    _sampled = len(df) > 50_000
    work = df.iloc[::max(1, len(df) // 50_000)].head(50_000) \
        if _sampled else df
    X = work[numeric].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    scaled = StandardScaler().fit_transform(X)
    model = IsolationForest(contamination=contamination, random_state=42)
    labels = model.fit_predict(scaled)
    scores = model.decision_function(scaled)  # lower = more anomalous
    out = work.copy()
    out["anomaly_score"] = np.round(scores, 3)
    flagged = out[labels == -1].sort_values("anomaly_score")
    anomalies = flagged.head(top_n).copy()
    # Actionable: IDs first (so the row can be found in the source
    # system), then date/categories/measures, WHY it is unusual
    # (fields far from their median), and the next action.
    medians = {c: float(pd.to_numeric(work[c], errors="coerce").median())
               for c in numeric}
    iqrs = {}
    for c in numeric:
        s_ = pd.to_numeric(work[c], errors="coerce")
        iqrs[c] = float(s_.quantile(0.75) - s_.quantile(0.25)) or 1.0
    def _why(row):
        parts = []
        for c in numeric:
            try:
                z = abs(float(row[c]) - medians[c]) / iqrs[c]
            except (TypeError, ValueError):
                continue
            if z >= 3:
                parts.append(f"{c}={format_number(row[c])} "
                             f"(median {format_number(medians[c])})")
        return "; ".join(parts[:3]) or "unusual combination of values"
    anomalies["why_unusual"] = anomalies.apply(_why, axis=1)
    anomalies["suggested_action"] = (
        "Verify this ID in the source system: confirm it is a real "
        "order/amount, not a duplicate or entry error; do not delete "
        "without confirmation.")
    id_cols = [c for c in prof.id_cols if "postal" not in c.lower()
               and "zip" not in c.lower()]
    derived = [c for c in prof.numeric_cols if "(derived)" in c.lower()]
    keep = (id_cols + prof.date_cols
            + [c for c in prof.categorical_cols
               if c not in prof.id_cols and 1 < df[c].nunique() <= 50][:3]
            + derived + numeric
            + ["why_unusual", "suggested_action", "anomaly_score"])
    anomalies = anomalies[[c for c in dict.fromkeys(keep)
                           if c in anomalies.columns]]
    measure = pick_measure(df, prof)
    share_text = ""
    if measure and df[measure].sum():
        share = flagged[measure].sum() / df[measure].sum() * 100
        share_text = (f" Flagged rows hold {share:.1f}% of total "
                      f"{pretty_label(measure)} "
                      f"({format_number(flagged[measure].sum())}), so "
                      "verify them before excluding anything.")
    return {"ok": True, "columns_used": numeric, "anomaly_count": int((labels == -1).sum()),
            "total_rows": len(df), "table": anomalies,
            "summary": f"IsolationForest flagged {format_number((labels == -1).sum())} of "
                       f"{format_number(len(work))} scored rows"
                       + (f" (even sample of {format_number(len(df))} total)"
                          if _sampled else "")
                       + f" ({contamination:.0%} expected) "
                       f"as unusual using {', '.join(numeric)}.{share_text} "
                       "Table shows the most unusual rows with their IDs, "
                       "why each is unusual, and the verification action. "
                       "An anomaly is unusual, not automatically wrong."}
