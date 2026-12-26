"""Future prediction: monthly time-series forecast.

Honest simple method (no black box):
- Aggregate the main measure by month.
- Fit a linear trend on month index (least squares via numpy).
- If >= 24 months of history, add month-of-year seasonal factors
  (average detrended value per calendar month). Otherwise trend only.
- Prediction interval = forecast +/- 1.96 * residual std (approx 95%).
- Backtest: train on all but last 3 months, forecast those 3, report
  MAE / MAPE so the user sees how much to trust it.

Limits: assumes past pattern continues; cannot know future price changes,
campaigns, holidays shifts, or one-time events. Short history (<6 months)
returns no forecast instead of a fake one.

The forecast measure is selectable: ANY numeric measure in the file
(Sales / Profit / Quantity first when present, then every other numeric
column), and the horizon goes up to 12 months so "next year" can be
answered as a 12-month total with a monthly breakdown, not just next
quarter. Flow measures (sales, profit, quantity, sessions...) are summed
by month; rate/level measures (percent, price, temperature, rating,
binary flags...) are averaged by month, because summing them is nonsense.

What-if: hypothetical future month values ("what if next month sales is
X?") can be appended as scenario actuals and the forecast re-runs from
there, and future driver values (marketing spend, discount, price...)
can be overridden. Both are scenario inputs, clearly labelled — they
never change the uploaded data.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.analyzer import (default_aggregation, format_number, is_audit_date, is_cohort_date,
                          is_money_rate_column,
                          measure_kind, period_coverage,
                          monthly_measure_series, pick_measure, profile, _entity_col)

MAX_HORIZON = 12

# Backtest MAPE above this = the model missed by more than the actual
# value itself. Showing such a forecast (e.g. epidemic new_cases at
# MAPE 504%, flat-lined far above the latest level) would mislead
# planning, so the forecast is REFUSED with the MAPE stated instead.
MAX_TRUSTED_MAPE_PCT = 100.0

# Canonical forecast measures, in selector order. Generic name hints so
# any file works: revenue/turnover counts as Sales, earnings as Profit,
# units/volume as Quantity. Percent/rate/margin/price/cost columns are
# excluded — summing a percent or a unit price over a year is nonsense.
_FORECAST_MEASURE_GROUPS = [
    ("sales", ["sales", "revenue", "turnover", "income", "amount"],
     ["discount", "tax", "refund", "percent", "pct", "rate", "margin"]),
    ("profit", ["profit", "earnings"],
     ["margin", "percent", "pct", "rate", "ratio"]),
    ("quantity", ["quantity", "qty", "units", "volume"],
     ["price", "cost", "percent", "pct", "rate"]),
]


def forecast_measures(df: pd.DataFrame) -> list[str]:
    """Every selectable forecast measure in this file, generic.

    Sales-like, Profit-like and Quantity-like columns first (real column
    names, derived ones included), then EVERY other numeric measure in
    the file — sessions, temperature, discount %, salary, SLA flag,
    whatever the dataset has. The user can forecast any of them; the
    monthly aggregation (sum vs mean) adapts per measure.
    """
    prof = profile(df)
    chosen: list[str] = []
    # Headline measure first: stocks forecast Close (not Volume, which
    # the quantity hints would otherwise put first), epidemic files
    # forecast new_cases, weather temperature, sales files Sales.
    headline = pick_measure(df, prof)
    if headline:
        chosen.append(headline)
    for _kind, hints, excludes in _FORECAST_MEASURE_GROUPS:
        for hint in hints:
            match = next(
                (c for c in prof.numeric_cols
                 if c not in chosen and hint in c.lower()
                 and not any(x in c.lower() for x in excludes)),
                None)
            if match:
                chosen.append(match)
                break
    for col in prof.numeric_cols:
        if col not in chosen:
            chosen.append(col)
    return chosen


# Level/rate measures are AVERAGED by month, never summed: a monthly
# "total discount percent" or "total temperature" means nothing.
_MEAN_HINTS = ("percent", "pct", "%", "rate", "ratio", "margin",
               "discount", "price", "temperature", "temp", "rating",
               "score", "average", "avg", "per ", "per_", "age",
               "weight", "height", "duration", "index", "marks", "salary",
               "wage", "attendance", "satisfaction")


def measure_aggregation(df: pd.DataFrame, measure: str | None) -> str:
    """sum | mean | last | max | min — kind-correct, never summed levels.

    Cumulative cases/balance and stock close forecast their latest
    level; temperature/rating/percent forecast their average; only
    flows (sales, new cases, volume) forecast a summed total.
    """
    if not measure or measure not in df.columns:
        return "sum"
    return default_aggregation(df, measure)


def measure_bounds(df: pd.DataFrame, measure: str | None,
                   history_values=None) -> tuple:
    """Sensible (lower, upper) clip bounds for predictions, or None.

    Non-negative history never predicts negative; percent-like history
    within 0-100 never predicts above 100; binary rates stay in 0-1.
    A measure that has gone negative (e.g. profit) is left unclipped.
    """
    if history_values is not None and len(history_values):
        values = np.asarray(history_values, dtype=float)
    elif measure and measure in df.columns:
        values = pd.to_numeric(df[measure], errors="coerce").dropna() \
            .to_numpy(dtype=float)
    else:
        return (None, None)
    if not len(values):
        return (None, None)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return (None, None)
    values = finite
    lower = 0.0 if float(np.min(values)) >= 0 else None
    upper = None
    name = str(measure or "").lower()
    vmax = float(np.max(values))
    if set(np.unique(values)) <= {0.0, 1.0}:
        upper = 1.0
    elif not is_money_rate_column(measure or "") and any(
            h in name for h in ("percent", "percentage", "pct", "%",
                                "margin", "discount", "rate", "ratio",
                                "humidity", "occupancy", "cloud",
                                "utilization", "efficiency", "retention",
                                "conversion", "attendance")):
        # Stored scale decides the cap: 0-1 fractions cap at 1,
        # percent points cap at 100. Capping a fraction at 100
        # predicted conversion_rate 1.12 = 112%.
        upper = 1.0 if vmax <= 1 else 100.0 if vmax <= 100 else None
    elif any(h in name for h in ("gpa", "cgpa")) and vmax <= 10:
        upper = 4.0 if vmax <= 4 else 10.0
    elif any(h in name for h in ("rating", "satisfaction")) and vmax <= 5:
        upper = 5.0
    return (lower, upper)


def round_forecast_values(values) -> np.ndarray:
    """Whole units for money/counts; decimals kept for small measures
    (a 0.93 rate rounded to 1 would be a lie)."""
    arr = np.asarray(values, dtype=float)
    scale = float(np.nanmax(np.abs(arr))) if len(arr) else 0.0
    decimals = 3 if scale < 10 else 2 if scale < 100 else 0
    return np.round(arr, decimals)


def clamp_horizon(horizon) -> int:
    """Horizon is always 1..12 months (12 = next year)."""
    try:
        return max(1, min(MAX_HORIZON, int(horizon)))
    except (TypeError, ValueError):
        return 3


def parse_forecast_horizon(text: str, default: int = 3) -> int:
    """Months asked for in a question/goal, capped at 12.

    "next year" / "agle saal" -> 12, "next 12 months" -> 12,
    "next 6 months" -> 6, "next month" -> 1, otherwise `default`.
    """
    q = f" {str(text).lower()} "
    m = re.search(r"\b(?:next|agle|agla|coming|upcoming)\s+(\d+)\s*"
                  r"(?:months?|mahine|mahina)\b", q)
    if m:
        return clamp_horizon(int(m.group(1)))
    m = re.search(r"\b(?:next|agle|agla|coming|upcoming)\s+(\d+)\s*"
                  r"(?:years?|saal|varsh)\b", q)
    if m:
        return clamp_horizon(int(m.group(1)) * 12)
    if re.search(r"\b(?:next|coming|upcoming)\s+year\b", q) or \
            re.search(r"\bagle\s+(?:saal|varsh)\b", q) or \
            re.search(r"\bnext\s+12\b", q):
        return 12
    if re.search(r"\b(?:next|coming|upcoming)\s+month\b", q) or \
            re.search(r"\bagla\s+(?:mahina|mahine)\b", q):
        return 1
    m = re.search(r"\b(\d+)\s*(?:months?|mahine)\b[^?]*"
                  r"\b(?:forecast|predict|prediction)\b", q) or \
        re.search(r"\b(?:forecast|predict|prediction)\b[^?]*"
                  r"\b(\d+)\s*(?:months?|mahine)\b", q)
    if m:
        return clamp_horizon(int(m.group(1)))
    return clamp_horizon(default)


def requested_forecast_months(text: str) -> int | None:
    """Raw horizon asked for, BEFORE the 12-month cap (None if unstated).

    Lets callers warn instead of silently clamping "next 24 months"
    or "next 5 years" down to 12.
    """
    q = f" {str(text).lower()} "
    m = re.search(r"\b(?:next|agle|agla|coming|upcoming)\s+(\d+)\s*"
                  r"(?:months?|mahine|mahina)\b", q)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(?:next|agle|agla|coming|upcoming)\s+(\d+)\s*"
                  r"(?:years?|saal|varsh)\b", q)
    if m:
        return int(m.group(1)) * 12
    m = re.search(r"\b(\d+)\s*(?:months?|mahine)\b[^?]*"
                  r"\b(?:forecast|predict|prediction)\b", q) or \
        re.search(r"\b(?:forecast|predict|prediction)\b[^?]*"
                  r"\b(\d+)\s*(?:months?|mahine)\b", q)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d+)\s*(?:years?|saal)\b[^?]*"
                  r"\b(?:forecast|predict|prediction)\b", q)
    if m:
        return int(m.group(1)) * 12
    return None


def is_forecast_question(text: str) -> bool:
    """True for predict/forecast/next-month/next-year style asks."""
    q = str(text).lower()
    return bool(re.search(
        r"\b(predict|prediction|forecast|future)\b"
        r"|\b(?:next|coming|upcoming)\s+(?:\d+\s*)?(?:months?|years?)\b"
        r"|\bagle\s+(?:\d+\s*)?(?:mahine|mahina|saal|varsh)\b"
        r"|\bagla\s+(?:mahina|saal)\b", q))


def forecast_totals(table: pd.DataFrame | None, horizon: int,
                    aggregation: str = "sum") -> dict:
    """Period figure from the monthly forecast.

    Sum measures: the period total (e.g. next-year sales). Mean
    measures: the period average (e.g. average discount % next year) —
    summing percents would be nonsense. `total_*` keys carry the period
    figure either way; `aggregation` says how to label it.
    """
    horizon = clamp_horizon(horizon)
    label = ("next 12 months (next year)" if horizon == 12
             else f"next {horizon} month(s)")
    base = {"horizon": horizon, "period_label": label,
            "aggregation": aggregation,
            "period_word": {"sum":"total","last":"end-of-period level","max":"highest predicted month","min":"lowest predicted month"}.get(aggregation, "average"),
            "period_description": ("period total" if aggregation == "sum"
                                   else "average of monthly values")}
    if table is None or getattr(table, "empty", True):
        return {**base, "total_predicted": None, "total_lower": None,
                "total_upper": None, "average_predicted": None}
    # Canonical period semantics: sum=total, mean=average monthly,
    # last=end-of-period level, max/min=extreme predicted month.
    def _period(col):
        vals = table[col].astype(float)
        if aggregation == "sum": return float(vals.sum())
        if aggregation == "last": return float(vals.iloc[-1])
        if aggregation == "max": return float(vals.max())
        if aggregation == "min": return float(vals.min())
        return float(vals.mean())
    word = {"sum": "total", "mean": "average", "last": "end-of-period level",
            "max": "highest predicted month", "min": "lowest predicted month"}.get(aggregation, "average")
    return {**base, "period_word": word,
            "period_value": _period("predicted"),
            "period_lower": _period("lower"), "period_upper": _period("upper"),
            "total_predicted": _period("predicted"),
            "total_lower": _period("lower"),
            "total_upper": _period("upper"),
            "average_predicted": float(table["predicted"].mean())}


def partial_month_scale(df: pd.DataFrame) -> dict:
    """{period_str: full-month run-rate factor} for partial edge months.

    A flow month covered only to the 23rd sums ~74% of a full month;
    feeding that raw sum to a forecast fakes a crash. Scaling by
    days_in_month/days_covered is the uniform-daily-rate estimate.
    Only material partials (>5% missing, per period_coverage) scale.
    """
    cov = period_coverage(df)
    factors = {}
    for edge in (cov.get("first"), cov.get("last")):
        if edge and edge.get("partial") and edge.get("days_covered"):
            factors[edge["period"]] = (edge["days_in_month"]
                                       / edge["days_covered"])
    return factors


def monthly_series(df: pd.DataFrame, measure: str | None = None,
                   aggregation: str | None = None) -> pd.DataFrame:
    """Consecutive monthly values, kind-correct aggregation.

    Delegates to analyzer.monthly_measure_series: flows summed,
    levels averaged, cumulative latest-per-entity summed, close
    latest-per-symbol averaged. Missing months explicit. Partial
    first/last months of a SUM measure are scaled to a full-month
    run-rate (see partial_month_scale; note in ``out.attrs``) so a
    month-to-date total does not fake a drop; mean/last/max/min
    measures are already comparable and are never scaled.
    """
    prof = profile(df)
    if not prof.date_cols or is_cohort_date(prof.date_cols[0]):
        return pd.DataFrame()
    measure = measure if measure in prof.numeric_cols \
        else pick_measure(df, prof)
    if not measure:
        return pd.DataFrame()
    agg = aggregation or measure_aggregation(df, measure)
    series = monthly_measure_series(df, measure, freq="ME",
                                    aggregation=aggregation)
    if series.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"month": pd.to_datetime(series.index),
                        "value": series.values.astype(float)})
    _partials = set(period_coverage(df).get("partial_periods") or [])
    out["partial"] = out["month"].dt.strftime("%Y-%m").isin(_partials)
    out = out.sort_values("month").reset_index(drop=True)
    if agg == "sum":
        factors = partial_month_scale(df)
        notes = []
        for period, factor in factors.items():
            mask = out["month"].dt.strftime("%Y-%m") == period
            if mask.any() and len(out) > 1:
                out.loc[mask, "value"] = out.loc[mask, "value"] * factor
                notes.append(
                    f"{period} is a partial month in the data; its "
                    f"summed {measure} was scaled x{factor:.2f} to a "
                    "full-month run-rate for forecasting (uniform "
                    "daily rate assumed), so month-to-date does not "
                    "fake a drop.")
        if notes:
            out.attrs["partial_note"] = " ".join(notes)
    return out


def _augment_with_hypothetical(df: pd.DataFrame, measure: str,
                               hypothetical) -> tuple:
    """Append what-if future month values as scenario actuals.

    `hypothetical`: {month: value}, [(month, value), ...], a list of
    row dicts with the file's date+measure columns (new data rows), or
    a DataFrame of new rows. Months must be consecutive starting the
    month after the last actual month — a gap would silently become a
    zero month. Returns (augmented_df, hypothetical_table, error).
    """
    if hypothetical is None:
        return df, pd.DataFrame(), None
    prof = profile(df)
    if not prof.date_cols or not measure:
        return df, pd.DataFrame(), "What-if needs a date column and a measure."
    date_col = prof.date_cols[0]
    hist = monthly_series(df, measure)
    if hist.empty:
        return df, pd.DataFrame(), "No history to extend with what-if data."
    last_month = pd.Period(hist["month"].iloc[-1], freq="M")

    # New raw data rows (same columns as the file): aggregate by month
    # with the measure's own aggregation, like real uploaded rows.
    if isinstance(hypothetical, pd.DataFrame) or (
            isinstance(hypothetical, list) and hypothetical
            and isinstance(hypothetical[0], dict)
            and date_col in hypothetical[0]):
        rows = hypothetical if isinstance(hypothetical, pd.DataFrame) \
            else pd.DataFrame(hypothetical)
        if date_col not in rows.columns or measure not in rows.columns:
            return df, pd.DataFrame(), (
                f"What-if rows need '{date_col}' and '{measure}' columns.")
        rows = rows.copy()
        rows[date_col] = pd.to_datetime(rows[date_col], errors="coerce")
        rows = rows.dropna(subset=[date_col])
        if rows.empty:
            return df, pd.DataFrame(), "What-if rows have no valid dates."
        # Hypothetical months are full months: stamp future rows at
        # month-end so partial-month scaling does not inflate them.
        _future = pd.PeriodIndex(rows[date_col], freq="M") > last_month
        rows.loc[_future, date_col] = (
            rows.loc[_future, date_col] + pd.offsets.MonthEnd(0))
        monthly = monthly_series(
            pd.concat([df, rows], ignore_index=True), measure)
        added = monthly[pd.PeriodIndex(monthly["month"], freq="M")
                        > last_month]
        if added.empty:
            return df, pd.DataFrame(), (
                "What-if rows must be dated after the last actual month "
                f"({last_month}).")
        expected = [last_month + i + 1 for i in range(len(added))]
        if list(pd.PeriodIndex(added["month"], freq="M")) != expected:
            return df, pd.DataFrame(), (
                "What-if months must be consecutive starting "
                f"{last_month + 1}; gaps would become fake zero months.")
        table = pd.DataFrame({
            "month": pd.PeriodIndex(added["month"], freq="M").astype(str),
            "value": added["value"].values})
        return pd.concat([df, rows], ignore_index=True), table, None

    items = (list(hypothetical.items()) if isinstance(hypothetical, dict)
             else list(hypothetical))
    if not items:
        return df, pd.DataFrame(), None
    parsed = []
    for month, value in items:
        try:
            period = pd.Period(pd.Timestamp(month), freq="M")
            parsed.append((period, float(value)))
        except (TypeError, ValueError):
            return df, pd.DataFrame(), (
                f"What-if month/value not understood: {month}={value}.")
    parsed.sort()
    expected = [last_month + i + 1 for i in range(len(parsed))]
    if [p for p, _v in parsed] != expected:
        return df, pd.DataFrame(), (
            "What-if months must be consecutive starting "
            f"{last_month + 1} (the month after your last actual "
            f"month {last_month}); got "
            + ", ".join(str(p) for p, _v in parsed) + ".")
    new_rows = pd.DataFrame({
        # Month-end stamp: a hypothetical value IS a full month, so
        # partial-month run-rate scaling must not inflate it.
        date_col: [p.to_timestamp(how="end").normalize()
                   for p, _v in parsed],
        measure: [v for _p, v in parsed]})
    table = pd.DataFrame({"month": [str(p) for p, _v in parsed],
                          "value": [v for _p, v in parsed]})
    return pd.concat([df, new_rows], ignore_index=True), table, None


def _fit_predict(values: np.ndarray, months: pd.DatetimeIndex, horizon: int,
                 bounds: tuple = (None, None)):
    """Trend (+seasonal if enough history) forecast. Returns (pred, resid_std, seasonal_used)."""
    n = len(values)
    x = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    trend_fit = intercept + slope * x
    resid = values - trend_fit
    seasonal_used = n >= 24
    seasonal = np.zeros(12)
    if seasonal_used:
        tmp = pd.DataFrame({"m": months.month, "r": resid})
        seasonal = tmp.groupby("m")["r"].mean().reindex(range(1, 13)).fillna(0).to_numpy()
        resid = resid - seasonal[months.month - 1]
    future_x = np.arange(n, n + horizon, dtype=float)
    future_months = pd.date_range(months[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    # trend_data uses month-end labels; keep labels as period start for display
    pred = intercept + slope * future_x
    if seasonal_used:
        pred = pred + seasonal[future_months.month - 1]
    lower_bound, upper_bound = bounds
    if lower_bound is not None:
        pred = np.maximum(pred, lower_bound)
    if upper_bound is not None:
        pred = np.minimum(pred, upper_bound)
    return pred, float(np.std(resid)) if len(resid) > 2 else 0.0, seasonal_used, future_months


_CUMULATIVE_COUNT_TOKENS = {"cases", "deaths", "recovered", "tests",
                            "infections", "patients", "population"}


def _clip_cumulative(table, df, measure, hist):
    """Cumulative counts never forecast below their latest level.

    total_cases next month cannot be less than total_cases today;
    a model predicting that is clipped to the latest level (and the
    interval with it). Balance/inventory can fall, so they are not
    clipped.
    """
    if table is None or getattr(table, "empty", True) \
            or measure_kind(df, measure) != "cumulative":
        return table, ""
    tokens = set(str(measure).lower().replace("_", " ").split())
    if not tokens & _CUMULATIVE_COUNT_TOKENS or hist.empty:
        return table, ""
    floor = float(hist["value"].iloc[-1])
    out = table.copy()
    for col in ("predicted", "lower", "upper"):
        if col in out.columns:
            out[col] = np.maximum(
                pd.to_numeric(out[col], errors="coerce"), floor)
    if "upper" in out.columns and "predicted" in out.columns:
        out["upper"] = np.maximum(out["upper"], out["predicted"])
    return out, (f" Cumulative level: forecast is floored at the "
                 f"latest actual level ({format_number(floor)}) because a "
                 "running total cannot fall; new events per month "
                 "are the flow measure, not this total.")


_SEASONAL_HINTS = ("temperature", "temp", "humidity", "rainfall", "precipitation",
                   "aqi", "wind", "pressure", "seasonal", "demand")

def _entity_forecast_breakdown(df, measure, horizon, aggregation):
    """Per-entity latest + simple forecast when entities must not collapse.

    Stocks by symbol, epidemic by state, sensors by device: a single
    average across entities is uninterpretable, so each entity gets
    its own latest level and trend/seasonal forecast average.
    """
    prof = profile(df)
    entity = _entity_col(df, prof)
    if not entity or aggregation not in ("last", "mean") or not measure:
        return pd.DataFrame()
    values = [v for v in df[entity].dropna().unique() if str(v).strip()]
    if not (2 <= len(values) <= 8):
        return pd.DataFrame()
    rows = []
    for value in values:
        sub = df[df[entity] == value]
        hist = monthly_series(sub, measure, aggregation)
        if len(hist) < 3:
            continue
        vals = hist["value"].to_numpy(dtype=float)
        if len(vals) >= 12 and aggregation == "mean" and any(h in measure.lower() for h in _SEASONAL_HINTS):
            preds = [vals[-12 + (h % 12)] for h in range(horizon)]
            method = "same month last year"
        else:
            x = np.arange(len(vals), dtype=float)
            slope, intercept = np.polyfit(x, vals, 1)
            preds = [intercept + slope * (len(vals) + h) for h in range(horizon)]
            method = "entity trend"
        rows.append({entity: value, "latest": round(float(vals[-1]), 2),
                     "forecast_average": round(float(np.mean(preds)), 2),
                     "forecast_end_level": round(float(preds[-1]), 2),
                     "_preds": [float(p) for p in preds],
                     "method": method})
    return pd.DataFrame(rows)


def _reconcile_entity_headline(result, df, measure, horizon, aggregation):
    """Make the pooled headline reconcile to per-entity rows.

    For latest-level measures repeated per entity (stock close by
    symbol), the headline is the MEAN across entities of each
    entity's own forecast — stated explicitly, with entity names —
    so mean(forecast_end_level) == headline end-of-period level
    and mean(forecast_average) == headline average. Cumulative
    totals (summed across entities) keep their summed headline.
    """
    breakdown = _entity_forecast_breakdown(df, measure, horizon,
                                           aggregation)
    result["entity_breakdown"] = (
        breakdown.drop(columns=["_preds"], errors="ignore")
        if not breakdown.empty else breakdown)
    if breakdown.empty or aggregation != "last" \
            or measure_kind(df, measure) == "cumulative" \
            or not result.get("ok") or result.get("forecast") is None:
        if not breakdown.empty:
            ecol = breakdown.columns[0]
            result["aggregation_note"] = (
                f"Per-{ecol} forecast rows below; headline is the "
                f"overall {measure} series — see method/limits.")
        return result
    ecol = breakdown.columns[0]
    names = [str(v) for v in breakdown[ecol]]
    monthly_mean = np.mean(np.array(breakdown["_preds"].tolist()),
                           axis=0)
    table = result["forecast"].copy()
    if len(table) == len(monthly_mean):
        delta = monthly_mean - table["predicted"].astype(float).to_numpy()
        table["predicted"] = round_forecast_values(monthly_mean)
        for col in ("lower", "upper"):
            if col in table.columns:
                table[col] = round_forecast_values(
                    table[col].astype(float).to_numpy() + delta)
        result["forecast"] = table
        result.update(forecast_totals(table, horizon, aggregation))
    result["entity_col"] = ecol
    result["entity_names"] = names
    result["aggregation_note"] = (
        f"Headline = mean across {len(names)} {ecol} values "
        f"({', '.join(names)}) of each {ecol}'s own latest-{measure} "
        f"forecast — prices/levels of different {ecol}s are averaged, "
        f"never added. It reconciles to the per-{ecol} rows below: "
        f"mean of forecast_end_level = headline end-of-period level; "
        f"mean of forecast_average = headline average.")
    result["limits"] = ((result.get("limits") or "")
                        + " " + result["aggregation_note"]).strip()
    return result


def forecast(df: pd.DataFrame, horizon: int = 3, measure: str | None = None,
             hypothetical=None, driver_overrides: dict | None = None) -> dict:
    """Forecast next `horizon` (1-12) months of ANY numeric `measure`.

    What-if inputs (scenario only, uploaded data unchanged):
    - `hypothetical`: future month values {month: value} / new data
      rows appended as scenario actuals; forecast starts after them.
    - `driver_overrides`: {driver column: value or [per-month values]}
      for future months (marketing spend, discount, price...). The
      model uses each driver lagged one month, so an override for
      month M affects the prediction from month M+1.

    Returns dict: ok, reason, measure, aggregation, history,
    forecast (month/predicted/lower/upper), total_predicted/lower/upper
    for the period (average for mean measures), period_label,
    hypothetical table, backtest, method, limits.
    """
    horizon = clamp_horizon(horizon)
    prof = profile(df)
    if measure not in prof.numeric_cols:
        # Stale selector/memory measure from another file: fall back to
        # this file's main measure instead of crashing or faking.
        measure = pick_measure(df, prof)
    aggregation = measure_aggregation(df, measure)
    hist = monthly_series(df, measure, aggregation)
    base = {"measure": measure, "history": hist, "horizon": horizon,
            "hypothetical": pd.DataFrame(),
            "driver_overrides": driver_overrides or {},
            **forecast_totals(None, horizon, aggregation)}
    if not prof.date_cols or not measure:
        if not prof.date_cols and measure:
            reason = (f"No date column found, so {measure} cannot be "
                      "forecast over time. Numeric measures exist; add "
                      "a date column to enable forecasting.")
        elif prof.date_cols and not measure:
            reason = ("No numeric measure found, so forecasting is not "
                      "possible on this file.")
        else:
            reason = ("No date column and no numeric measure found, so "
                      "forecasting is not possible on this file.")
        return {**base, "ok": False, "reason": reason}
    if is_audit_date(prof.date_cols[0]):
        return {**base, "ok": False,
                "reason": f"'{prof.date_cols[0]}' is an audit timestamp "
                          "(last update), not an event date — "
                          "forecasting by update month would invent "
                          "a time series. Join/load an event-dated "
                          "table such as payment or rental."}
    if is_cohort_date(prof.date_cols[0]):
        return {**base, "ok": False,
                "reason": f"'{prof.date_cols[0]}' is a cohort date "
                          "(open/joining/birth), not an event date — "
                          "forecasting a measure by cohort month "
                          "would invent a time series."}
    if len(hist) < 6:
        return {**base, "ok": False,
                "reason": f"Only {len(hist)} month(s) of history. Need at least 6 months for an honest forecast."}
    actual_hist = hist
    work_df, hypo_table, hypo_error = _augment_with_hypothetical(
        df, measure, hypothetical)
    if hypo_error:
        return {**base, "ok": False, "reason": hypo_error}
    if not hypo_table.empty:
        hist = monthly_series(work_df, measure, aggregation)
        base = {**base, "history": hist, "hypothetical": hypo_table}
    scenario_note = ""
    _partial_note = hist.attrs.get("partial_note", "")
    if _partial_note:
        scenario_note += " " + _partial_note
    if not hypo_table.empty:
        scenario_note += (
            " What-if scenario: hypothetical month(s) "
            + ", ".join(f"{r.month}={r.value:g}"
                        for r in hypo_table.itertuples())
            + " treated as actuals; forecast starts after them. "
            "Your uploaded data was not changed.")
    if driver_overrides:
        scenario_note += (
            " What-if driver override(s) requested: "
            + ", ".join(f"{k}={v}" for k, v in driver_overrides.items())
            + ".")
    values = hist["value"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return {**base, "ok": False,
                "reason": f"Forecast refused for {measure}: history "
                          "contains missing/infinite month values, so "
                          "no honest trend can be fitted. Fix or "
                          "exclude those rows first.",
                "forecast": None}
    months = pd.DatetimeIndex(hist["month"])
    # Calendar span is not history when most months are zero-filled
    # gaps (Sakila payments: May-Aug 2005, five zero months, then a
    # partial Feb 2006). Five active months cannot support a trend,
    # and a long zero gap makes backtest MAPE meaningless/100%.
    if aggregation == "sum":
        _active = int((values != 0).sum())
        _zero_run = _run = 0
        for _v in values:
            _run = _run + 1 if _v == 0 else 0
            _zero_run = max(_zero_run, _run)
        if _active < 6 or _zero_run >= 3:
            return {**base, "ok": False, "refused_gap": True,
                    "reason": (
                        f"Forecast refused for {measure}: only "
                        f"{_active} active month(s) with non-zero "
                        f"values across {len(hist)} calendar months"
                        + (f", including a {_zero_run}-month zero gap"
                           if _zero_run >= 3 else "")
                        + ". Need at least 6 active months without a "
                          "long zero gap for an honest forecast; "
                          "zero-filled missing months are not a trend."),
                    "backtest": {"mape_pct": None, "months_tested": 0},
                    "forecast": None,
                    "limits": "No forecast numbers are claimed from "
                              "sparse/gapped history." + scenario_note}
    # Seasonal level measures (weather etc.) with one full year: same
    # calendar month last year is more credible than a flat ML line.
    if (12 <= len(hist) < 24 and aggregation == "mean" and measure
            and any(h in measure.lower() for h in _SEASONAL_HINTS)
            and not hypothetical and not driver_overrides):
        vals = hist["value"].to_numpy(dtype=float)
        pred = np.array([vals[-12 + (h % 12)] for h in range(horizon)], dtype=float)
        resid_std = float(np.std(np.diff(vals))) if len(vals) > 2 else 0.0
        widths = 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1)) / 2
        bounds_s = measure_bounds(work_df, measure, vals)
        lower, upper = pred - widths, pred + widths
        if bounds_s[0] is not None:
            lower = np.maximum(lower, bounds_s[0])
        if bounds_s[1] is not None:
            upper = np.minimum(upper, bounds_s[1])
        future_months_s = pd.date_range(months[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        fc_s = pd.DataFrame({"month": future_months_s.strftime("%Y-%m"),
                             "predicted": round_forecast_values(pred),
                             "lower": round_forecast_values(lower),
                             "upper": round_forecast_values(upper),
                             "model": "Seasonal profile (same month last year)"})
        return _reconcile_entity_headline(
            {**base, "ok": True, "forecast": fc_s,
                **forecast_totals(fc_s, horizon, aggregation),
                "backtest": {"mape_pct": None, "months_tested": 0},
                "model": "Seasonal profile (same month last year)",
                "method": "Seasonal profile: each future month uses the same calendar month last year",
                "benchmark": {"model": "Seasonal naive (same month last year)", "backtest_mape_pct": None},
                "limits": "Only one year of history, so seasonality is taken from the same month last year and cannot be backtested yet; use the range, not one exact number." + scenario_note},
            work_df, measure, horizon, aggregation)
    # SINGLE named forecast everywhere: when enough history exists the
    # winner of the parallel model comparison (incl. seasonal-naive
    # benchmark) IS the forecast shown on dashboard, Q&A, bullets and
    # exports. No second trend forecast with different numbers.
    if len(hist) >= 9:
        try:
            from src.ml_models import ml_forecast_comparison
            ml = ml_forecast_comparison(
                work_df, horizon=horizon, measure=measure,
                driver_overrides=driver_overrides,
                backtest_df=df if not hypo_table.empty else None)
        except Exception:
            ml = {"ok": False}
        if ml.get("refused_mape"):
            # Do NOT fall back to a trend forecast: every model,
            # trend included, already failed the backtest.
            return {**base, "ok": False, "refused_mape": True,
                    "reason": ml.get("reason"),
                    "backtest": {"mape_pct": ml.get("best_mape_pct"),
                                 "months_tested": 3},
                    "model": ml.get("best_model"),
                    "benchmark": ml.get("benchmark") or {},
                    "comparison": ml.get("comparison"),
                    "forecast": None,
                    "limits": ml.get("limits", "") + scenario_note}
        if ml.get("ok") and ml.get("forecast") is not None \
                and ml.get("best_mape_pct") is not None:
            bench = ml.get("benchmark") or {}
            _fc_table, _cum_note = _clip_cumulative(
                ml["forecast"], work_df, measure, hist)
            return _reconcile_entity_headline(
                {**base, "ok": True, "forecast": _fc_table,
                    **forecast_totals(_fc_table, horizon, aggregation),
                    "backtest": {"mape_pct": ml["best_mape_pct"],
                                 "months_tested": 3},
                    "model": ml["best_model"],
                    "method": (f"{ml['best_model']} — tied best on "
                               "last-3-months backtest (no clear winner; "
                               "simplest tied model used)"
                               if ml.get("tied") else
                               f"{ml['best_model']} — best of parallel "
                               "model comparison on last-3-months backtest"),
                    "tied": bool(ml.get("tied")),
                    "flat_correction": ml.get("flat_correction"),
                    "benchmark": bench,
                    "comparison": ml["comparison"],
                    "limits": "Interval from the selected model's backtest "
                              "error, widening with horizon. Seasonal-naive "
                              "benchmark MAPE: "
                              + (f"{bench['backtest_mape_pct']}%"
                                 if bench.get("backtest_mape_pct") is not None
                                 else "not available (needs 15+ months)")
                              + ". "
                              "Assumes past pattern continues; price "
                              "changes/campaigns are not known. Use the "
                              "lower-upper range, not one exact number."
                              + _cum_note + scenario_note
                              + (f" {ml['flat_correction']['note']}"
                                 if ml.get("flat_correction") else "")
                              + "".join(
                                  " " + sentence.strip() + "."
                                  for sentence in
                                  (ml.get("limits") or "").split(". ")
                                  if "What-if" in sentence)},
                work_df, measure, horizon, aggregation)
    bounds = measure_bounds(work_df, measure, values)
    pred, resid_std, seasonal_used, future_months = _fit_predict(
        values, months, horizon, bounds)
    # Interval widens with horizon (uncertainty grows further out).
    widths = 1.96 * resid_std * np.sqrt(np.arange(1, horizon + 1))
    lower, upper = pred - widths, pred + widths
    if bounds[0] is not None:
        lower = np.maximum(lower, bounds[0])
    if bounds[1] is not None:
        upper = np.minimum(upper, bounds[1])
    fc = pd.DataFrame({
        "month": future_months.strftime("%Y-%m"),
        "predicted": round_forecast_values(pred),
        "lower": round_forecast_values(lower),
        "upper": round_forecast_values(upper),
        "model": "Linear trend (short history)",
    })
    # Backtest on last 3 months
    backtest = {}
    if len(hist) >= 9:
        _bt_values = actual_hist["value"].to_numpy(dtype=float)
        _bt_months = pd.DatetimeIndex(actual_hist["month"])
        train_v, test_v = _bt_values[:-3], _bt_values[-3:]
        bt_pred, _, _, _ = _fit_predict(train_v, _bt_months[:-3], 3, bounds)
        mae = float(np.mean(np.abs(test_v - bt_pred)))
        _nz = test_v != 0
        mape = (float(np.mean(np.abs((test_v[_nz] - bt_pred[_nz])
                                     / test_v[_nz])) * 100)
                if _nz.any() else float("nan"))
        backtest = {"mae": round(mae),
                    "mape_pct": (round(mape, 1) if mape == mape else None),
                    "months_tested": 3}
        if mape == mape and mape >= MAX_TRUSTED_MAPE_PCT:
            return {**base, "ok": False, "refused_mape": True,
                    "reason":
                    f"Forecast refused for {measure}: the trend model "
                    f"missed the last 3 months by MAPE {mape:.1f}% "
                    f"(>= {MAX_TRUSTED_MAPE_PCT:.0f}%), so its future "
                    "numbers cannot be trusted for planning. Use the "
                    "latest level and recent trend, and re-check when "
                    "more stable months arrive.",
                    "backtest": backtest, "forecast": None,
                    "model": "Linear trend (short history)",
                    "benchmark": {"model": "Seasonal naive (same month "
                                           "last year)",
                                  "backtest_mape_pct": None},
                    "limits": "No forecast numbers are claimed at this "
                              "backtest error." + scenario_note}
    fc, _cum_note = _clip_cumulative(fc, work_df, measure, hist)
    method = ("Linear trend + month-of-year seasonal pattern" if seasonal_used
              else "Linear trend only (need 24+ months for seasonal pattern)")
    driver_note = (" Driver overrides need 9+ months for the ML model "
                   "comparison, so they were not applied on this short "
                   "history." if driver_overrides else "")
    return _reconcile_entity_headline(
        {**base, "ok": True, "forecast": fc,
            **forecast_totals(fc, horizon, aggregation),
            "backtest": backtest, "method": method,
            "model": "Linear trend (short history)",
            "benchmark": {"model": "Seasonal naive (same month last year)",
                          "backtest_mape_pct": None},
            "limits": "Assumes past pattern continues. Price changes, campaigns or one-time events are not known to the model. Use the lower-upper range, not one exact number."
                      + _cum_note + scenario_note + driver_note},
        work_df, measure, horizon, aggregation)
