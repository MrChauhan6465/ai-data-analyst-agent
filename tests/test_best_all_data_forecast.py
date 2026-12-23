"""Degenerate flat-forecast fix, generic across data kinds.

Recursive tree models can collapse to a fixed point: identical
prediction every future month although history varies (localhost
2026-12-23: Sales Gradient Boosting Jan/Feb/Mar 2027 all 1.327Cr
while history ranged ~0.88-1.68Cr). The fix borrows only monthly
shape from a shrunk trend + month-of-year profile, recentered so
level/period total is preserved, applied identically in the
backtest so reported MAPE covers the forecast shown. Constant
history must stay flat (no invented wiggle).
"""
import os
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from src.forecast import forecast
from src.ml_models import _flat_shape_correction, ml_forecast_comparison

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _sales_csv():
    return pd.read_csv(os.path.join(DATA, "sample_sales.csv"))


def _complex_csv():
    return pd.read_csv(os.path.join(DATA, "sample_complex_sales.csv"))


def test_sales_flat_gradient_boosting_now_varies_total_preserved():
    # Date-independent: sample files are dynamic (end today), so the
    # winning model/shape changes with the calendar. The invariant:
    # forecast varies month to month, total = sum of months, and if
    # the flat correction fired its shape reflects last year's
    # Feb-high/Mar-low pattern with level preserved.
    fc = forecast(_sales_csv(), horizon=3, measure="sales")
    assert fc["ok"]
    preds = fc["forecast"]["predicted"].tolist()
    assert len(set(preds)) == 3
    assert fc["total_predicted"] == pytest.approx(sum(preds), abs=3)
    if fc.get("flat_correction"):
        assert "Flat-forecast correction" in fc["limits"]
    board = fc["comparison"]
    winner = board[board["model"] == fc["model"]].iloc[0]
    assert fc["backtest"]["mape_pct"] == winner["backtest_mape_pct"]
    # Unit-level shape: flat raw + Feb-high/Mar-low history.
    history = [120, 165, 122, 153, 82, 185, 149, 89, 129, 159, 143, 92]
    corrected, info = _flat_shape_correction(
        [132.0, 132.0, 132.0], history, list(range(1, 13)), (0.0, None))
    assert info and info["raw_range"] == 0
    assert corrected[1] > corrected[0] > corrected[2]
    assert sum(corrected) == pytest.approx(3 * 132.0)


def test_complex_sales_flat_segment_corrected_h3_and_h12():
    df = _complex_csv()
    fc = forecast(df, horizon=3, measure="sales")
    preds = fc["forecast"]["predicted"].tolist()
    assert len(set(preds)) == 3
    assert fc["total_predicted"] == pytest.approx(sum(preds), abs=3)
    fc12 = forecast(df, horizon=12, measure="sales")
    preds12 = fc12["forecast"]["predicted"].tolist()
    assert all(a != b for a, b in zip(preds12, preds12[1:]))


def test_constant_history_stays_flat_and_tie_logic_unchanged():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=18, freq="MS"),
        "sales": [1000] * 18})
    ml = ml_forecast_comparison(df, horizon=3, measure="sales")
    assert ml["forecast"]["predicted"].tolist() == [1000, 1000, 1000]
    assert ml["flat_correction"] is None
    assert ml["tied"] is True
    assert int(ml["comparison"]["winner"].sum()) == 0


def test_near_constant_and_already_varying_forecasts_untouched():
    months = list(range(1, 13)) * 2
    near_constant = [1000 + (5 if i % 2 else -5) for i in range(24)]
    corrected, info = _flat_shape_correction(
        [1000, 1000, 1000], near_constant, months, (0.0, None))
    assert corrected == [1000, 1000, 1000] and info is None
    varying_history = [100, 160, 90, 170, 95, 180,
                       105, 165, 92, 175, 98, 185] * 2
    corrected, info = _flat_shape_correction(
        [120, 150, 110], varying_history, months, (0.0, None))
    assert corrected == [120, 150, 110] and info is None


def test_shape_correction_respects_bounds_and_negative_measures():
    months = list(range(1, 13)) * 3
    # Percent-like history near the 100 cap: shape must clip, not exceed.
    pct = [98, 60, 99, 55, 97, 62, 96, 58, 95, 61, 94, 59] * 3
    corrected, info = _flat_shape_correction(
        [97, 97, 97], pct, months, (0.0, 100.0))
    assert info is not None
    assert max(corrected) <= 100.0 and min(corrected) >= 0.0
    # Bounds win over shape: capped months may sit at 100, but the
    # forecast as a whole must vary.
    assert max(corrected) - min(corrected) > 5
    # Profit that goes negative is never clipped to zero.
    profit = [-200, 300, -100, 400, -300, 350,
              -150, 320, -250, 380, -120, 340] * 2
    corrected, info = _flat_shape_correction(
        [-50, -50, -50], profit, list(range(1, 13)) * 2, (None, None))
    assert info is not None and min(corrected) < -50


def test_driver_override_still_changes_total_after_correction():
    df = _complex_csv()
    base = forecast(df, horizon=6, measure="sales")
    what = forecast(df, horizon=6, measure="sales",
                    driver_overrides={
                        "marketing_spend": float(
                            df["marketing_spend"].max() * 5)})
    assert base["ok"] and what["ok"]
    assert what["total_predicted"] != pytest.approx(
        base["total_predicted"], abs=1)
    assert "What-if driver override" in what["limits"]


def test_generic_rate_and_sessions_forecasts_vary_within_bounds():
    rng = np.random.default_rng(7)
    months = 36
    starts = pd.date_range("2023-01-01", periods=months, freq="MS")
    rows = []
    for i, month in enumerate(starts):
        for day in range(10):
            rows.append({
                "date": month + pd.Timedelta(days=day),
                "sessions": int(500 + i * 25 + rng.normal(0, 20)),
                "conversion_rate": float(np.clip(
                    3 + 1.5 * np.sin(i / 12 * 2 * np.pi)
                    + rng.normal(0, 0.2), 0, 100)),
                "temperature": float(
                    25 + 5 * np.sin(i / 12 * 2 * np.pi)
                    + rng.normal(0, 1)),
            })
    df = pd.DataFrame(rows)
    for measure in ("sessions", "conversion_rate", "temperature"):
        fc = forecast(df, horizon=3, measure=measure)
        assert fc["ok"], measure
        preds = fc["forecast"]["predicted"].tolist()
        assert len(set(preds)) == 3, (measure, preds)
        assert (fc["forecast"]["lower"]
                <= fc["forecast"]["predicted"]).all()
        assert (fc["forecast"]["predicted"]
                <= fc["forecast"]["upper"]).all()
    rate = forecast(df, horizon=3, measure="conversion_rate")
    assert rate["forecast"]["predicted"].between(0, 100).all()


def test_mape_over_100_refusal_preserved():
    # Regime collapse: every model misses the last 3 months by more
    # than the actual value, correction or not -> still refused.
    from src.analyzer import clean
    from src.sample_data import make_sample_epidemic
    fc = forecast(clean(make_sample_epidemic()), horizon=3,
                  measure="new_cases")
    assert not fc["ok"] and fc.get("refused_mape")
    assert fc["backtest"]["mape_pct"] > 100
    assert fc["forecast"] is None


def test_partial_current_month_scaled_not_fake_crash():
    # Daily flow ending on the 15th: raw month-to-date sum is half a
    # month and must be scaled to run-rate; mean measure untouched.
    from src.forecast import monthly_series
    rows = []
    for month in pd.date_range("2025-01-01", periods=12, freq="MS"):
        for day in range(month.days_in_month):
            rows.append({"date": month + pd.Timedelta(days=day),
                         "sales": 100.0, "temperature": 30.0})
    for day in range(15):  # Jan 2026 to the 15th only
        rows.append({"date": pd.Timestamp("2026-01-01")
                     + pd.Timedelta(days=day),
                     "sales": 100.0, "temperature": 30.0})
    df = pd.DataFrame(rows)
    hist = monthly_series(df, "sales")
    assert hist["value"].iloc[-1] == pytest.approx(3100.0)
    assert "partial month" in hist.attrs["partial_note"]
    temp = monthly_series(df, "temperature")
    assert temp["value"].iloc[-1] == pytest.approx(30.0)
    fc = forecast(df, horizon=3, measure="sales")
    assert fc["ok"] and "partial month" in fc["limits"]
    assert fc["forecast"]["predicted"].between(2500, 3700).all()
