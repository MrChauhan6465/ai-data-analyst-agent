"""Complex-data model test: does the winner change on harder data?

The easy sample (12 months) leaderboard: Random Forest 7.07% MAPE won,
MLP neural net 30.12% lost. Fair question: was that only because the
data was easy/small? This script generates a COMPLEX synthetic dataset
(60 months daily x 4 regions: nonlinear driver interactions, growing/
shifting seasonality, trend breaks, shocks, AR noise — see
src/sample_data.make_complex_sales) and runs the SAME parallel
7-model leaderboard (same lag/month features + LAGGED driver features
marketing/discount/price/competitor/temperature/holiday, same
last-3-months backtest) on it.

Run:  python scripts/complex_model_test.py
Writes data/sample_complex_sales.csv/.xlsx and
outputs/complex_leaderboard.csv, prints the ranked table.

Honest limits: data is synthetic (seed=42); backtest is still only the
last 3 months (one window, so ranking is indicative, not proof — hence
the rolling-origin check). Driver columns ARE used now, lagged one
month only (same-month drivers would leak, because next month's
marketing/discount is unknown at forecast time); future drivers are
carried forward from the last observed value.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analyzer import clean
from src.ml_models import ml_forecast_comparison
from src.sample_data import make_complex_sales


def main() -> int:
    df = make_complex_sales(months=60, seed=42)
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("data/sample_complex_sales.csv", index=False)
    df.to_excel("data/sample_complex_sales.xlsx", index=False)
    months = df["date"].dt.to_period("M").nunique()
    print(f"Complex synthetic data: {len(df)} rows, {months} months, "
          f"{df['date'].min().date()} to {df['date'].max().date()}, "
          f"source={df['source'].iloc[0]}")

    result = ml_forecast_comparison(clean(df), horizon=3, measure="sales")
    if not result["ok"]:
        print("FAILED:", result.get("reason"))
        return 1
    board = result["comparison"]
    board.to_csv("outputs/complex_leaderboard.csv", index=False)
    print("\nLeaderboard (same 7 models, same last-3-months backtest, MAPE rank):")
    print(board.to_string(index=False))
    print(f"\nWinner: {result['best_model']} "
          f"(backtest MAPE {result['best_mape_pct']}%)")
    print("Next 3 months forecast with winner:")
    print(result["forecast"].to_string(index=False))
    # Rolling-origin robustness: one 3-month window can crown a fluke.
    # Re-run the same leaderboard ending at 48/51/54/57/60 months and
    # compare mean/median MAPE across the 5 windows.
    cleaned = clean(df)
    start = pd.Timestamp("2021-01-01")
    rows = []
    for cut in (48, 51, 54, 57, 60):
        sub = cleaned[cleaned["date"] < start + pd.DateOffset(months=cut)]
        r = ml_forecast_comparison(sub, horizon=3, measure="sales")
        part = r["comparison"][["model", "backtest_mape_pct"]].copy()
        part["cut_months"] = cut
        part["window_winner"] = r["best_model"]
        rows.append(part)
    rolling = pd.concat(rows, ignore_index=True)
    rolling.to_csv("outputs/complex_rolling_backtest.csv", index=False)
    summary = (rolling.groupby("model")["backtest_mape_pct"]
               .agg(mean_mape="mean", median_mape="median")
               .sort_values("mean_mape").round(2))
    wins = rolling.drop_duplicates("cut_months")["window_winner"].value_counts()
    print("\nRolling-origin check (5 windows, cut at 48/51/54/57/60 months):")
    print(summary.to_string())
    print("Window wins:", dict(wins))
    print("\nLimits:", result["limits"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
