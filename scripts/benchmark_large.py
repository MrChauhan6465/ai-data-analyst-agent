"""Huge-dataset benchmark: correctness + stage timings/memory.

Generates deterministic synthetic sales data at each requested size and
runs the same pipeline the app uses (clean -> profile -> dashboard plan
-> insights -> Q&A -> forecast -> HTML/Excel export). Totals are checked
against the generator's own sums so speed never hides wrong numbers.

Usage: python scripts/benchmark_large.py [rows ...]   (default 100k 500k 1M)
"""
from __future__ import annotations

import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import answer_question          # noqa: E402
from src.analyzer import clean, profile        # noqa: E402
from src.dashboard import bullet_insights, dashboard_plan  # noqa: E402
from src.forecast import forecast              # noqa: E402
from src.html_dashboard import export_interactive_html     # noqa: E402
from src.report import build_report_data, export_excel            # noqa: E402


def make_sales(rows: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=730, freq="D")
    return pd.DataFrame({
        "order_date": rng.choice(dates, rows),
        "region": rng.choice(["North", "South", "East", "West"], rows),
        "product": rng.choice(
            ["Laptop", "Phone", "Tablet", "Monitor", "Headphones",
             "Keyboard", "Mouse", "Printer"], rows),
        "salesperson": rng.choice([f"Rep {i:02d}" for i in range(40)], rows),
        "sales": rng.integers(500, 200_000, rows).astype(float),
        "profit": rng.integers(-5_000, 40_000, rows).astype(float),
        "quantity": rng.integers(1, 20, rows),
    })


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def timed(label, fn, results):
    gc.collect()
    start = time.perf_counter()
    out = fn()
    results[label] = round(time.perf_counter() - start, 3)
    return out


def bench(rows: int) -> dict:
    results: dict = {"rows": rows}
    raw = make_sales(rows)
    expected_sales = float(raw["sales"].sum())
    expected_profit = float(raw["profit"].sum())
    df = timed("clean_s", lambda: clean(raw), results)
    del raw
    prof = timed("profile_s", lambda: profile(df), results)
    plan = timed("dashboard_plan_s", lambda: dashboard_plan(df), results)
    timed("insights_s", lambda: bullet_insights(df), results)
    ans = timed("qa_s", lambda: answer_question(
        "which region has the highest total sales?", df), results)
    timed("forecast_s", lambda: forecast(df, horizon=3, measure="sales"),
          results)
    html = timed("html_export_s", lambda: export_interactive_html(
        df, "Benchmark"), results)
    xlsx = timed("excel_export_s",
                 lambda: export_excel(build_report_data(df)), results)
    results["sales_total_ok"] = bool(
        abs(float(df["sales"].sum()) - expected_sales) < 0.01)
    results["profit_total_ok"] = bool(
        abs(float(df["profit"].sum()) - expected_profit) < 0.01)
    results["kpis"] = len(plan.get("kpis", []))
    results["charts"] = len(plan.get("charts", []))
    results["qa_answered"] = bool(getattr(ans, "text", ""))
    results["html_kb"] = round(len(html) / 1024)
    results["excel_kb"] = round(len(xlsx) / 1024)
    results["peak_rss_mb"] = round(rss_mb())
    results["profile_rows"] = prof.rows
    return results


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [100_000, 500_000, 1_000_000]
    for size in sizes:
        print(bench(size), flush=True)
