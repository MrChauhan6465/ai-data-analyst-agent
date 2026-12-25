"""All-domain audit regressions: exact call-center aggregate schema,
multi-series Excel export, and no-category/no-date chart fallback."""
import io

import numpy as np
import pandas as pd
import pytest

from src.agent import answer_question
from src.analyzer import (call_center_metrics, clean, data_definitions,
                          measure_kind, pick_measure, profile,
                          weighted_mean)
from src.dashboard import bullet_insights, dashboard_charts, dashboard_kpis
from src.data_quality import data_quality
from src.forecast import forecast, forecast_measures
from src.html_dashboard import export_interactive_html
from src.report import export_excel
from src.sample_data import make_sample_stocks


def _clock(seconds):
    seconds = int(round(seconds))
    return (f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:"
            f"{seconds % 60:02d}")


def exact_call_center(rate_fraction=True):
    rng = np.random.default_rng(7)
    n = 1251
    incoming = rng.integers(80, 320, n).astype(float)
    incoming = np.round(incoming / incoming.sum() * 248373).astype(int)
    incoming[-1] += 248373 - incoming.sum()
    answered = np.round(incoming * rng.uniform(.78, .97, n)).astype(int)
    diff = 221234 - answered.sum()
    i = 0
    while diff:
        j = i % n
        if diff > 0 and answered[j] < incoming[j]:
            answered[j] += 1
            diff -= 1
        elif diff < 0 and answered[j] > 0:
            answered[j] -= 1
            diff += 1
        i += 1
    abandoned = incoming - answered
    answer_rate = answered / incoming
    service = np.clip(answer_rate * rng.uniform(.55, .9, n), 0, 1)
    if not rate_fraction:
        answer_rate = answer_rate * 100
        service = service * 100
    return pd.DataFrame({
        "Index": range(1, n + 1),
        "Incoming Calls": incoming,
        "Answered Calls": answered,
        "Abandoned Calls": abandoned,
        "Answer Rate": answer_rate,
        "Answer Speed (AVG)": [_clock(x) for x in rng.uniform(5, 180, n)],
        "Talk Duration (AVG)": [_clock(x) for x in rng.uniform(120, 600, n)],
        "Waiting Time (AVG)": [_clock(x) for x in rng.uniform(10, 240, n)],
        "Service Level (20 Seconds)": service,
    })


@pytest.mark.parametrize("fraction", [True, False])
def test_exact_call_center_schema(fraction):
    df = clean(exact_call_center(fraction))
    prof = profile(df)
    assert prof.date_cols == []
    assert prof.id_cols == ["Index"]
    assert len(prof.duration_cols) == 3
    assert pick_measure(df, prof) == "Incoming Calls"
    assert measure_kind(df, "Abandoned Calls") == "flow"
    assert measure_kind(df, "Service Level (20 Seconds)") == "rate"
    assert "Index" not in forecast_measures(df)

    ops = call_center_metrics(df)
    assert ops["incoming"] == 248373
    assert ops["answered"] == 221234
    assert ops["abandoned"] == 27139
    assert ops["answer_rate_pct"] == pytest.approx(89.07, abs=.01)
    assert ops["abandonment_rate_pct"] == pytest.approx(10.93, abs=.01)
    assert ops["reconciliation_diff"] == 0
    assert ops["service_level_weight"] == "Incoming Calls"
    assert ops["answer_speed_weight"] == "Answered Calls"
    assert ops["talk_duration_weight"] == "Answered Calls"
    assert ops["waiting_time_weight"] == "Incoming Calls"
    # Answer Rate column itself must weight by incoming, not answered.
    assert weighted_mean(df, "Answer Rate")[1] == "Incoming Calls"

    cards = {c["label"]: c["value"] for c in dashboard_kpis(df)}
    assert cards["Incoming Calls"] == "2,48,373"
    assert cards["Answered Calls"] == "2,21,234"
    assert cards["Abandoned Calls"] == "27,139"
    assert cards["Answer Rate"] == "89.1%"
    assert cards["Abandonment Rate"] == "10.9%"
    assert "Service Level" in cards
    assert not any("Index" in label for label in cards)

    charts = dashboard_charts(df)
    assert len(charts) >= 5
    assert all(c["measure"] != "Index" for c in charts)
    assert any("Call funnel" in c["title"] for c in charts)
    assert any("Answered vs abandoned" in c["title"] for c in charts)

    assert "89.1%" in answer_question("what is answer rate", df).text
    assert "10.9%" in answer_question(
        "what is abandonment rate", df).text
    assert "%" in answer_question("what is service level", df).text
    assert "Answer Speed" in answer_question(
        "average answer speed", df).text
    assert "27,139" in answer_question(
        "total abandoned calls", df).text

    fc = forecast(df, measure="Incoming Calls")
    assert not fc["ok"] and "No date column" in fc["reason"]
    dq = data_quality(df)
    assert dq["grade"] != "Excellent"
    assert any("reconciles exactly" in line
               for line in data_definitions(df))
    bullets = bullet_insights(df)
    assert any("Abandonment is 10.9%" in x for x in bullets["wrong"])
    html = export_interactive_html(df).decode()
    assert "Call funnel" in html and "distribution" in html


def test_call_reconciliation_mismatch_is_flagged():
    raw = exact_call_center()
    raw.loc[0, "Abandoned Calls"] += 10
    dq = data_quality(clean(raw))
    assert any(i["check"] == "call_reconciliation"
               for i in dq["issues"])


def test_excel_export_multi_series_charts_do_not_crash():
    df = clean(make_sample_stocks())
    charts = dashboard_charts(df)
    assert any(len(c["data"].columns) > 2 for c in charts)
    empty = pd.DataFrame()
    data = {
        "generated": "2026-12-24",
        "data_quality": {"score": 90, "grade": "Good", "table": empty},
        "definitions": [], "insights": [], "kpi_cards": [],
        "bullets": {"wrong": [], "future": [], "actions": []},
        "charts": charts, "recommendations": [],
        "forecast": {"ok": False}, "ml": {"ok": False},
        "anomaly": {"ok": False, "table": empty},
        "rca": {"ok": False},
        "validation": {"table": empty},
        "industry": {
            "priority": {"table": empty},
            "rfm": {"ok": False}, "cohort": {"ok": False},
            "churn": {"ok": False},
            "alerts": {"ok": False, "table": empty},
            "domain": {"ok": False},
            "email_crm": {"ok": False, "kpis": {}, "breakdowns": {}},
        },
        "custom_charts": [], "customization": {}, "agent_run": None,
    }
    sheets = pd.read_excel(io.BytesIO(export_excel(data)),
                           sheet_name=None)
    assert "Dashboard Data" in sheets
    assert {"chart", "group", "series", "value"} <= set(
        sheets["Dashboard Data"].columns)


def test_no_date_numeric_file_gets_distribution_charts():
    rng = np.random.default_rng(3)
    df = clean(pd.DataFrame({
        "amount": rng.normal(1000, 300, 500),
        "rate_pct": rng.uniform(0, 100, 500),
    }))
    charts = dashboard_charts(df)
    assert len(charts) >= 2
    assert all(c["aggregation"] == "distribution" for c in charts)
