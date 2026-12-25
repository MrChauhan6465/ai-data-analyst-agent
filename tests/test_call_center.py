"""Call-center data: durations, Index, weighted KPIs, Q&A, quality.

Two grains must both work:
- one row per call, clock-string durations, an Index column;
- one row per agent-day, average/rate KPIs + call volume, where a
  simple row mean lets a 10-call day outweigh a 100-call day.
"""
import pandas as pd
import pytest

from src.agent import answer_question
from src.analyzer import (category_data, clean, data_definitions,
                          measure_kind, pick_measure, profile,
                          trend_data, weighted_mean)
from src.cleaning import clean_data, infer_column_type, validate_data
from src.dashboard import dashboard_kpis
from src.data_quality import data_quality


def row_level():
    return pd.DataFrame({
        "Index": range(1, 7),
        "Call Timestamp": ["2026-12-01 09:00", "2026-12-01 10:00",
                           "2026-12-02 09:00", "2026-12-02 11:00",
                           "2026-12-03 09:00", "2026-12-03 12:00"],
        "Agent": ["Asha", "Asha", "Ravi", "Ravi", "Asha", "Ravi"],
        "Channel": ["Phone", "Phone", "Chat", "Phone", "Chat", "Phone"],
        "Call Duration": ["00:05:00", "00:07:30", "00:03:00",
                          "00:10:00", "00:04:00", "00:06:00"],
        "CSAT Score": [5, 4, 5, 3, None, 4],
        "Response Time": ["00:00:30", "00:01:00", "00:00:20",
                          "00:02:00", "00:00:40", "00:01:10"],
    })


def agent_day():
    return pd.DataFrame({
        "Date": ["2026-11-01", "2026-11-01", "2026-12-01", "2026-12-01"],
        "Agent": ["Asha", "Ravi", "Asha", "Ravi"],
        "Calls Handled": [100, 10, 100, 10],
        "Avg Handle Time (minutes)": [5.0, 10.0, 5.0, 10.0],
        "CSAT %": [90, 50, 90, 50],
        "SLA %": [95, 60, 95, 60],
        "FCR %": [80, 40, 80, 40],
    })


# ---------------------------------------------------------- duration
def test_duration_clock_strings_become_minutes_not_dates():
    df = clean(row_level())
    prof = profile(df)
    assert prof.date_cols == ["Call Timestamp"]
    assert "Call Duration (minutes)" in prof.numeric_cols
    assert "Call Duration (minutes)" in prof.duration_cols
    assert df["Call Duration (minutes)"].tolist() == \
        [5.0, 7.5, 3.0, 10.0, 4.0, 6.0]
    # Sub-minute response time reads in seconds.
    assert df["Response Time (seconds)"].tolist() == \
        [30.0, 60.0, 20.0, 120.0, 40.0, 70.0]
    assert measure_kind(df, "Call Duration (minutes)") == "level"
    assert measure_kind(df, "Response Time (seconds)") == "level"


def test_duration_excel_epoch_and_timedelta():
    raw = pd.DataFrame({
        "Date": pd.to_datetime(["2026-12-01", "2026-12-02"]),
        "Call Duration": pd.to_datetime(
            ["1899-12-30 00:05:00", "1899-12-30 00:07:30"]),
        "Wait Time": pd.to_timedelta(["0 days 00:01:00",
                                      "0 days 00:02:00"]),
    })
    df = clean(raw)
    assert profile(df).date_cols == ["Date"]
    assert df["Call Duration (minutes)"].tolist() == [5.0, 7.5]
    assert df["Wait Time (minutes)"].tolist() == [1.0, 2.0]


def test_duration_cleaning_inference_and_audit():
    raw = row_level()
    assert infer_column_type(raw["Call Duration"],
                             "Call Duration") == "duration"
    result = clean_data(raw)
    assert pd.api.types.is_numeric_dtype(result["df"]["Call Duration"])
    assert result["df"]["Call Duration"].tolist() == \
        [5.0, 7.5, 3.0, 10.0, 4.0, 6.0]
    steps = result["audit"]["step"].tolist()
    assert "duration_parse" in steps


# -------------------------------------------------------------- Index
def test_index_is_id_never_measure_or_kpi():
    df = clean(row_level())
    prof = profile(df)
    assert "Index" in prof.id_cols
    assert "Index" not in prof.numeric_cols
    assert measure_kind(df, "Index") == "id"
    assert pick_measure(df, prof) == "Call Duration (minutes)"
    labels = [c["label"] for c in dashboard_kpis(df)]
    assert not any("Index" in label for label in labels)
    assert infer_column_type(df["Index"], "Index") == "id"
    # A real index measure is not swallowed by the exact-name rule.
    prices = pd.DataFrame({"Date": ["2026-01-01", "2026-02-01"],
                           "Price Index": [101.0, 103.0]})
    assert "Price Index" in profile(clean(prices)).numeric_cols


# -------------------------------------------------------- weighted KPI
def test_weighted_kpis_agent_day():
    df = clean(agent_day())
    value, weight = weighted_mean(df, "Avg Handle Time (minutes)")
    assert weight == "Calls Handled"
    assert value == pytest.approx(1200 / 220)  # 5.45, not 7.5
    cards = {c["label"]: c for c in dashboard_kpis(df)}
    assert cards["Weighted avg Handle Time (minutes)"]["value"] == "5.45"
    assert cards["Weighted avg CSAT (%)"]["value"] == "86.4%"
    assert cards["Weighted avg SLA (%)"]["value"] == "91.8%"
    assert "Weighted by Calls Handled" in \
        cards["Weighted avg CSAT (%)"]["help"]
    assert any("Weighted averages" in line
               for line in data_definitions(df))


def test_weighted_category_and_trend():
    df = clean(agent_day())
    by_agent = category_data(df, category="Agent",
                             measure="CSAT %").set_index("Agent")
    assert by_agent.loc["Asha", "value"] == pytest.approx(90.0)
    trend = trend_data(df, measure="CSAT %")
    assert trend["value"].tolist() == pytest.approx([86.3636, 86.3636],
                                                    abs=1e-3)


def test_row_level_kpis_average_duration_csat():
    cards = {c["label"]: c["value"]
             for c in dashboard_kpis(clean(row_level()))}
    assert cards["Average Call Duration (minutes)"] == "5.92"
    assert cards["Average CSAT Score"] == "4.20"
    assert cards["Average Response Time (seconds)"] == "56.67"


# ---------------------------------------------------------------- Q&A
def test_qa_row_level_calls_duration_csat():
    df = clean(row_level())
    ans = answer_question("average call duration", df)
    assert "5.92" in ans.text
    assert ans.table.iloc[0]["value"] == pytest.approx(5.92)
    ans = answer_question("average call duration by agent", df)
    assert "Ravi" in ans.text and "6.33" in ans.text
    ans = answer_question(
        "which agent has highest average call duration", df)
    assert "Ravi" in ans.text and "3 calls" in ans.text
    ans = answer_question("total calls by channel", df)
    assert "Phone" in ans.text and "4" in ans.text
    assert "Index" not in ans.text
    ans = answer_question("average csat score", df)
    assert "4.20" in ans.text and "from 5 rows" in ans.text
    assert ans.table.iloc[0]["value"] == pytest.approx(4.2)


def test_qa_weighted_agent_day():
    df = clean(agent_day())
    ans = answer_question("average handle time", df)
    assert "5.45" in ans.text and "weighted by Calls Handled" in ans.text
    ans = answer_question("what is aht", df)
    assert "5.45" in ans.text
    ans = answer_question("average csat", df)
    assert "86.4%" in ans.text
    ans = answer_question("total calls by agent", df)
    assert "Asha" in ans.text and "200" in ans.text
    ans = answer_question("which agent has best csat", df)
    assert "Asha" in ans.text and "90.0%" in ans.text


# -------------------------------------------------------------- quality
def test_quality_flags_call_center_impossibilities():
    bad = agent_day()
    bad.loc[0, "CSAT %"] = 120
    bad.loc[1, "Avg Handle Time (minutes)"] = -2
    bad["Calls Offered"] = [90, 20, 110, 20]
    df = clean(bad)
    checks = {i["check"] for i in data_quality(df)["issues"]}
    assert {"invalid_percent", "negative_value",
            "impossible_count"} <= checks
    table = validate_data(df)["table"].set_index("column")
    assert table.loc["CSAT %", "invalid_values"] == 1
    assert table.loc["Avg Handle Time (minutes)",
                     "invalid_values"] == 1


def test_quality_duplicate_row_index():
    raw = row_level()
    raw.loc[5, "Index"] = 5
    checks = {i["check"] for i in data_quality(clean(raw))["issues"]}
    assert "duplicate_row_index" in checks
