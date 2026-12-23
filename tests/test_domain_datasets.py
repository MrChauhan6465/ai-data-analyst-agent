"""Generic-domain regressions: HR / hospital / energy / education."""
import numpy as np
import pandas as pd

from src.agent import answer_question
from src.analyzer import clean, pick_measure
from src.dashboard import dashboard_charts, dashboard_kpis
from src.forecast import forecast, measure_aggregation


def _hr():
    return clean(pd.DataFrame({
        "employee_id": range(1, 101),
        "joining_date": pd.date_range("2024-01-01", periods=100, freq="7D"),
        "department": ["Engineering", "Sales"] * 50,
        "salary": [100000] * 50 + [60000] * 50,
        "attrition": [0, 1] * 50}))


def _hospital():
    return clean(pd.DataFrame({
        "patient_id": range(1, 101),
        "admission_date": pd.date_range("2024-01-01", periods=100, freq="7D"),
        "department": ["Cardiology", "General"] * 50,
        "age": [50] * 100, "treatment_cost": [50000] * 50 + [20000] * 50,
        "stay_days": [5] * 100, "recovered": [1] * 90 + [0] * 10}))


def _energy():
    return clean(pd.DataFrame({
        "reading_date": pd.date_range("2024-01-01", periods=100, freq="7D"),
        "region": ["North", "South"] * 50,
        "units_generated_kwh": [5000] * 100,
        "consumption_kwh": [4000] * 100, "temperature": [30.0] * 100}))


def _education():
    return clean(pd.DataFrame({
        "student_id": range(1, 101),
        "exam_date": pd.date_range("2024-01-01", periods=100, freq="7D"),
        "course": ["AI ML", "Cloud"] * 50,
        "marks": [80.0] * 50 + [60.0] * 50,
        "fees_paid": [50000] * 100, "passed": [1] * 85 + [0] * 15}))


def test_headline_measure_is_flow_not_level():
    assert pick_measure(_hospital()) == "treatment_cost"
    assert pick_measure(_education()) == "fees_paid"
    assert pick_measure(_energy()) == "units_generated_kwh"


def test_generated_is_not_a_rate():
    df = _energy()
    assert measure_aggregation(df, "units_generated_kwh") == "sum"
    assert "90" not in answer_question("total units generated kwh", df).text
    assert "%" not in answer_question(
        "total units generated kwh", df).text.split("(")[0]


def test_top_by_measure_and_underscore_columns():
    assert "Engineering" in answer_question(
        "top department by salary", _hr()).text
    assert "5,42" not in answer_question("total fees paid", _education()).text
    assert "50,00,000" in answer_question("total fees paid", _education()).text
    assert "Stay Days" in answer_question(
        "average stay days by department", _hospital()).text


def test_rate_synonyms_and_count_nouns():
    assert "Recovered" in answer_question(
        "recovery rate by department", _hospital()).text
    assert "Passed" in answer_question(
        "pass rate by course", _education()).text
    assert "1,500" not in answer_question("how many employees", _hr()).text
    assert "100" in answer_question("how many employees", _hr()).text
    assert "100" in answer_question("how many patients", _hospital()).text
    assert "100" in answer_question("how many students", _education()).text


def test_forecast_aggregation_per_domain():
    assert measure_aggregation(_hospital(), "treatment_cost") == "sum"
    assert measure_aggregation(_education(), "marks") == "mean"
    assert measure_aggregation(_hr(), "salary") == "mean"
    fc = forecast(_energy(), horizon=3, measure="consumption_kwh")
    assert fc["ok"] and fc["aggregation"] == "sum"


def test_dashboard_varied_for_generic_domains():
    for df in (_hr(), _hospital(), _energy(), _education()):
        assert len(dashboard_charts(df)) >= 5
        assert len(dashboard_kpis(df)) >= 4
