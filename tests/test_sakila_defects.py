"""Sakila-like regression schemas (synthetic, no uploaded DB needed)."""
import pandas as pd

from src.agent import answer_question
from src.analyzer import clean, is_percent_measure, measure_kind, profile
from src.dashboard import dashboard_plan
from src.forecast import forecast, measure_bounds
from src.html_dashboard import export_interactive_html


def film_df():
    rows = []
    ratings = ["PG", "PG-13", "R", "G"]
    for i in range(120):
        rows.append({
            "film_id": i + 1, "title": f"Film {i}",
            "description": "A story about a hero and a journey",
            "release_year": 2006, "language_id": 1,
            "rental_duration": 3 + i % 5,
            "rental_rate": [0.99, 2.99, 4.99][i % 3],
            "length": 80 + i % 60,
            "replacement_cost": 9.99 + i % 20,
            "rating": ratings[i % 4],
            "special_features": "Trailers",
            "last_update": "2006-02-15 05:03:42",
        })
    return clean(pd.DataFrame(rows))


def payment_df():
    rows = []
    pid = 1
    for month, count in [(5, 40), (6, 50), (7, 60), (8, 70)]:
        for i in range(count):
            rows.append({"payment_id": pid, "customer_id": i % 30 + 1,
                         "staff_id": 1 + i % 2, "rental_id": pid,
                         "amount": 4.99,
                         "payment_date": f"2005-{month:02d}-15",
                         "last_update": "2006-02-15"})
            pid += 1
    for i in range(10):  # partial Feb after 5 zero months
        rows.append({"payment_id": pid, "customer_id": i + 1,
                     "staff_id": 1, "rental_id": pid, "amount": 4.99,
                     "payment_date": "2006-02-14",
                     "last_update": "2006-02-15"})
        pid += 1
    return clean(pd.DataFrame(rows))


def test_release_year_is_not_date_and_rental_rate_not_percent():
    df = film_df()
    prof = profile(df)
    assert "release_year" not in prof.date_cols
    assert "release_year" in prof.id_cols
    assert measure_kind(df, "rental_rate") == "level"
    assert is_percent_measure(df, "rental_rate") is False
    assert measure_bounds(df, "rental_rate")[1] is None
    ans = answer_question("what is average rental rate?", df)
    assert "%" not in ans.text and "Rental Rate" in ans.text
    top = answer_question("which rating has highest rental rate?", df)
    assert "%" not in top.text and "calls" not in top.text.lower()
    assert "films" in top.text.lower()


def test_how_many_films_wording_and_absent_entities_refuse():
    df = film_df()
    ans = answer_question("how many films are there?", df)
    assert ans.text.startswith("Films: 120")
    assert "Calls" not in ans.text
    for q in ("how many actors?", "how many rentals?"):
        refused = answer_question(q, df)
        assert "can't answer" in refused.text
        assert "120" not in refused.text


def test_absent_rental_rate_never_crashes_or_substitutes():
    rental = clean(pd.DataFrame({
        "rental_id": range(1, 51), "inventory_id": range(1, 51),
        "customer_id": [i % 10 + 1 for i in range(50)],
        "staff_id": [1, 2] * 25,
        "rental_date": pd.date_range("2005-05-01", periods=50),
        "last_update": "2006-02-15"}))
    customer = clean(pd.DataFrame({
        "customer_id": range(1, 41), "store_id": [1, 2] * 20,
        "first_name": ["A"] * 40, "active": [1] * 38 + [0, 0],
        "create_date": "2006-02-14", "last_update": "2006-02-15"}))
    for df in (rental, customer, payment_df()):
        ans = answer_question("what is average rental rate?", df)
        assert "can't answer" in ans.text
        assert "rental rate" in ans.text.lower()
        assert "95" not in ans.text and "4.99" not in ans.text


def test_distinct_entity_counts_on_relationship_table():
    fa = clean(pd.DataFrame({
        "actor_id": [1, 1, 2, 2, 3], "film_id": [10, 11, 10, 12, 12],
        "last_update": ["2006-02-15"] * 5}))
    assert answer_question("how many actors?", fa).text.startswith(
        "Actors: 3")
    assert answer_question("how many films?", fa).text.startswith(
        "Films: 3")
    pay = payment_df()
    assert "can't answer" in answer_question(
        "how many films?", pay).text
    assert answer_question("how many customers?", pay).text.startswith(
        "Customers: 30")


def test_forecast_refuses_zero_gap_and_mape_100():
    result = forecast(payment_df())
    assert result["ok"] is False
    assert result.get("refused_gap") is True
    assert "zero gap" in result["reason"]
    assert not result.get("forecast")


def test_thin_id_dashboard_kpis_charts_guidance():
    inv = clean(pd.DataFrame({
        "inventory_id": range(1, 121),
        "film_id": [i % 40 + 1 for i in range(120)],
        "store_id": [1, 2] * 60,
        "last_update": ["2006-02-15"] * 120}))
    plan = dashboard_plan(inv)
    labels = [k["label"] for k in plan["kpis"]]
    assert "Distinct Film Id" in labels
    assert "Distinct Store Id" in labels
    titles = [c["title"] for c in plan["charts"]]
    assert any("Records by Store Id" in t for t in titles)
    assert any("Distinct Film Id by Store Id" in t for t in titles)
    assert not any("last_update" in t or "Monthly Rows" in t
                   for t in titles)
    assert plan["guidance"] and "Join a related table" in plan["guidance"]
    assert "Join a related table" in plan["note"]


def test_film_dashboard_no_audit_trend_and_rental_kpi():
    plan = dashboard_plan(film_df())
    labels = [k["label"] for k in plan["kpis"]]
    assert "Average Rental Rate" in labels
    rate = next(k for k in plan["kpis"]
                if k["label"] == "Average Rental Rate")
    assert "%" not in rate["value"]
    titles = [c["title"] for c in plan["charts"]]
    assert not any("Monthly" in t for t in titles)
    assert any("Rental Rate by Rating" in t for t in titles)


def test_html_export_rental_rate_not_percent_and_nunique_supported():
    html = export_interactive_html(film_df()).decode("utf-8", "ignore")
    assert "rental_rate" in html
    assert 'aggregation==="nunique"' in html
