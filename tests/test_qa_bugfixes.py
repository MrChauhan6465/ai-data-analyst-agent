"""QA bugfixes 2026-12-22: dark theme background, filter reset on
page switch, custom chart stale on filter, winsorise clamp to 0 /
valid domain, customer sample for RFM/churn."""
import os

import pandas as pd
import pytest

from src.analyzer import clean
from src.chart_builder import DashboardLayout, make_chart_spec
from src.cleaning import clean_data, winsorise_bounds
from src.customer_analytics import churn_risk, cohort_retention, rfm_analysis
from src.dashboard import apply_dashboard_filters
from src.sample_data import make_sample_customers
from src.ui_style import THEMES, DashboardCustomization, build_css


def test_dark_theme_css_covers_all_containers():
    css = build_css("Dark", "Default (sans)", THEMES["Dark"]["text"], 16)
    for selector in ("stAppViewContainer", "stHeader", "stMainBlockContainer",
                     "stSidebar", "stExpander"):
        assert selector in css
    assert THEMES["Dark"]["bg"] in css


def test_stale_light_background_dropped_on_dark_theme():
    # The bug: Light's white bg carried into Dark + light text.
    cust = DashboardCustomization(
        theme="Dark", font_color=THEMES["Dark"]["text"],
        background_color="#ffffff", accent_color=THEMES["Light"]["accent"]
    ).validated()
    assert cust.resolved_background == THEMES["Dark"]["bg"]
    assert cust.resolved_accent == THEMES["Dark"]["accent"]
    assert THEMES["Dark"]["bg"] in cust.css()
    # Genuinely custom colors survive.
    custom = DashboardCustomization(
        theme="Dark", background_color="#123456").validated()
    assert custom.resolved_background == "#123456"


def test_winsorise_clamps_to_zero_and_percent_max():
    df = pd.DataFrame({
        "quantity": list(range(100)) + [1000],
        "discount_percent": list(range(100)) + [500],
        "sales": [100.0] * 101})
    lo, hi = winsorise_bounds("quantity", df["quantity"])
    assert lo == 0.0  # raw IQR fence is -50, counts cannot go below 0
    result = clean_data(df, outliers="cap")
    assert result["df"]["quantity"].min() >= 0
    assert result["df"]["quantity"].max() == 150.0
    assert result["df"]["discount_percent"].max() == 100.0
    audit = result["audit"].set_index("column")
    assert "[0.00, 150.00]" in audit.loc["quantity", "detail"]
    assert "[0.00, 100.00]" in audit.loc["discount_percent", "detail"]


def test_winsorise_negative_count_clamped_up_to_zero():
    df = pd.DataFrame({"quantity": [-5] + list(range(10, 110)),
                       "sales": [100.0] * 101})
    result = clean_data(df, outliers="cap")
    assert result["df"]["quantity"].min() == 0.0


def test_custom_chart_refreshes_on_dashboard_filter():
    df = clean(make_sample_customers())
    layout = DashboardLayout()
    spec = make_chart_spec(df, "sales", "region")
    assert layout.add(spec)["action"] == "added"
    all_total = layout.charts[0]["data"]["value"].sum()
    filtered = apply_dashboard_filters(df, {"region": ["North"]})
    outcome = layout.refresh(filtered)
    assert outcome["refreshed"] == 1 and not outcome["stale"]
    assert layout.charts[0]["data"]["value"].sum() == \
        pytest.approx(filtered["sales"].sum())
    assert layout.charts[0]["data"]["value"].sum() < all_total
    # Impossible filter: empty data + reason, never stale numbers;
    # clearing the filter restores the chart.
    layout.refresh(filtered[filtered["region"] == "Nowhere"])
    assert layout.charts[0]["ok"] is False
    assert layout.charts[0]["data"].empty
    assert layout.charts[0]["stale_reason"]
    layout.refresh(df)
    assert layout.charts[0]["ok"] is True
    assert layout.charts[0]["data"]["value"].sum() == \
        pytest.approx(df["sales"].sum())


def test_customer_sample_rfm_churn_cohort():
    df = clean(make_sample_customers())
    assert df["customer_id"].nunique() >= 200
    assert df["order_date"].max() <= (pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0))
    rfm = rfm_analysis(df)
    assert rfm["ok"]
    assert len(rfm["segments"]) >= 4
    assert "Champions" in set(rfm["segments"]["segment"])
    assert cohort_retention(df)["ok"]
    churn = churn_risk(df)
    assert churn["ok"] and churn["high_risk"] > 0
    # Emails masked in the save list.
    assert not churn["table"]["customer"].str.contains(
        "customer0").any()
    # Deterministic.
    assert make_sample_customers()["sales"].sum() == \
        make_sample_customers()["sales"].sum()


def test_filters_survive_page_switch_and_customer_sample_in_app():
    from streamlit.testing.v1 import AppTest
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app_path, default_timeout=180).run()
    assert not at.exception, at.exception
    # Customer sample is offered and loads the dashboard.
    at.selectbox(key="sample_kind").set_value(
        "Customer RFM/churn sample").run()
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["page"] == "dashboard"
    assert "customer" in at.session_state["dashboard_name"].lower()
    # Set a dashboard filter, switch to Page 1 and back: the filter
    # must still be applied (widget state alone would be dropped).
    region_widget = at.multiselect(key="dash_filter_region")
    region_widget.set_value(["North"]).run()
    assert not at.exception, at.exception
    assert at.session_state["dash_filter_selections"].get("region") == \
        ["North"]
    at.button(key="nav_upload").click().run()
    assert at.session_state["page"] == "upload"
    at.button(key="nav_dashboard").click().run()
    assert not at.exception, at.exception
    assert at.multiselect(key="dash_filter_region").value == ["North"]
    assert at.session_state["dash_filter_selections"].get("region") == \
        ["North"]
