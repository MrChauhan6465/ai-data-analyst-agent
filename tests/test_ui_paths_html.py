"""UI-path integration regressions.

These simulate the exact paths the Streamlit UI uses — not just the
unit functions that were already passing while localhost still showed
the bugs:
- Q&A box -> answer_question_smart (not answer_question)
- Agent goal box -> run_agent / rule_plan
- Cleaning expander choice -> dashboard bullets/industry/RCA
- Filter widgets -> session persistence across page switches
- Downloaded HTML -> contrast-safe theming + readability hierarchy
"""
import os
import re

from src.cleaning import clean_data
from src.customer_analytics import industry_analytics
from src.dashboard import bullet_insights
from src.html_dashboard import export_interactive_html
from src.llm_qa import answer_question_smart
from src.planner import rule_plan, run_agent
from src.rca import find_kpi_column, kpi_drop_rca
from src.sample_data import (make_sample_customers, make_sample_sales,
                             make_sample_tickets)
from src.ui_style import THEMES, DashboardCustomization, build_css, \
    contrast_ratio, resolve_font_color


def test_qa_box_churn_and_multipart_exact_phrasings():
    customers = make_sample_customers()
    ans = answer_question_smart("how many high churn risk?", customers)
    assert re.search(r"\d+ of 240", ans.text) and "High risk" in ans.text
    sales = make_sample_sales()
    ans = answer_question_smart(
        "which region has highest sales and why, and predict next 3 months",
        sales)
    assert "South" in ans.text            # region clause answered
    assert "predicted total" in ans.text  # forecast clause answered
    assert ans.intent.aggregation == "multi_part"


def test_agent_goal_multipart_plans_qa_and_forecast():
    sales = make_sample_sales()
    goal = "which region has highest sales and why, and predict next 3 months"
    tools = [s.tool for s in rule_plan(goal, sales)]
    assert "qa" in tools and "ml_forecast" in tools
    run = run_agent(goal, sales)
    assert "South" in run.final_answer
    assert "predicted total" in run.final_answer


def test_cleaning_flag_never_becomes_kpi_or_rca():
    cleaned = clean_data(make_sample_sales(), outliers="flag",
                         duplicates="flag")["df"]
    assert any(c.startswith("is_outlier_") for c in cleaned.columns)
    kpi_col, _ = find_kpi_column(cleaned)
    assert kpi_col is None or not kpi_col.startswith("is_outlier")
    assert not kpi_drop_rca(cleaned).get("ok") or \
        not str(kpi_drop_rca(cleaned).get("kpi", "")).startswith("is_")
    bullets = bullet_insights(cleaned)
    joined = " ".join(bullets["wrong"] + bullets["actions"])
    assert "is_outlier" not in joined
    assert "is_exact_duplicate" not in joined


def test_industry_priority_matches_rca_and_duplicates():
    priority = industry_analytics(make_sample_tickets())["priority"]
    assert "No urgent" not in priority["summary"]
    # Dynamic sample (prev full month vs current partial month):
    # exact rates move with the calendar, the drop shape must not.
    assert "KPI drop" in priority["summary"]
    assert "partial month" in priority["summary"]
    table = priority["table"]
    assert table.iloc[0]["priority"] == "P1"
    assert any("duplicate" in str(x).lower()
               for x in table["insight"])
    sales_priority = industry_analytics(make_sample_sales())["priority"]
    # -44% alert is P2, matching the alerts panel severity.
    assert sales_priority["table"].iloc[0]["priority"] == "P2"


def test_dark_css_covers_widgets_and_unreadable_font_replaced():
    css = build_css("Dark", "Default (sans)", THEMES["Dark"]["text"], 16)
    for selector in ("stExpander", "stAlert", "stDataFrame",
                     "data-baseweb=\"popover\"", "::placeholder",
                     "--gdg-bg-cell", "stMultiSelect"):
        assert selector in css, selector
    # Black preset on Dark must not be applied (invisible text).
    assert resolve_font_color("Dark", "Black") == THEMES["Dark"]["text"]
    assert contrast_ratio(resolve_font_color("Dark", "Black"),
                          THEMES["Dark"]["bg"]) >= 4.5


def test_html_export_readability_hierarchy_and_pills():
    html = export_interactive_html(make_sample_tickets()).decode()
    # KPI hierarchy: big bold values, uppercase labels, exact subline.
    assert ".kpi b{" in html and "clamp(28px,4vw,37px)" in html
    assert "font-weight:850" in html and "text-transform:uppercase" in html
    assert "<small>" in html and "exact " in html
    # Filters first so users see controls before the KPIs they change.
    assert html.index('class="card filterCard"') < html.index("Key numbers")
    assert ".filterCard{padding:16px 20px}" in html
    # Tabular numbers + right-aligned numeric cells + severity pills.
    assert "font-variant-numeric:tabular-nums" in html
    assert "td.num" in html and "pill-p1" in html and "pill-high" in html
    assert 'class="pill pill-' in html
    # Chart labels: bold values, gridlines, donut centre total.
    assert 'ctx.font="700 13px Arial"' in html
    assert "TOTAL" in html and "Light gridlines" in html


def test_html_export_contrast_safe_all_themes():
    sales = make_sample_sales()
    for name, theme in THEMES.items():
        cust = DashboardCustomization(
            title=f"{name} Dashboard", theme=name,
            font_color=theme["text"], background_color=theme["bg"],
            accent_color=theme["accent"]).to_export()
        html = export_interactive_html(
            sales, title=cust["title"], customization=cust).decode()
        # Contrast guard present; headings/KPIs use --ink on --card,
        # never a raw inherited font color on a white card.
        assert "Contrast-safe theming" in html
        assert "safe(c.font_color,card,bestInk(card))" in html
        assert ".kpi b{" in html and "color:var(--ink)" in html
        assert "header h1{" in html and "color:var(--header-ink)" in html
    # Worst stale combo: white font + white background + amber accent.
    stale = {"title": "Stale", "theme": "Dark", "font_color": "#ffffff",
             "background_color": "#ffffff", "accent_color": "#ffb300"}
    html = export_interactive_html(sales, customization=stale).decode()
    assert "bestInk(accent)" in html  # header/button ink chosen by contrast


def test_app_filter_cleaning_and_build_stamp_paths():
    from streamlit.testing.v1 import AppTest
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app_path, default_timeout=180).run()
    assert not at.exception, at.exception
    captions = " ".join(str(getattr(e, "value", "")) for e in at.caption)
    assert "Build:" in captions
    at.selectbox(key="sample_kind").set_value("Sales sample").run()
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    # Filter, then apply outlier-flag cleaning: filter must survive
    # (cleaning adds columns; dataset identity must not reset it),
    # and stale Q&A/exports must be cleared.
    at.multiselect(key="dash_filter_region").set_value(["North"]).run()
    assert at.session_state["dash_filter_selections"].get("region") == ["North"]
    at.session_state["qa_answer"] = "stale"
    at.selectbox(key="clean_outlier_choice").set_value("flag").run()
    at.button(key="apply_cleaning").click().run()
    assert not at.exception, at.exception
    assert at.session_state["dash_filter_selections"].get("region") == ["North"]
    assert "qa_answer" not in at.session_state
    df = at.session_state["dashboard_df"]
    assert any(c.startswith("is_outlier_") for c in df.columns)
    # No cleaning-flag KPI/insight rendered anywhere in markdown text.
    text = " ".join(str(getattr(e, "value", "")) for e in
                    list(at.markdown) + list(at.caption))
    assert "is_outlier_sales went" not in text
    assert "improve is_outlier" not in text.lower()
