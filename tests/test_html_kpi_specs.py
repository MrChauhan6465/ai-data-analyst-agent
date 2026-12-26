"""HTML filtered-KPI specs + generic visual defect regressions.

Audit: HTML KPIs ignored dashboard_kpis (weather temp had no unit,
hospital/HR showed only the 1-5 score, stocks averaged close across
symbols, call-center showed only incoming, plus partial-month /
top-share filler). KPIs are now selected once in Python as specs
and recomputed in the export on filtered rows.
"""
import json
import re
import subprocess
import textwrap

import numpy as np
import pandas as pd

from src.analyzer import clean, pick_measure
from src.dashboard import (dashboard_charts, dashboard_kpi_specs,
                           dashboard_kpis)
from src.html_dashboard import export_interactive_html
from src.sample_data import (make_sample_sales, make_sample_stocks,
                             make_sample_weather)
from tests.test_all_domain_audit_fixes import exact_call_center


def _payload(html):
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    data = json.loads(re.search(r"const DATA = (.*?);\nconst CFG",
                                script, re.S).group(1)
                      .replace("<\\/", "</"))
    return data, script


def _hospital(n=300):
    rng = np.random.default_rng(3)
    return clean(pd.DataFrame({
        "patient_id": range(n),
        "admission_date": pd.date_range("2025-01-01", periods=n,
                                        freq="D"),
        "department": rng.choice(
            ["Cardiology and Cardiac Surgery", "General Medicine",
             "Neurology"], n),
        "age": rng.integers(18, 90, n),
        "stay_days": rng.integers(1, 15, n),
        "treatment_cost": rng.integers(5000, 120000, n),
        "satisfaction_score": rng.integers(1, 6, n),
        "recovered": rng.integers(0, 2, n)}))


def _hr(n=300):
    rng = np.random.default_rng(3)
    return clean(pd.DataFrame({
        "employee_id": range(n),
        "joining_date": pd.date_range("2022-01-01", periods=n,
                                      freq="3D"),
        "department": rng.choice(["Engineering", "Sales"], n),
        "salary": rng.integers(300000, 1800000, n),
        "experience_years": rng.integers(0, 20, n),
        "performance_rating": rng.integers(1, 6, n),
        "attendance_pct": rng.uniform(80, 100, n),
        "attrition": rng.integers(0, 2, n)}))


def _labels(specs):
    return [s["label"] for s in specs]


def test_money_flow_headlines_before_satisfaction_and_rating():
    assert pick_measure(_hospital()) == "treatment_cost"
    assert pick_measure(_hr()) == "salary"


def test_weather_specs_carry_stated_units():
    specs = dashboard_kpi_specs(clean(make_sample_weather()))
    by_label = {s["label"]: s for s in specs}
    assert by_label["Average Temperature"]["unit"] == "°C"
    assert by_label["Average Humidity"]["format"] == "percent"
    assert by_label["Average Rainfall"]["unit"] == "mm"
    assert by_label["Average Wind Speed"]["unit"] == "km/h"
    assert not any("share" in label.lower()
                   or "partial" in label.lower()
                   for label in _labels(specs))


def test_hospital_and_hr_specs_are_domain_correct():
    hosp = _labels(dashboard_kpi_specs(_hospital()))
    assert hosp[1] == "Total Treatment Cost"
    assert "Recovered rate" in hosp
    assert "Average Stay Days" in hosp
    assert "Average Satisfaction Score" in hosp
    # Currency not stated in the file -> no symbol invented.
    assert all(not s["currency"]
               for s in dashboard_kpi_specs(_hospital()))
    hr = _labels(dashboard_kpi_specs(_hr()))
    assert hr[1] == "Average Salary"
    assert "Median Salary" in hr
    assert "Attrition rate" in hr
    assert not any(label.startswith(("Highest", "Lowest"))
                   for label in hr)


def test_stocks_specs_latest_close_per_symbol_not_average():
    specs = dashboard_kpi_specs(clean(make_sample_stocks()))
    labels = _labels(specs)
    assert "Distinct Symbols" in labels
    assert sum(label.startswith("Latest Close — ")
               for label in labels) == 3
    assert not any("Average Close" in label for label in labels)
    # INR is stated in the sample, so the symbol is honest.
    assert all(s["currency"] == "₹" for s in specs
               if s["label"].startswith("Latest Close"))


def test_call_center_specs_funnel_and_rates():
    specs = dashboard_kpi_specs(clean(exact_call_center()))
    labels = _labels(specs)
    assert labels[:3] == ["Incoming Calls", "Answered Calls",
                          "Abandoned Calls"]
    assert "Answer Rate" in labels
    assert "Abandonment Rate" in labels
    assert "Service Level" in labels
    assert all(s.get("exactValue") for s in specs[:3])
    speed = next(s for s in specs if "Answer Speed" in s["label"])
    assert speed["unit"] == "seconds"
    assert speed["weightCol"] == "Answered Calls"


def test_dashboard_level_branch_secondaries_before_extremes():
    labels = [c["label"] for c in dashboard_kpis(_hr())]
    assert labels[1] == "Average Salary"
    assert "Attrition rate" in labels
    assert not any(label.startswith(("Highest", "Lowest"))
                   for label in labels)
    hosp = [c["label"] for c in dashboard_kpis(_hospital())]
    assert hosp[1] == "Total Treatment Cost"
    assert "Average Satisfaction Score" in hosp


def test_distribution_values_are_counts_not_percent_or_currency():
    charts = dashboard_charts(clean(exact_call_center()))
    dist = [c for c in charts if c["aggregation"] == "distribution"]
    assert dist
    for chart in dist:
        assert chart["value_format"] == "number"
        assert chart["axis_label"] == "Records"
        assert not chart["currency_symbol"]
    rate_dist = next(c for c in dist if c["measure"] == "Answer Rate")
    # Band labels still carry the percent scale.
    assert rate_dist["value_scale"] == 100.0
    assert rate_dist["band_unit"] == "%"


def test_html_pretty_filter_labels_and_mobile_collapsed():
    html = export_interactive_html(_hospital()).decode()
    data, script = _payload(html)
    assert data["config"]["columnLabels"]["treatment_cost"] == \
        "Treatment Cost"
    assert data["config"]["columnLabels"]["stay_days"] == "Stay Days"
    assert "prettyCol(c)" in script
    assert 'id="filterDetails"' in html
    assert 'matchMedia("(max-width:640px)")' in script
    assert "removeAttribute(\"open\")" in script
    assert data["config"]["kpiSpecs"]


def test_html_kpi_js_recomputes_filtered_rows():
    # Run the shipped evaluator in node on filtered rows: weather
    # keeps °C, stocks drop filtered-out symbols, call-center rates
    # reconcile from counts.
    html = export_interactive_html(
        clean(make_sample_stocks())).decode()
    data, script = _payload(html)
    helpers = script[script.index("function fmt("):
                     script.index("function renderCharts")]
    # Keep only the KPI evaluator + its formatting deps.
    keep = helpers[:helpers.index("function loadInitialState")] \
        + helpers[helpers.index("function kpiValues"):]
    js = ("const CFG=" + json.dumps(data["config"]) + ";\n"
          + keep + textwrap.dedent("""
        const rows=CFG.kpiSpecs.length?DATA_ROWS:[];
        """))
    js = js.replace("DATA_ROWS", json.dumps(data["rows"]))
    js += textwrap.dedent("""
      const beta=rows.filter(r=>r.symbol==="BETA");
      const cards=CFG.kpiSpecs.map(s=>evalKpi(s,beta)).filter(Boolean);
      console.log(cards.map(c=>c[0]+"="+c[1]).join(" | "));
      const all=CFG.kpiSpecs.map(s=>evalKpi(s,rows)).filter(Boolean);
      console.log(all.map(c=>c[0]+"="+c[1]).join(" | "));
    """)
    out = subprocess.run(["node", "-"], input=js, capture_output=True,
                         text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    filtered, unfiltered = out.stdout.strip().splitlines()
    assert "Latest Close — BETA=₹2,499" in filtered
    assert "ALPHA" not in filtered and "GAMMA" not in filtered
    assert "Distinct Symbols=1" in filtered
    assert "Latest Close — GAMMA=₹2,913" in unfiltered


def test_x_labels_subset_over_18_and_long_labels_rotate():
    html = export_interactive_html(clean(make_sample_sales())).decode()
    _, script = _payload(html)
    helpers = script[script.index("function fitLabel"):
                     script.index("function drawChart")]
    js = helpers + textwrap.dedent("""
      const ctx={font:"",measureText:t=>({width:String(t).length*7})};
      const months=Array.from({length:30},(_,i)=>"2025-"
        +String(i%12+1).padStart(2,"0"));
      let lay=xLabelLayout(ctx,months,20);
      console.log("stride",lay.stride,lay.mode,
        xLabelIndices(30,lay.stride).length,
        xLabelIndices(30,lay.stride).slice(-1)[0]);
      const long=["Cardiology and Cardiac Surgery",
                  "Orthopedics and Joint Replacement","Neurology"];
      lay=xLabelLayout(ctx,long,60);
      console.log("long",lay.mode,lay.padB);
      lay=xLabelLayout(ctx,["Headphones","Laptop"],51);
      console.log("mobile",lay.mode);
    """)
    out = subprocess.run(["node", "-e", js], capture_output=True,
                         text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    # 30 labels -> stride 3, ~11 shown, last index labelled.
    assert lines[0].startswith("stride 3")
    assert lines[0].endswith("29")
    # Long category labels rotate in full, never truncate.
    assert lines[1].startswith("long rotated")
    assert lines[2] == "mobile rotated"
    assert '"truncated"' not in script
