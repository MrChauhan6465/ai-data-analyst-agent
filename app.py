"""AI Data Analyst Agent — Streamlit app (two-page flow).

Run:  streamlit run app.py

Page 1 (Upload): ONLY agent information, how to upload, the uploader
and a Submit button. No insights, KPIs or charts here.
Page 2 (Dashboard): opened automatically after Submit. The agent has
analyzed the data and decided the KPIs and how many charts (typically
5-9) with a best-fit default type per chart (donut for share, bar for
ranking, line for time) plus a switcher on every chart. Dashboard
controls: theme, font, font color, text size, chart count. Bullet
insights (what is wrong / future / what to do), Q&A agent answering
with bullets + table + chart, and exports — single-file interactive
HTML dashboard first (filters visible, shareable), PDF/Excel second.
Technical details (model leaderboard, trace) stay in an Advanced
expander at the bottom of Page 2.
"""
import pandas as pd
import streamlit as st

try:
    import plotly.express as px  # noqa: F401  (presence check)
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from src.llm_qa import answer_question_smart, llm_available
from src.charts import (apply_chart_theme, available_chart_types,
                        build_chart, default_chart_type)
from src.dashboard import (apply_dashboard_filters, bullet_insights,
                           dashboard_filter_columns, dashboard_plan,
                           filter_banner_text, filter_scope_text)
from src.data_quality import data_quality
from src.forecast import forecast, forecast_measures, monthly_series
from src.html_dashboard import export_interactive_html
from src.ml_models import (anomaly_detection, detect_drivers,
                           ml_forecast_comparison)
from src.planner import AgentMemory, run_agent
from src.privacy import (PRIVACY_NOTICE, clear_data_session, clear_derived,
                         fingerprint)
from src.recommend import recommendations
from src.cleaning import (DATE_FORMATS, MISSING_CHOICES, clean_data,
                          validate_data)
from src.customer_analytics import industry_analytics
from src.chart_builder import DashboardLayout, builder_options, make_chart_spec
from src.report import build_report_data, export_excel, export_pdf
from src.analyzer import (clean, currency_symbol, format_number,
                          load_table, pretty_label, profile)
from src.rca import kpi_drop_rca
from src.sample_data import (make_sample_customers, make_sample_epidemic,
                             make_sample_sales, make_sample_stocks,
                             make_sample_survey, make_sample_tickets,
                             make_sample_weather)
from src.ui_style import (DEFAULT_TEXT_SIZE, FONT_COLOR_PRESETS, FONTS,
                          MAX_TEXT_SIZE, MIN_TEXT_SIZE, THEMES, build_css,
                          contrast_ratio, is_readable, resolve_font_color,
                          DashboardCustomization, image_data_uri)

BUILD_ID = "2026-12-25 final-label-table-currency-fixes"
st.set_page_config(page_title="AI Data Analyst Agent", layout="wide",
                   initial_sidebar_state="auto")
st.session_state.setdefault("page", "upload")

# ---------------- Sidebar: navigation + privacy only ----------------
with st.sidebar:
    st.header("🤖 AI Data Analyst")
    st.caption("Page 1: upload & submit\n\nPage 2: dashboard, Q&A, exports")
    st.caption(f"Build: {BUILD_ID}")
    if st.session_state.get("dashboard_df") is not None:
        if st.button("📊 Go to Dashboard (Page 2)", key="nav_dashboard"):
            st.session_state["page"] = "dashboard"
            st.rerun()
        if st.button("⬆️ Upload another file (Page 1)", key="nav_upload"):
            st.session_state["page"] = "upload"
            st.rerun()
    st.divider()
    st.header("🔒 Privacy")
    st.caption("Uploaded data stays in this session's memory only — "
               "never saved to disk/database, never logged.")
    st.button("🗑️ Clear my data", key="clear_data_btn",
              help="Wipe the uploaded file, agent memory, answers and "
                   "reports from this session immediately.",
              on_click=lambda: clear_data_session(st.session_state))

# Style values come from session state (set by Page-2 controls).
# Theme/font/size widgets only render inside Page 2's Customize
# expander, and Streamlit drops widget state for widgets not
# rendered on the current page — so Dark silently reverted to Light
# on Page 1 and after submitting a new dataset. Mirror every UI
# preference into a ui_* non-widget key (synced in the Customize
# expander, preserved by Clear-my-data) and restore the widget key
# from it before anything renders. Widget value wins when present
# (the user just changed it this rerun); the mirror is the fallback.
_UI_PREFS = {"theme": ("ui_theme", list(THEMES)),
             "font_name": ("ui_font_name", list(FONTS)),
             "font_color_preset": ("ui_font_color_preset",
                                   list(FONT_COLOR_PRESETS)),
             "chart_count_choice": ("ui_chart_count_choice", None)}
for _widget_key, (_mirror_key, _valid) in _UI_PREFS.items():
    if _widget_key not in st.session_state \
            and st.session_state.get(_mirror_key) is not None:
        _saved = st.session_state[_mirror_key]
        if _valid is None or _saved in _valid:
            st.session_state[_widget_key] = _saved
if "text_size" not in st.session_state \
        and st.session_state.get("ui_text_size") is not None:
    st.session_state["text_size"] = max(
        MIN_TEXT_SIZE, min(MAX_TEXT_SIZE,
                           int(st.session_state["ui_text_size"])))
theme_name = st.session_state.get("theme") \
    or st.session_state.get("ui_theme") or list(THEMES)[0]
if theme_name not in THEMES:
    theme_name = list(THEMES)[0]
font_name = st.session_state.get("font_name") \
    or st.session_state.get("ui_font_name") or list(FONTS)[0]
if font_name not in FONTS:
    font_name = list(FONTS)[0]
color_preset = st.session_state.get("font_color_preset") \
    or st.session_state.get("ui_font_color_preset") \
    or list(FONT_COLOR_PRESETS)[0]
if color_preset not in FONT_COLOR_PRESETS:
    color_preset = list(FONT_COLOR_PRESETS)[0]
custom_color = st.session_state.get(f"font_color_custom_{theme_name}") \
    or st.session_state.get(f"ui_font_color_custom_{theme_name}") \
    or st.session_state.get("font_color_custom")
text_size = st.session_state.get("text_size") \
    or st.session_state.get("ui_text_size") or DEFAULT_TEXT_SIZE
text_size = max(MIN_TEXT_SIZE, min(MAX_TEXT_SIZE, int(text_size)))
font_color = resolve_font_color(theme_name, color_preset, custom_color)
theme = THEMES[theme_name]
_customization = st.session_state.get("dashboard_customization")
if _customization is not None:
    # Current theme/font selections win over the saved customization
    # (title/logo/background image are kept). validated() drops stale
    # colors carried from the previous theme — e.g. Light's white
    # background must not survive switching to Dark.
    from dataclasses import replace as _dc_replace
    _effective_customization = _dc_replace(
        _customization, theme=theme_name, font=font_name,
        font_color=font_color, text_size=text_size).validated()
    st.markdown(_effective_customization.css(), unsafe_allow_html=True)
else:
    _effective_customization = DashboardCustomization(
        theme=theme_name, font=font_name, font_color=font_color,
        text_size=text_size).validated()
    st.markdown(build_css(theme_name, font_name, font_color, text_size),
                unsafe_allow_html=True)


def format_table(data, currency="", money_columns=None):
    """Display copy: Indian grouping, sensible precision, readable headers.

    Money/counts to whole units, percents/margins/scores to 0.1.
    Metric/value KPI tables get human labels + formatted values.
    ``currency`` + ``money_columns`` prefix forecast/anomaly value
    columns (predicted/lower/upper, actual/expected) whose names do
    not themselves say "sales"; money-named columns are inferred.
    Raw data is unchanged; this is display only.
    """
    _money_cols = {str(c).lower() for c in (money_columns or [])}
    _money_hints = ("sales", "profit", "revenue", "amount", "price",
                    "close", "open", "high", "low", "salary", "cost",
                    "fees")
    def _money(v):
        text = format_number(v)
        if not currency:
            return text
        return f"-{currency}{text[1:]}" if text.startswith("-") \
            else f"{currency}{text}"
    if data is None or data.empty:
        return data
    out = data.copy()
    if {"metric", "value"} <= set(out.columns):
        out["metric"] = out["metric"].map(lambda v: pretty_label(str(v)))
        def _fmt_metric_value(row):
            v = row["value"]
            if isinstance(v, bool) or v is None:
                return "" if v is None else str(v)
            if isinstance(v, (int, float)):
                name = str(row["metric"]).lower()
                if any(h in name for h in ("pct","percent","rate","%")):
                    return f"{float(v):.1f}%"
                if currency and any(h in name for h in _money_hints):
                    return _money(v)
                return format_number(v)
            return str(v)
        out["value"] = out.apply(_fmt_metric_value, axis=1)
    original = list(out.columns)
    out.columns = [pretty_label(c) if c != "value" else "Value"
                   for c in out.columns]
    for orig, col in zip(original, out.columns):
        if currency and str(orig).lower() in _money_cols and \
                out[col].dtype.kind in "fciu":
            # Forecast/anomaly values may be int dtype; money prefix
            # must not depend on float dtype.
            out[col] = out[col].apply(
                lambda v: _money(v) if v == v else "")
        elif out[col].dtype.kind in "fc":
            name = str(orig).lower()
            if "score" in name:
                out[col] = out[col].apply(
                    lambda v: f"{float(v):.1f}" if v == v else "")
            elif any(h in name for h in ("percent", "pct", "margin",
                                         "discount", "mape")):
                out[col] = out[col].apply(
                    lambda v: f"{float(v):.1f}" if v == v else "")
            elif currency and (name in _money_cols or any(
                    h in name for h in _money_hints)):
                out[col] = out[col].apply(
                    lambda v: _money(v) if v == v else "")
            else:
                out[col] = out[col].apply(
                    lambda v: format_number(v) if v == v else "")
        elif str(out[col].dtype).startswith("datetime"):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out


def render_scope():
    """Per-section filter scope line (truthful filtered row count).

    Every dashboard section calls this so no stakeholder reads a
    filtered number as whole-file, whichever section they land on.
    """
    scope = st.session_state.get("dash_filter_scope")
    if scope:
        st.caption(scope)


def render_switchable(data, x, y, kind, key, title="", purpose=None,
                      default=None, axis_label=None, value_format="number",
                      currency=""):
    """Chart-type selector (best-fit default) + chart/table, same data."""
    options = available_chart_types(kind)
    if value_format == "percent" or purpose == "ranking":
        # Margin/rate/average rankings are not parts of a whole:
        # no pie/donut (slices would imply a meaningless share).
        options = [o for o in options if o not in ("Pie", "Donut")]
    chosen_default = default or default_chart_type(
        kind, data=data, x=x, y=y, purpose=purpose)
    if chosen_default not in options:
        chosen_default = options[0]
    chart_type = st.selectbox("Chart type", options,
                              index=options.index(chosen_default), key=key)
    if chart_type == "Table" or not HAS_PLOTLY:
        if not HAS_PLOTLY and chart_type != "Table":
            st.caption("Plotly not installed — showing table. "
                       "Install requirements.txt for charts.")
        st.dataframe(format_table(data), width="stretch", hide_index=True)
        return chart_type
    try:
        # No in-chart title: the heading above the chart already says it.
        fig = build_chart(data, x, y, chart_type, title="",
                          axis_label=axis_label, value_format=value_format,
                          currency=currency)
    except ValueError as exc:  # e.g. pie with negative values
        st.warning(str(exc))
        fig = build_chart(data, x, y, "Bar", title="",
                          axis_label=axis_label, value_format=value_format,
                          currency=currency)
    _bg = _effective_customization.resolved_background
    apply_chart_theme(fig, template=theme["plotly"], background=_bg,
                      font_color=font_color,
                      font_family=FONTS[font_name], text_size=text_size)
    st.plotly_chart(fig, width="stretch", key=f"{key}_plotly")
    return chart_type


def render_answer(ans, chart_key, currency=""):
    """Proper Q&A format: answer bullets + table + chart/graph."""
    st.markdown("#### 🤖 Agent answer")
    if getattr(ans, "source", "rule") == "llm":
        st.caption("Answered via LLM question translation + Pandas "
                   "calculation (numbers from your data).")
    bullets = getattr(ans, "bullets", None) or [ans.text]
    for bullet in bullets:
        st.write("•", bullet)
    if ans.table is not None and not ans.table.empty:
        st.dataframe(format_table(ans.table), width="stretch", hide_index=True)
    chart = ans.chart or {}
    chart_table = getattr(ans, "chart_table", None)
    if chart_table is None or chart_table.empty:
        chart_table = ans.table
    if chart.get("type") in ("bar", "line") and chart_table is not None \
            and not chart_table.empty \
            and chart.get("x") in chart_table.columns:
        if chart.get("y") == "contribution_points":
            kind = "contribution"
        else:
            kind = "category" if chart["type"] == "bar" else "trend"
        _y = chart.get("y")
        _agg = getattr(getattr(ans, "intent", None), "aggregation", "")
        _is_pct = _agg in ("margin", "share") or (
            isinstance(_y, str) and any(
                h in _y.lower() for h in ("margin", "percent", "pct", "share")))
        _purpose = chart.get("purpose") or ("ranking" if _is_pct else None)
        render_switchable(chart_table, chart["x"], _y, kind,
                          key=chart_key, title=chart.get("title", ""),
                          purpose=_purpose,
                          default=("Bar" if (_is_pct or _purpose == "ranking")
                                   and kind == "category" else None),
                          value_format="percent" if _is_pct else "number",
                          currency="" if _is_pct else currency)



def _money_symbol(df, measure):
    """Currency symbol only for money measures in a stated currency."""
    if any(h in str(measure or "").lower() for h in
           ("sales", "profit", "revenue", "amount", "price", "close",
            "open", "high", "low", "salary", "cost", "fees")):
        return currency_symbol(df)
    return ""


def render_forecast_result(fc, chart_key, symbol=""):
    """Period total/average + monthly table + interval chart."""
    if not fc.get("ok"):
        st.warning(fc.get("reason") or "Forecast is not possible.")
        return
    word = fc.get("period_word") or ("average" if fc.get("aggregation") != "sum" else "total")
    label = pretty_label(fc.get("measure"))
    cols = st.columns(3)
    cols[0].metric(f"{label} predicted {word} — {fc.get('period_label')}",
                   f"{symbol}{format_number(fc.get('total_predicted'))}")
    cols[1].metric("Plan range (lower)",
                   f"{symbol}{format_number(fc.get('total_lower'))}")
    cols[2].metric("Plan range (upper)",
                   f"{symbol}{format_number(fc.get('total_upper'))}")
    st.caption(f"Model: **{fc.get('model', fc.get('method'))}**. "
               "Use the lower–upper interval for planning, not one "
               f"exact number. {fc.get('limits') or ''}")
    st.dataframe(format_table(fc["forecast"], currency=symbol,
                              money_columns=("predicted", "lower",
                                             "upper")),
                 width="stretch", hide_index=True)
    if fc.get("aggregation_note"):
        st.caption(fc["aggregation_note"])
    _eb = fc.get("entity_breakdown")
    if _eb is not None and not getattr(_eb, "empty", True):
        st.caption("Per-entity forecast — headline above reconciles to these rows:")
        st.dataframe(format_table(_eb, currency=symbol,
                                  money_columns=("predicted", "lower",
                                                 "upper", "actual")),
                     width="stretch", hide_index=True)
    hist = fc["history"].copy()
    hist["month"] = hist["month"].dt.strftime("%Y-%m")
    combined = hist.rename(columns={"value": "actual"})[
        ["month", "actual"]].merge(
            fc["forecast"][["month", "predicted", "lower", "upper"]],
            on="month", how="outer")
    render_switchable(combined, "month",
                      ["actual", "predicted", "lower", "upper"],
                      "forecast", key=chart_key,
                      title="Actual vs predicted (interval band)",
                      currency=symbol)


# ============================================================ Page 1
def page_upload():
    """Page 1: explain, collect one dataset, then hand it to Page 2.

    Keeping upload separate from results stops half-finished controls
    and dashboard widgets competing for space, especially on a phone.
    """
    st.title("🤖 AI Data Analyst Agent")
    st.subheader("What this agent does")
    st.write(
        "Upload your Excel/CSV data and submit. The agent then opens a "
        "dashboard page where it has already analyzed your data: KPI "
        "cards, the right number of charts in the chart type that suits "
        "each breakdown (donut for share, bar for ranking, line for "
        "time — switchable), bullet insights on what is wrong, future "
        "prediction, and what to do next (for example, if SLA is "
        "dropping, how to increase and manage it). You can also ask "
        "questions in English or Hindi/Hinglish and export a shareable "
        "interactive HTML dashboard, PDF, or Excel report.")
    st.subheader("How to upload your data")
    st.write(
        "1. File type: **Excel (.xlsx/.xls) or CSV only**, one table, "
        "first row = column names.\n"
        "2. Useful columns: a date column, numeric measures (sales, "
        "profit, quantity, SLA %...), and category columns (product, "
        "region, salesperson, category, payment method...). The agent "
        "decides KPIs and charts from whatever columns you have.\n"
        "3. Choose the file below (or pick synthetic sample data), "
        "then press **Submit & open dashboard**.\n"
        "4. Privacy: the file stays in this session's memory only — "
        "never saved to disk or a database, never logged.")
    with st.expander("🔒 Privacy — how your data is handled"):
        st.write(PRIVACY_NOTICE)

    uploaded = st.file_uploader(
        "Upload Excel (.xlsx) or CSV", type=["csv", "xlsx", "xls"],
        key=f"uploader_{st.session_state.get('uploader_nonce', 0)}",
        help="Session memory only. Nothing is written to disk or a database.")
    sample_kind = st.selectbox(
        "Or use synthetic sample data",
        ["None — upload only", "Sales sample",
         "Customer RFM/churn sample",
         "Ticket RCA sample (97% → 90% drop)",
         "Epidemic (COVID-like) sample", "Stocks OHLCV sample",
         "Weather sample", "Survey sample"],
        index=0, key="sample_kind")

    if st.button("🚀 Submit & open dashboard", key="submit_btn",
                 type="primary"):
        if uploaded is not None:
            raw = uploaded.getvalue()  # session memory; never on disk
            fp = fingerprint(raw, uploaded.name)
            clear_derived(st.session_state)
            try:
                df = clean(load_table(raw, uploaded.name))
            except Exception as exc:  # unreadable file: stay on Page 1
                st.error(f"Could not read that file: {exc}")
                return
            st.session_state["uploaded_fingerprint"] = fp
            st.session_state["dashboard_df"] = df
            st.session_state["dashboard_name"] = uploaded.name
        elif sample_kind.startswith("Sales"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_sales())
            st.session_state["dashboard_name"] = "Synthetic sales sample"
        elif sample_kind.startswith("Customer"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_customers())
            st.session_state["dashboard_name"] = \
                "Synthetic customer RFM/churn sample"
        elif sample_kind.startswith("Epidemic"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_epidemic())
            st.session_state["dashboard_name"] = \
                "Synthetic epidemic sample"
        elif sample_kind.startswith("Stocks"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_stocks())
            st.session_state["dashboard_name"] = "Synthetic stocks sample"
        elif sample_kind.startswith("Weather"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_weather())
            st.session_state["dashboard_name"] = "Synthetic weather sample"
        elif sample_kind.startswith("Survey"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_survey())
            st.session_state["dashboard_name"] = "Synthetic survey sample"
        elif sample_kind.startswith("Ticket"):
            clear_derived(st.session_state)
            st.session_state.pop("uploaded_fingerprint", None)
            st.session_state["dashboard_df"] = clean(make_sample_tickets())
            st.session_state["dashboard_name"] = "Synthetic ticket RCA sample"
        else:
            st.warning("Please choose a file (or sample data) first, "
                       "then submit.")
            return
        st.session_state["page"] = "dashboard"
        st.rerun()

    if st.session_state.get("dashboard_df") is not None:
        st.info(f"Already submitted: {st.session_state.get('dashboard_name')} "
                "— use the sidebar to open the dashboard, or submit a "
                "new file above.")


# ============================================================ Page 2
def page_dashboard():
    """Page 2: render the analysed dataset and every follow-up tool.

    This is intentionally the composition layer only: calculations
    live in src/ so they can be tested without Streamlit.
    """
    df = st.session_state.get("dashboard_df")
    if df is None:
        st.info("No data submitted yet — go to Page 1 and upload first.")
        if st.button("⬆️ Go to Upload (Page 1)", key="goto_upload"):
            st.session_state["page"] = "upload"
            st.rerun()
        return

    _cust = st.session_state.get("dashboard_customization") \
        or DashboardCustomization()
    if _cust.logo_data_uri:
        st.markdown(
            f'<img src="{_cust.logo_data_uri}" alt="logo" '
            'style="max-height:72px;max-width:240px">',
            unsafe_allow_html=True)
    st.title(f"📊 {_cust.title}")
    if _cust.subtitle:
        st.caption(_cust.subtitle)
    _prof = profile(df)
    _date_text = ""
    if _prof.date_cols:
        _dates = df[_prof.date_cols[0]].dropna()
        if len(_dates):
            _date_text = (f" · {_dates.min().date()} to "
                          f"{_dates.max().date()}")
    st.caption(f"Data: {st.session_state.get('dashboard_name', 'uploaded file')} "
               f"· {format_number(len(df))} rows · "
               f"{len(df.columns)} columns{_date_text}")
    if any("(derived)" in c for c in df.columns):
        st.caption("* Sales/Profit calculated from price × quantity "
                   "(minus discount/cost) because the file had no "
                   "sales column.")

    # ---- Data cleaning & validation (explicit choices, reversible)
    with st.expander("🧹 Data cleaning & validation — missing, duplicates, outliers, types"):
        st.caption("Best practice: nothing is deleted by default. "
                   "Defaults keep every row/column; drop happens only "
                   "where you explicitly choose it. Every change is "
                   "audited and Undo restores the exact original.")
        _validation = validate_data(df)
        st.write(_validation["summary"])
        st.dataframe(format_table(_validation["table"]), width="stretch", hide_index=True)
        _missing_labels = {
            "keep": "Keep as missing",
            "impute_median": "Impute median",
            "impute_mean": "Impute mean",
            "impute_mode": "Impute mode (most common)",
            "impute_unknown": "Impute 'Unknown'",
            "ffill": "Forward-fill (previous row)",
            "bfill": "Backward-fill (next row)",
            "interpolate": "Interpolate (between neighbours)",
            "flag": "Flag only (add was-missing column)",
            "drop_rows": "⚠️ Drop rows missing this column",
            "drop_column": "⚠️ Drop this column"}
        _cc1, _cc2, _cc3 = st.columns(3)
        with _cc1:
            _missing_choice = st.selectbox(
                "Missing values (global default)", list(MISSING_CHOICES),
                format_func=lambda x: _missing_labels[x],
                key="clean_missing_choice")
            _date_format_choice = st.selectbox(
                "Date format", list(DATE_FORMATS),
                format_func=lambda x: "Auto-detect" if x == "auto" else x,
                key="clean_date_format",
                help="Auto detects ISO, DD/MM/YYYY, Excel serials, "
                     "epoch, mixed formats. Ambiguous day/month is "
                     "flagged in validation above.")
            _dayfirst_choice = st.selectbox(
                "Ambiguous dates (01/02/2026)",
                ["Day first (01 Feb)", "Month first (Jan 02)"],
                key="clean_dayfirst")
        with _cc2:
            _dup_choice = st.selectbox(
                "Duplicate rows",
                ["keep", "flag", "drop_exact", "drop_keep_last"],
                format_func=lambda x: {
                    "keep": "Keep duplicates (default)",
                    "flag": "Flag duplicates (no delete)",
                    "drop_exact": "⚠️ Drop exact duplicates (keep first)",
                    "drop_keep_last": "⚠️ Drop duplicates (keep last)"}[x],
                key="clean_dup_choice")
            _add_date_parts = st.checkbox(
                "Add date parts (year/month/day/weekday/quarter)",
                key="clean_date_parts")
        with _cc3:
            _out_choice = st.selectbox(
                "Outliers", ["keep", "flag", "cap", "drop"],
                format_func=lambda x: {
                    "keep": "Keep outliers (default)",
                    "flag": "Flag outliers (no delete)",
                    "cap": "Cap (winsorise to valid bounds)",
                    "drop": "⚠️ Drop outlier rows"}[x],
                key="clean_outlier_choice")
            _out_method = st.selectbox(
                "Outlier method", ["iqr", "mad", "zscore"],
                format_func=lambda x: {
                    "iqr": "IQR fences (robust)",
                    "mad": "MAD (very robust)",
                    "zscore": "Z-score ±3 (normal data)"}[x],
                key="clean_outlier_method")
        # Per-column missing strategy, defaulting to the recommendation.
        _per_column = {}
        _missing_cols = [c for c in df.columns
                         if _validation["recommendations"][c]["missing"]]
        if _missing_cols:
            st.markdown("**Missing strategy by column** "
                        "(recommended pre-selected — change any column)")
            _pcols = st.columns(min(len(_missing_cols), 3))
            for _i, _col in enumerate(_missing_cols):
                _rec = _validation["recommendations"][_col]
                with _pcols[_i % len(_pcols)]:
                    _per_column[_col] = st.selectbox(
                        f"{pretty_label(_col)} "
                        f"({_rec['missing_pct']:.0f}% missing, "
                        f"{_rec['inferred_type']})",
                        list(MISSING_CHOICES),
                        index=list(MISSING_CHOICES).index(_rec["strategy"]),
                        format_func=lambda x: _missing_labels[x],
                        key=f"clean_missing_col_{_col}",
                        help=f"Recommended: {_rec['strategy']} — "
                             f"{_rec['reason']}")
        _apply_col, _undo_col = st.columns(2)
        if _apply_col.button("Apply cleaning choices", key="apply_cleaning",
                             type="primary"):
            _history = st.session_state.setdefault("cleaning_history", [])
            _history.append(df.copy(deep=True))
            del _history[:-5]  # keep last 5 undo steps, session only
            _result = clean_data(
                df, missing=_missing_choice, duplicates=_dup_choice,
                outliers=_out_choice, outlier_method=_out_method,
                per_column_missing=_per_column,
                date_format=_date_format_choice,
                dayfirst=_dayfirst_choice.startswith("Day"),
                add_date_parts_flag=_add_date_parts)
            st.session_state["dashboard_df"] = _result["df"]
            st.session_state["cleaning_audit"] = _result["audit"]
            st.session_state["cleaning_comparison"] = _result["comparison"]
            st.session_state["cleaning_summary"] = _result["summary"]
            st.session_state["cleaning_change_log"] = _result["change_log"]
            for _k in ("qa_answer", "qa_question_text", "qa_needs_recompute",
                       "agent_run", "report_html",
                       "report_pdf", "report_excel", "export_key"):
                st.session_state.pop(_k, None)
            st.rerun()
        if st.session_state.get("cleaning_history"):
            if _undo_col.button("↩️ Undo last cleaning (restore original)",
                                key="undo_cleaning"):
                st.session_state["dashboard_df"] = \
                    st.session_state["cleaning_history"].pop()
                st.session_state["cleaning_summary"] = (
                    "Cleaning undone — exact original data restored.")
                for _k in ("cleaning_audit", "cleaning_comparison",
                           "cleaning_change_log", "qa_answer", "qa_question_text",
                           "qa_needs_recompute",
                           "agent_run", "report_html", "report_pdf",
                           "report_excel", "export_key"):
                    st.session_state.pop(_k, None)
                st.rerun()
        if st.session_state.get("cleaning_summary"):
            st.success(st.session_state["cleaning_summary"])
            if st.session_state.get("cleaning_comparison") is not None:
                st.markdown("**Before / after**")
                st.dataframe(format_table(st.session_state["cleaning_comparison"]),
                             width="stretch", hide_index=True)
                st.markdown("**Audit log (every change, reversible)**")
                st.dataframe(format_table(st.session_state["cleaning_audit"]),
                             width="stretch", hide_index=True)
            _change_log = st.session_state.get("cleaning_change_log")
            if _change_log is not None and not _change_log.empty:
                with st.expander("Cell-level change log (before → after)"):
                    st.dataframe(format_table(_change_log.head(500)),
                                 width="stretch", hide_index=True)

    # ---- Dashboard filters (apply to KPIs/charts/insights/Q&A/exports)
    # Selections are mirrored into non-widget session keys: Streamlit
    # drops widget state for widgets not rendered, so without this a
    # Page 2 -> Page 1 -> Page 2 switch (or a row-count change after
    # cleaning, which used to change the widget key) reset filters.
    _filter_cols = dashboard_filter_columns(df)
    # Identity is name+fingerprint ONLY: cleaning adds flag/date-part
    # columns, and including columns here silently reset filters.
    _dataset_id = (st.session_state.get("dashboard_name"),
                   st.session_state.get("uploaded_fingerprint"))
    if st.session_state.get("dash_filter_dataset") != _dataset_id:
        st.session_state["dash_filter_dataset"] = _dataset_id
        st.session_state["dash_filter_selections"] = {}
        st.session_state.pop("dash_filter_date_range", None)
        st.session_state["builder_filter_selections"] = {}
    _persisted = dict(st.session_state.get("dash_filter_selections") or {})
    _selections = {}
    _date_range = None
    with st.expander("🔎 Filters — narrow the dashboard", expanded=False):
        if _filter_cols:
            _fcols = st.columns(min(len(_filter_cols), 2))
            for _i, _col in enumerate(_filter_cols):
                _options = sorted(df[_col].dropna().astype(str).unique())
                _default = [v for v in _persisted.get(_col, [])
                            if v in _options]
                with _fcols[_i % len(_fcols)]:
                    _picked = st.multiselect(
                        pretty_label(_col), _options, default=_default,
                        key=f"dash_filter_{_col}",
                        help="Empty = all values")
                if _picked:
                    _selections[_col] = _picked
                    _persisted[_col] = list(_picked)
                else:
                    _persisted.pop(_col, None)
        if _prof.date_cols:
            _dcol = _prof.date_cols[0]
            _dmin, _dmax = df[_dcol].min(), df[_dcol].max()
            _saved_range = st.session_state.get("dash_filter_date_range")
            _default_range = (_dmin.date(), _dmax.date())
            if _saved_range and len(_saved_range) == 2:
                _default_range = (max(_saved_range[0], _dmin.date()),
                                  min(_saved_range[1], _dmax.date()))
            _range = st.date_input(
                "Date range", value=_default_range,
                min_value=_dmin.date(), max_value=_dmax.date(),
                key="dash_filter_dates")
            if isinstance(_range, (list, tuple)) and len(_range) == 2:
                _date_range = tuple(_range)
                st.session_state["dash_filter_date_range"] = _date_range
        if not _filter_cols and not _prof.date_cols:
            st.caption("No filterable category/date columns in this file.")
    st.session_state["dash_filter_selections"] = _persisted
    _full_range = None
    if _prof.date_cols:
        _d = df[_prof.date_cols[0]].dropna()
        if len(_d):
            _full_range = (_d.min().date(), _d.max().date())
    # Filter FIRST, then banner/scope with the filtered count.
    # Computing the banner with len(df) as both total and shown was
    # the "Scope: showing 600 of 600" bug under an active filter.
    _total_rows = len(df)
    _filtered_df = apply_dashboard_filters(df, _selections, _date_range) \
        if (_selections or _date_range) else df
    _banner = filter_banner_text(_total_rows, len(_filtered_df),
                                 _selections, _date_range, _full_range)
    _filter_sig = (tuple(sorted((c, tuple(map(str, v)))
                                for c, v in _selections.items())),
                   str(_date_range) if _banner else "all")
    if st.session_state.get("dash_filter_signature") != _filter_sig:
        # Answers/forecasts computed on other rows must not linger.
        if "dash_filter_signature" in st.session_state:
            for _k in ("agent_run", "report_html",
                       "report_pdf", "report_excel"):
                st.session_state.pop(_k, None)
            if st.session_state.get("qa_question_text"):
                st.session_state["qa_needs_recompute"] = True
        st.session_state["dash_filter_signature"] = _filter_sig
    st.session_state["dash_filter_banner"] = _banner
    st.session_state["dash_filter_scope"] = filter_scope_text(
        _total_rows, len(_filtered_df), _selections, _date_range,
        _full_range)
    _unfiltered_df = df
    if _banner:
        st.info(_banner)
        if _filtered_df.empty:
            st.warning("No rows match these filters. Clear a filter "
                       "above to see the dashboard again.")
            return
        df = _filtered_df

    # ---- Dashboard customization: name/title, logo, background image,
    # theme, colors, font, text size, chart count (saved + exported)
    with st.expander("🎨 Customize dashboard — title, logo, background, "
                     "theme, colors, font", expanded=False):
        _cust = st.session_state.get("dashboard_customization") \
            or DashboardCustomization()
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _title = st.text_input("Dashboard name / title",
                                   value=_cust.title, key="cust_title")
            _subtitle = st.text_input("Subtitle (optional)",
                                      value=_cust.subtitle,
                                      key="cust_subtitle")
            st.selectbox("Background theme", list(THEMES), key="theme")
            st.selectbox("Font", list(FONTS), key="font_name")
        with c2:
            st.selectbox("Font color", list(FONT_COLOR_PRESETS),
                         key="font_color_preset")
            if FONT_COLOR_PRESETS[st.session_state.get(
                    "font_color_preset", list(FONT_COLOR_PRESETS)[0])] == "custom":
                st.color_picker("Pick font color", theme["text"],
                                key=f"font_color_custom_{theme_name}")
            # Picker keys include the theme so switching to Dark
            # resets the background picker to Dark's background
            # instead of carrying Light's white over (white bg +
            # light Dark-theme text = invisible dashboard).
            _accent = st.color_picker(
                "Accent color",
                _effective_customization.resolved_accent,
                key=f"cust_accent_{theme_name}")
            _bg_color = st.color_picker(
                "Background color",
                _effective_customization.resolved_background,
                key=f"cust_bg_color_{theme_name}")
        with c3:
            st.slider("Text size", MIN_TEXT_SIZE, MAX_TEXT_SIZE,
                      DEFAULT_TEXT_SIZE, key="text_size")
            chart_choice = st.selectbox(
                "How many charts?",
                ["Auto (agent decides)", "4", "5", "6", "7", "8", "10", "12"],
                key="chart_count_choice")
        with c4:
            _logo_file = st.file_uploader(
                "Logo image (PNG/JPG/WEBP, max 2 MB)",
                type=["png", "jpg", "jpeg", "webp", "gif"],
                key="cust_logo_upload",
                help="Streamlit allows 50 MB uploads generally; logo/background images are capped at 2 MB so exports stay light.")
            _bg_file = st.file_uploader(
                "Background image (PNG/JPG/WEBP, max 2 MB)",
                type=["png", "jpg", "jpeg", "webp", "gif"],
                key="cust_bg_upload",
                help="Streamlit allows 50 MB uploads generally; logo/background images are capped at 2 MB so exports stay light.")
            _clear_images = st.checkbox("Remove logo/background image",
                                        key="cust_clear_images")
        # Mirror UI prefs into ui_* keys every render (not only on
        # Apply): theme/font/size apply instantly on select, so the
        # mirror must too, or Page 1 / a new dataset reverts them.
        for _widget_key, (_mirror_key, _valid) in _UI_PREFS.items():
            if st.session_state.get(_widget_key) is not None:
                st.session_state[_mirror_key] = \
                    st.session_state[_widget_key]
        if st.session_state.get("text_size") is not None:
            st.session_state["ui_text_size"] = \
                st.session_state["text_size"]
        _custom_key = f"font_color_custom_{theme_name}"
        if st.session_state.get(_custom_key):
            st.session_state[f"ui_{_custom_key}"] = \
                st.session_state[_custom_key]
        if st.button("Apply customization", key="apply_customization",
                     type="primary"):
            try:
                _new = DashboardCustomization(
                    title=_title, subtitle=_subtitle,
                    theme=st.session_state.get("theme", "Light"),
                    font=st.session_state.get("font_name", "Default (sans)"),
                    font_color=font_color, accent_color=_accent,
                    background_color=_bg_color,
                    text_size=st.session_state.get("text_size",
                                                   DEFAULT_TEXT_SIZE),
                    logo_data_uri="" if _clear_images else _cust.logo_data_uri,
                    background_image_data_uri=(
                        "" if _clear_images
                        else _cust.background_image_data_uri))
                if _logo_file is not None:
                    _new.logo_data_uri = image_data_uri(
                        _logo_file.getvalue(), _logo_file.name)
                if _bg_file is not None:
                    _new.background_image_data_uri = image_data_uri(
                        _bg_file.getvalue(), _bg_file.name)
                st.session_state["dashboard_customization"] = _new.validated()
                st.success("Customization applied — included in exports.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        _warn = _effective_customization.readability_warning()
        if _warn:
            st.warning("⚠️ " + _warn)
    if not is_readable(font_color, theme["bg"]):
        st.warning(f"⚠️ Font color {font_color} on {theme_name} background "
                   f"is hard to read (contrast "
                   f"{contrast_ratio(font_color, theme['bg'])}:1). Pick a "
                   "darker/lighter font color or 'Auto (match theme)'.")
    chart_count = (None if chart_choice.startswith("Auto")
                   else int(chart_choice))

    plan = dashboard_plan(df, chart_count=chart_count)
    st.caption(plan["note"])
    with st.expander("📖 Definitions — row grain, formulas, currency, "
                     "weighted discount"):
        for line in plan.get("definitions", []):
            st.write("•", line)

    # ---- KPI cards (decided from the data)
    st.subheader("📌 Key numbers")
    render_scope()
    cards = plan["kpis"]
    # Max 3 KPI cards per row: 6 across truncates labels such as
    # "Weighted avg discount" / "Total Sales (derived)".
    for _start in range(0, len(cards), 3):
        _row = cards[_start:_start + 3]
        cols = st.columns(len(_row))
        for col, card in zip(cols, _row):
            col.metric(card["label"], card["value"],
                       help=card.get("help"))

    # ---- Forecast selection (any numeric measure, 1-12 months).
    # Validated early so bullets/exports use the same selection.
    _fc_options = forecast_measures(df)
    if st.session_state.get("forecast_measure") not in _fc_options:
        st.session_state["forecast_measure"] = _fc_options[0] \
            if _fc_options else None
    horizon = max(1, min(12, int(st.session_state.get(
        "forecast_months", 3))))
    fc_measure = st.session_state.get("forecast_measure")

    # ---- Bullet insights: wrong / future / actions
    bullets = bullet_insights(df, horizon=horizon, measure=fc_measure)
    st.subheader("💡 Insights")
    render_scope()
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown("**⚠️ What is wrong**")
        for line in bullets["wrong"]:
            st.write("•", line)
    with b2:
        st.markdown("**🔮 Future insights**")
        for line in bullets["future"]:
            st.write("•", line)
    with b3:
        st.markdown("**✅ What to do**")
        for line in bullets["actions"]:
            st.write("•", line)
    with st.expander("Key numbers behind these insights"):
        for line in bullets["key"]:
            st.write("•", line)

    # ---- Charts: count/type decided from data, switcher on each
    st.subheader(f"📈 Charts ({plan['chart_count']})")
    render_scope()
    charts = plan["charts"]
    for i in range(0, len(charts), 2):
        row = st.columns(2)
        for j, spec in enumerate(charts[i:i + 2]):
            with row[j]:
                st.markdown(f"**{spec['title']}**")
                st.caption(spec.get("subtitle") or spec["reason"])
                render_switchable(spec["data"], spec["x"], spec["y"],
                                  spec["kind"], key=f"chart_dash_{i + j}",
                                  title=spec["title"],
                                  purpose=spec["purpose"],
                                  default=spec["default_chart"],
                                  axis_label=spec.get("axis_label"),
                                  value_format=spec.get("value_format",
                                                        "number"),
                                  currency=spec.get("currency_symbol", ""))

    # ---- Custom dashboard / chart builder (user picks everything)
    st.subheader("🛠️ Custom chart builder — your dashboard, your charts")
    render_scope()
    _opts = builder_options(df)
    if "custom_layout" not in st.session_state:
        st.session_state["custom_layout"] = DashboardLayout()
    _layout = st.session_state["custom_layout"]
    with st.expander("➕ Add a chart (measure, breakdown, type, filters)",
                     expanded=not _layout.charts):
        _b1, _b2, _b3, _b4 = st.columns(4)
        with _b1:
            _b_measure = st.selectbox(
                "Measure", _opts["measures"] or ["(count only)"],
                index=(_opts["measures"].index(_opts["default_measure"])
                       if _opts["default_measure"] in _opts["measures"] else 0),
                format_func=pretty_label, key="builder_measure")
            # Kind-correct aggregation default per measure (mean for
            # temperature/satisfaction, last/latest for close and
            # cumulative, sum only for flows). Reset when the measure
            # changes; a manual choice for the same measure sticks.
            _default_agg = _opts.get("default_aggregations", {}).get(
                _b_measure, _opts.get("default_aggregation", "sum"))
            if st.session_state.get("builder_agg_for_measure") \
                    != _b_measure:
                st.session_state["builder_agg"] = _default_agg
                st.session_state["builder_agg_for_measure"] = _b_measure
            _b_agg = st.selectbox(
                "Aggregation", _opts["aggregations"],
                key="builder_agg",
                help="Default fits the measure: average for levels/"
                     "rates, latest for close/cumulative, total only "
                     "for flows like sales.")
        with _b2:
            _b_break = st.selectbox("Breakdown by", _opts["breakdowns"],
                                    format_func=pretty_label,
                                    key="builder_breakdown") \
                if _opts["breakdowns"] else None
            _b_top = st.slider("Top N groups", 3, 30, 10, key="builder_topn")
        with _b3:
            _b_type = st.selectbox("Chart type", _opts["chart_types"],
                                   key="builder_type")
            _b_title = st.text_input("Chart title (optional)",
                                     key="builder_title")
        with _b4:
            _b_filters = {}
            _b_persisted = dict(
                st.session_state.get("builder_filter_selections") or {})
            for _fc in _opts["filter_columns"][:3]:
                _b_options = sorted(df[_fc].dropna().astype(str).unique())
                _picked = st.multiselect(
                    f"Filter {pretty_label(_fc)}", _b_options,
                    default=[v for v in _b_persisted.get(_fc, [])
                             if v in _b_options],
                    key=f"builder_filter_{_fc}",
                    help="Empty = all values")
                if _picked:
                    _b_filters[_fc] = _picked
                    _b_persisted[_fc] = list(_picked)
                else:
                    _b_persisted.pop(_fc, None)
            st.session_state["builder_filter_selections"] = _b_persisted
        if st.button("➕ Add chart to my dashboard", key="builder_add",
                     type="primary"):
            _spec = make_chart_spec(
                df, None if _b_agg == "count" else _b_measure, _b_break,
                chart_type=_b_type, aggregation=_b_agg, top_n=_b_top,
                filters=_b_filters, title=_b_title.strip() or None)
            if not _spec.get("ok"):
                st.warning(_spec["reason"])
            else:
                _res = _layout.add(_spec)
                st.success(f"Chart {_res['action']} — your dashboard now "
                           f"has {_res['count']} custom chart(s). Layout "
                           "is saved in this session and included in exports.")
                st.rerun()
    if _layout.charts:
        # Recompute against the currently filtered df — a chart added
        # before a filter change must not keep showing old numbers.
        _layout.refresh(df)
        st.caption(f"Your custom dashboard: {len(_layout.charts)} chart(s), "
                   "saved in session + exports. Remove/reorder below.")
        for _i, _spec in enumerate(list(_layout.charts)):
            st.markdown(f"**{_i + 1}. {_spec['title']}**")
            if _spec.get("subtitle"):
                st.caption(_spec["subtitle"])
            if _spec["filters"]:
                st.caption("Filters: " + ", ".join(
                    f"{pretty_label(k)} = {', '.join(v)}"
                    for k, v in _spec["filters"].items()))
            if not _spec.get("ok", True):
                st.warning("No data for this chart under the current "
                           f"filters: {_spec.get('stale_reason', '')} "
                           "Clear a filter to bring it back.")
            else:
                render_switchable(_spec["data"], _spec["x"], _spec["y"],
                                  _spec["kind"], key=f"custom_chart_{_i}",
                                  title=_spec["title"],
                                  default=_spec["chart_type"],
                                  axis_label=_spec.get("axis_label"),
                                  currency=_spec.get("currency_symbol", ""))
            _r1, _r2, _r3, _r4 = st.columns(4)
            if _r1.button("⬆️ Move up", key=f"custom_up_{_i}"):
                _layout.move(_i, -1); st.rerun()
            if _r2.button("⬇️ Move down", key=f"custom_down_{_i}"):
                _layout.move(_i, 1); st.rerun()
            if _r3.button("🗑️ Remove chart", key=f"custom_remove_{_i}"):
                _layout.remove(_i); st.rerun()
            if _i == 0 and _r4.button("Clear all custom charts",
                                      key="custom_clear"):
                _layout.clear(); st.rerun()
    else:
        st.caption("No custom charts yet — add one above. Example: "
                   "Sum Sales by Region, Donut, filtered to one segment.")

    # ---- Industry analytics: priority, RFM/cohort/churn, alerts, email/CRM
    st.subheader("🏭 Industry analytics")
    render_scope()
    _industry = industry_analytics(df)
    st.markdown("**🎯 Prioritised auto-insights (highest priority first)**")
    st.write(_industry["priority"]["summary"])
    st.dataframe(format_table(_industry["priority"]["table"]),
                 width="stretch", hide_index=True)
    _domain = _industry.get("domain") or {}
    if _domain.get("ok"):
        st.markdown(f"**{_domain.get('title', 'Domain analytics')}**")
        st.write(_domain["summary"])
        if _domain.get("kpis"):
            st.dataframe(format_table(pd.DataFrame(
                [{"metric": k, "value": v}
                 for k, v in _domain["kpis"].items()])),
                width="stretch", hide_index=True)
        if _domain.get("table") is not None and len(_domain["table"]):
            st.dataframe(format_table(_domain["table"].head(50)),
                         width="stretch", hide_index=True)
        st.caption(_domain.get("limits", ""))
        _geo = _domain.get("geo")
        if _geo and _geo.get("ok"):
            st.markdown(f"**{_geo.get('title', 'Geo')}**")
            st.write(_geo["summary"])
            if _geo.get("table") is not None and len(_geo["table"]):
                st.dataframe(format_table(_geo["table"].head(50)),
                             width="stretch", hide_index=True)
            st.caption(_geo.get("limits", ""))
    _rfm = _industry["rfm"]
    if _rfm.get("ok"):
        st.markdown("**👥 Customer RFM segments**")
        st.write(_rfm["summary"])
        st.dataframe(format_table(_rfm["segments"]), width="stretch", hide_index=True)
        with st.expander("RFM customer table (emails masked)"):
            st.dataframe(format_table(_rfm["table"].head(100)),
                         width="stretch", hide_index=True)
            st.caption(_rfm["limits"])
    else:
        st.caption("RFM/cohort: " + _rfm["reason"])
    _cohort = _industry["cohort"]
    if _cohort.get("ok"):
        st.markdown("**📅 Cohort retention % (blank = too new to observe)**")
        st.write(_cohort["summary"])
        st.dataframe(format_table(_cohort["table"]), width="stretch", hide_index=True)
    _churn = _industry["churn"]
    if _churn.get("ok"):
        st.markdown("**⚠️ Churn risk (transparent rule score)**")
        st.write(_churn["summary"])
        st.dataframe(format_table(_churn["table"]), width="stretch", hide_index=True)
        st.caption(_churn["limits"])
    _alerts = _industry["alerts"]
    if _alerts.get("ok"):
        st.markdown("**🚨 Anomaly alerts (monthly spike/drop)**")
        st.write(_alerts["summary"])
        if not _alerts["table"].empty:
            st.dataframe(format_table(
                _alerts["table"],
                currency=_money_symbol(df, _alerts.get("measure")),
                money_columns=("actual", "expected_median")),
                width="stretch", hide_index=True)
    _email = _industry["email_crm"]
    if _email.get("ok"):
        st.markdown("**📧 Email / CRM funnel**")
        st.write(_email["summary"])
        st.dataframe(format_table(pd.DataFrame(
            [{"metric": k, "value": v} for k, v in _email["kpis"].items()])),
            width="stretch", hide_index=True)
        for _name, _table in _email["breakdowns"].items():
            st.markdown(f"**By {_name}**")
            st.dataframe(format_table(_table), width="stretch", hide_index=True)
        st.caption(_email["limits"])
    else:
        st.caption("Email/CRM: " + _email["reason"])

    # ---- KPI drop RCA (e.g. SLA / RCA accuracy)
    rca = kpi_drop_rca(df)
    if rca.get("ok") and rca.get("change_points", 0) < 0:
        st.subheader("🔍 KPI drop root-cause analysis (RCA)")
        render_scope()
        st.write(rca["summary"])
        for reason in rca["reasons"]:
            st.write("•", reason)
        st.markdown("**Steps to prevent the drop / improve next month**")
        for step in rca["steps"]:
            st.write(step)
        for dim, table in rca["dimensions"].items():
            st.markdown(f"**Breakdown by {dim}** (contribution in "
                        "percentage points; segments sum to the change)")
            st.dataframe(format_table(table), width="stretch", hide_index=True)
            render_switchable(table, "segment", "contribution_points",
                              "contribution", key=f"chart_rca_{dim}",
                              title=f"Contribution to {rca['kpi']} change by {dim}")

    # ---- Q&A agent: goal + question, answer bullets + table + chart
    st.subheader("🧠 Ask the agent")
    render_scope()
    _examples = plan.get("qa_examples") or []
    st.caption("English ya Hindi/Hinglish — dono chalega."
               + (" Examples for THIS file: "
                  + " · ".join(f"“{e}”" for e in _examples)
                  if _examples else ""))
    goal = st.text_input(
        "Agent goal (multi-part works)",
        placeholder=("e.g. " + _examples[0] if _examples else
                     "e.g. predict next 3 months and what to do"),
        key="agent_goal")
    _run_clicked = st.button("▶ Run agent", key="run_agent_btn")
    if _run_clicked and not goal.strip():
        st.session_state.pop("agent_run", None)
        st.warning("Type a goal first — previous answer cleared.")
    if _run_clicked and goal.strip():
        if "agent_memory" not in st.session_state:
            st.session_state["agent_memory"] = AgentMemory()
        st.session_state["agent_dataset_id"] = _dataset_id
        with st.spinner("Agent is working on your goal..."):
            st.session_state["agent_run"] = run_agent(
                goal, df, st.session_state["agent_memory"])
    if st.session_state.get("agent_dataset_id") != _dataset_id:
        st.session_state.pop("agent_run", None)
    agent_run = st.session_state.get("agent_run")
    if agent_run is not None:
        st.markdown("#### 🤖 Agent answer")
        for line in getattr(agent_run, "final_bullets", None) \
                or [agent_run.final_answer]:
            st.write("•", line)
        for step in reversed(agent_run.plan):
            result = agent_run.results.get(step.tool)
            if result is not None and not result.table.empty:
                st.dataframe(format_table(result.table), width="stretch", hide_index=True)
                chart = result.chart or {}
                if chart.get("type") in ("bar", "line") \
                        and chart.get("x") in result.table.columns:
                    kind = ("contribution"
                            if chart.get("y") == "contribution_points"
                            else "category" if chart["type"] == "bar"
                            else "trend")
                    render_switchable(result.table, chart["x"], chart["y"],
                                      kind, key="chart_agent_result",
                                      title=chart.get("title", ""),
                                      currency=_money_symbol(
                                          df, chart.get("y")))
                break

    question = st.text_input(
        "Your question",
        placeholder=("e.g. " + _examples[0] if _examples else
                     "e.g. predict next 3 months"),
        key="qa_question")
    _ask_clicked = st.button("Ask", key="ask_btn")
    if _ask_clicked and not question.strip():
        st.session_state.pop("qa_answer", None)
        st.warning("Type a question first — previous answer cleared.")
    if _ask_clicked and question.strip():
        st.session_state["qa_question_text"] = question.strip()
        st.session_state["qa_answer"] = answer_question_smart(question, df)
        st.session_state["qa_dataset_id"] = _dataset_id
    if st.session_state.pop("qa_needs_recompute", False) and \
            st.session_state.get("qa_question_text"):
        st.session_state["qa_answer"] = answer_question_smart(
            st.session_state["qa_question_text"], df)
        st.session_state["qa_dataset_id"] = _dataset_id
    if st.session_state.get("qa_dataset_id") != _dataset_id:
        st.session_state.pop("qa_answer", None)
    ans = st.session_state.get("qa_answer")
    if ans is not None:
        render_answer(ans, chart_key="chart_qa",
                      currency=_money_symbol(
                          df, getattr(getattr(ans, "intent", None),
                                      "measure", None)))

    st.subheader("🔮 Future prediction (single named model)")
    render_scope()
    st.caption("Pick ANY numeric measure from your file — sales, "
               "profit, quantity, or anything else — and forecast up "
               "to 12 months (next year). Rate/percent measures are "
               "averaged by month; totals are summed.")
    fc_cols = st.columns(2)
    with fc_cols[0]:
        if _fc_options:
            fc_measure = st.selectbox(
                "Forecast measure", _fc_options,
                format_func=pretty_label, key="forecast_measure")
    with fc_cols[1]:
        if "forecast_months" not in st.session_state:
            st.session_state["forecast_months"] = horizon
        horizon = st.slider("Forecast months (12 = next year)", 1, 12,
                            key="forecast_months")
    fc = forecast(df, horizon=horizon, measure=fc_measure)
    render_forecast_result(fc, chart_key="chart_forecast",
                           symbol=_money_symbol(df, fc_measure))

    # ---- What-if: hypothetical new data + driver scenario inputs.
    # Scenario only: uploaded data is never changed, exports keep the
    # baseline forecast above.
    with st.expander("🧪 What-if — try new data / scenario inputs"):
        st.caption(
            "Two scenario inputs: (1) hypothetical values for the "
            "coming month(s) — \"what if next month is X?\" — treated "
            "as new actuals, forecast re-runs after them; "
            "(2) driver values for future months (marketing spend, "
            "discount, price...), which the model uses lagged one "
            "month, so the effect starts the following month.")
        _hist = monthly_series(df, fc_measure) if fc_measure else None
        _last_value = (float(_hist["value"].iloc[-1])
                       if _hist is not None and not _hist.empty else 0.0)
        _last_month = (_hist["month"].iloc[-1]
                       if _hist is not None and not _hist.empty else None)
        _tag = f"{st.session_state.get('dashboard_name')}_{fc_measure}"
        hypothetical = {}
        if st.checkbox("Add hypothetical future month value(s)",
                       key=f"whatif_hypo_on_{_tag}"):
            _n_hypo = st.slider("Hypothetical months", 1, 3, 1,
                                key=f"whatif_hypo_n_{_tag}")
            for _i in range(_n_hypo):
                _month = (_last_month + pd.offsets.MonthBegin(_i + 1)
                          if _last_month is not None else None)
                _label = (_month.strftime("%Y-%m") if _month is not None
                          else f"month +{_i + 1}")
                hypothetical[_label] = st.number_input(
                    f"What if {pretty_label(fc_measure)} in {_label} is",
                    value=_last_value,
                    key=f"whatif_hypo_{_tag}_{_label}")
        driver_overrides = {}
        _drivers = detect_drivers(df, fc_measure) if fc_measure else []
        if _drivers and st.checkbox(
                "Override future driver value(s): "
                + ", ".join(map(pretty_label, _drivers)),
                key=f"whatif_drv_on_{_tag}"):
            from src.ml_models import monthly_drivers
            _series = monthly_drivers(
                df, _drivers,
                pd.DatetimeIndex(_hist["month"])) if _hist is not None \
                and not _hist.empty else {}
            for _driver in _drivers:
                _default = (float(_series[_driver][-1])
                            if _series.get(_driver) else 0.0)
                driver_overrides[_driver] = st.number_input(
                    f"{pretty_label(_driver)} in future months",
                    value=_default, key=f"whatif_drv_{_tag}_{_driver}")
        elif not _drivers:
            st.caption("No driver columns (marketing/discount/price/"
                       "traffic...) detected for this measure, so only "
                       "hypothetical month values are available.")
        if hypothetical or driver_overrides:
            st.markdown("**🧪 What-if result (scenario, not your data)**")
            fc_whatif = forecast(df, horizon=horizon, measure=fc_measure,
                                 hypothetical=hypothetical or None,
                                 driver_overrides=driver_overrides or None)
            if fc.get("ok") and fc_whatif.get("ok"):
                _word = fc_whatif.get("period_word") or "average"
                st.caption(
                    f"Baseline {fc.get('period_label')} {_word}: "
                    f"{format_number(fc.get('total_predicted'))} → "
                    f"what-if {fc_whatif.get('period_label')} {_word}: "
                    f"{format_number(fc_whatif.get('total_predicted'))}"
                    + (" (periods differ because hypothetical months "
                       "were added)" if hypothetical else ""))
            render_forecast_result(fc_whatif, chart_key="chart_whatif",
                                   symbol=_money_symbol(df, fc_measure))

    # ---- Exports: interactive HTML first, PDF/Excel secondary
    st.subheader("⬇️ Export & share")
    render_scope()
    st.markdown(
        "**Main export — interactive HTML dashboard:** one file you can "
        "open locally, email, or share. Filters stay visible, charts "
        "update when filters change, and the applied filters are shown "
        "in a banner and saved in the share link. "
        "PDF/Excel are secondary, for presenting/printing.")
    export_key = (st.session_state.get("dashboard_name"), len(df),
                  tuple(map(str, df.columns)),
                  st.session_state.get("cleaning_summary"),
                  chart_count, horizon, fc_measure,
                  tuple(sorted((c, tuple(map(str, v)))
                               for c, v in _selections.items())),
                  str(_date_range),
                  tuple((c["title"], c.get("measure"), c.get("breakdown"),
                         c.get("aggregation"), c.get("chart_type"),
                         tuple(sorted((k, tuple(v)) for k, v in
                                      c.get("filters", {}).items())))
                        for c in (st.session_state.get("custom_layout")
                                  or DashboardLayout()).charts),
                  _effective_customization.to_export())
    if st.session_state.get("report_html") and \
            st.session_state.get("export_key") != export_key:
        st.info("Dashboard settings changed — prepare exports again so "
                "the downloaded file matches what you see.")
        for _k in ("report_html", "report_pdf", "report_excel"):
            st.session_state.pop(_k, None)
    if st.button("Prepare exports (HTML + PDF + Excel)",
                 key="prepare_report"):
        with st.spinner("Building exports in memory..."):
            st.session_state["export_key"] = export_key
            _cust_export = _effective_customization.to_export()
            _custom = st.session_state.get("custom_layout")
            if _custom:
                _custom.refresh(df)  # never export stale chart data
            _custom_export = _custom.to_export() if _custom else []
            _initial = {c: list(v) for c, v in _selections.items()}
            if _date_range and _full_range and tuple(_date_range) != tuple(_full_range):
                _initial["date_from"] = str(_date_range[0])
                _initial["date_to"] = str(_date_range[1])
            st.session_state["report_html"] = export_interactive_html(
                _unfiltered_df, title=_cust_export["title"],
                initial_filters=_initial,
                chart_count=chart_count, horizon=horizon,
                measure=fc_measure, custom_charts=_custom_export,
                customization=_cust_export)
            report_data = build_report_data(df, agent_run=agent_run,
                                            horizon=horizon,
                                            measure=fc_measure,
                                            custom_charts=_custom_export,
                                            customization=_cust_export)
            st.session_state["report_pdf"] = export_pdf(report_data)
            st.session_state["report_excel"] = export_excel(report_data)
    if st.session_state.get("report_html"):
        st.download_button(
            "🌐 Download interactive HTML dashboard (main export)",
            st.session_state["report_html"],
            file_name="ai-data-analyst-dashboard.html",
            mime="text/html", key="dl_html", type="primary")
        dl_left, dl_right = st.columns(2)
        dl_left.download_button("Download PDF report (secondary)",
                                st.session_state["report_pdf"],
                                file_name="ai-data-analyst-report.pdf",
                                mime="application/pdf", key="dl_pdf")
        dl_right.download_button(
            "Download Excel report (secondary)",
            st.session_state["report_excel"],
            file_name="ai-data-analyst-report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_excel")
        st.caption("Note: the HTML file embeds your data rows so filters "
                   "work offline — share it only with people allowed to "
                   "see that data.")

    # ---- Advanced: technical details, hidden from normal flow
    with st.expander("🔬 Advanced — model comparison, data quality, "
                     "agent trace (technical)"):
        render_scope()
        show_advanced = st.checkbox(
            "Show technical details (runs model comparison + anomaly "
            "detection)", key="show_advanced")
        if not show_advanced:
            st.caption("Kept off by default so the dashboard loads fast "
                       "and stays stakeholder-readable.")
            return
        prof = profile(df)
        if agent_run is not None:
            st.subheader("🧠 Agent thinking trace")
            st.caption(f"Planner: {agent_run.planner} · Tools chosen: "
                       + " → ".join(s.tool for s in agent_run.plan)
                       + (" · LLM Q&A key configured" if llm_available()
                          else " · free rule planner/Q&A (no API key)"))
            for entry in agent_run.trace:
                icon = "✅" if entry["status"] == "done" else "❌"
                st.markdown(f"**Step {entry['step']}: {entry['tool']}** "
                            f"{icon} ({entry['ms']} ms) — {entry['reason']}")
                st.write(entry["summary"])
        st.subheader("🧪 Data quality checks")
        dq = data_quality(df)
        dq_cols = st.columns(4)
        dq_cols[0].metric("Quality score", f"{dq['score']}/100")
        dq_cols[1].metric("Missing cells", dq["missing_cells"])
        dq_cols[2].metric("Duplicate rows", dq["duplicate_rows"])
        dq_cols[3].metric("Outlier rows", dq["outlier_rows"])
        st.caption(dq["summary"])
        st.dataframe(format_table(dq["table"]), width="stretch", hide_index=True)

        st.subheader("🏆 Forecast model leaderboard (all models in parallel)")
        st.caption("Baseline trend, Linear Regression, Ridge, Random "
                   "Forest, Gradient Boosting, XGBoost and small neural "
                   "net (MLP), judged on the same last-3-months backtest "
                   "by MAPE. The agent forecasts with the rank-1 model "
                   "(a tie is labelled as a tie, not a win).")
        ml = ml_forecast_comparison(df, horizon=horizon,
                                    measure=fc_measure)
        if not ml.get("ok"):
            st.warning(ml["reason"])
            if ml.get("comparison") is not None:
                # Refused forecast (MAPE > 100%): leaderboard stays
                # visible as evidence, no forecast numbers claimed.
                st.dataframe(format_table(ml["comparison"]),
                             width="stretch", hide_index=True)
                st.caption(ml.get("limits", ""))
        else:
            st.write(ml["summary"])
            win_cols = st.columns(2)
            win_cols[0].metric("🏆 Selected model" if not ml.get("tied") else "🤝 Tied best — selected", ml["best_model"])
            win_cols[1].metric("Winner backtest MAPE",
                               f"{ml['best_mape_pct']}%")
            st.dataframe(format_table(ml["comparison"]), width="stretch", hide_index=True)
            st.dataframe(format_table(
                ml["forecast"],
                currency=_money_symbol(df, ml.get("measure")),
                money_columns=("predicted", "lower", "upper")),
                width="stretch", hide_index=True)
            st.caption(ml["limits"])

        st.subheader("🚨 Anomaly detection (IsolationForest)")
        anomaly = anomaly_detection(df)
        if not anomaly.get("ok"):
            st.caption(anomaly["reason"])
        else:
            st.write(anomaly["summary"])
            if not anomaly["table"].empty:
                st.dataframe(format_table(anomaly["table"]), width="stretch", hide_index=True)
        if not rca.get("ok"):
            st.caption(f"KPI drop RCA: {rca['reason']}")
        with st.expander("Raw data preview"):
            st.dataframe(format_table(df.head(50)), width="stretch", hide_index=True)
        st.caption("Columns — measures: "
                   + ", ".join(map(pretty_label, prof.numeric_cols))
                   + " · breakdowns: "
                   + ", ".join(map(pretty_label, prof.categorical_cols))
                   + " · date: " + ", ".join(prof.date_cols))


if st.session_state["page"] == "dashboard":
    page_dashboard()
else:
    page_upload()
