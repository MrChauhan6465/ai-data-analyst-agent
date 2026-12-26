"""Dashboard planning: KPIs, auto chart selection, bullet insights.

Pure Pandas (no Streamlit) so the dashboard layout is unit-testable.
The agent ANALYZES the uploaded data first and decides:
- which KPI cards matter (main measure, profit/margin, quantity, dates),
- how many charts the data supports (trend + one breakdown per sensible
  category column + profit/quantity views; typically 5-9 charts),
- which chart type fits each breakdown FIRST (donut for share of a
  whole with few groups, bar for ranking, line for time), while the UI
  still lets the user switch every chart to another type.

Identifier columns (order_id etc.) are never charted as categories.
"""
from __future__ import annotations

import pandas as pd

from src.analyzer import (category_data, category_priority, currency_info,
                          dataset_fingerprint,
                          currency_symbol, data_definitions,
                          default_aggregation, entity_trend_data,
                          format_compact, format_number, growth_summary,
                          insights, is_binary_measure, is_id_like,
                          latest_value, measure_kind, measure_unit,
                          period_coverage,
                          call_center_metrics, is_percent_measure,
                          percent_scale,
                          pick_measure, plural_label, pretty_label, profile,
                          trend_data, weight_column_for, weighted_mean,
                          weighted_discount, _entity_col)
from src.charts import best_fit_chart_type, chart_subtitle

MAX_CHARTS = 12
MAX_GROUPS = 50

# Columns whose breakdown answers "share of the whole" (donut/pie first)
# vs "who ranks highest" (bar first).
_SHARE_HINTS = ("region", "category", "payment", "channel", "status",
                "priority", "type", "segment", "zone", "state", "country",
                "gender", "department", "team")
_RANKING_HINTS = ("product", "salesperson", "seller", "customer",
                  "employee", "store", "branch", "item", "sku", "name",
                  "agent", "city")


def _find_numeric(prof, hints: list[str]) -> str | None:
    return next((c for c in prof.numeric_cols
                 if any(h in c.lower() for h in hints)), None)


def purpose_for(column: str) -> str:
    name = column.lower()
    if any(h in name for h in _RANKING_HINTS):
        return "ranking"
    if any(h in name for h in _SHARE_HINTS):
        return "share"
    return "ranking"


# ------------------------------------------------------- KPI specs
# The HTML export must recompute the SAME stakeholder KPIs on the
# filtered rows. Shipping only formatted dashboard_kpis() strings
# forced the export to reinvent KPIs in JS, which is how weather lost
# its °C, hospital/HR showed only the 1-5 score, stocks averaged close
# across symbols and call-center showed only incoming calls. So the
# selection lives here once, as serialisable specs the export
# evaluates per filter change; dashboard_kpis() keeps its formatted
# cards for Streamlit/report.
_MONEY_TOKENS = {"sales", "profit", "revenue", "amount", "price",
                 "salary", "payroll", "cost", "fees", "fee", "billing",
                 "charge", "charges", "spend", "expense", "expenses",
                 "income", "close", "open", "high", "low", "balance",
                 "turnover"}
_PHYSICAL_TOKENS = {"temperature", "rainfall", "precipitation",
                    "humidity", "wind", "pressure", "speed"}
_PAREN_UNITS = {"seconds", "second", "minutes", "minute", "hours",
                "hour", "days", "day", "km", "kg", "litres", "liters"}


def _tokens_of(col) -> set:
    return set(str(col or "").lower().replace("_", " ")
               .replace("(", " ").replace(")", " ").split())


def _is_money_col(col) -> bool:
    return bool(_tokens_of(col) & _MONEY_TOKENS)


def _kpi_base_label(col) -> str:
    """Pretty label without the unit (the value carries the unit)."""
    label = pretty_label(col)
    unit = measure_unit(col)
    if unit and label.endswith(f" ({unit})"):
        label = label[: -len(unit) - 3]
    for paren in ("(AVG)", "(avg)", "(Average)"):
        label = label.replace(f" {paren}", "")
    for unit in _PAREN_UNITS:
        label = label.replace(f" ({unit})", "")
    return label.strip()


def _kpi_unit(df, col) -> str:
    unit = measure_unit(col)
    if unit and unit != "%":
        return unit
    for token in _tokens_of(col):
        if token in _PAREN_UNITS and f"({token})" in str(col).lower():
            return token
    return ""


def _make_spec(df, label, op, col=None, **extra) -> dict:
    percent = bool(extra.pop("percent", False)) or (
        col is not None and op in ("mean", "median")
        and is_percent_measure(df, col))
    spec = {"label": label, "op": op, "col": col,
            "format": "percent" if percent else "number",
            "unit": "" if percent else _kpi_unit(df, col),
            # Currency symbol only when the file states it.
            "currency": (currency_symbol(df)
                         if col is not None and _is_money_col(col)
                         and not percent else ""),
            "money": bool(col is not None and _is_money_col(col)
                          and not percent),
            "scale": (percent_scale(df, col)
                      if percent and col is not None else 1.0)}
    if (col is not None and not spec["unit"] and not percent
            and _tokens_of(col) & _PHYSICAL_TOKENS):
        spec["unitNote"] = "unit not stated in file"
    spec.update(extra)
    return spec


def _secondary_priority(df, col, primary=None) -> int:
    """Stakeholder order for secondary KPI measures (lower first)."""
    tokens = _tokens_of(col)
    kind = measure_kind(df, col)
    if "profit" in tokens:
        return 0
    if kind == "binary" or tokens & {"attrition", "churn",
                                      "recovered", "passed"}:
        return 1  # recovered / passed / attrition outcome rate
    if _is_money_col(col):
        # A second money total beside a money headline (treatment
        # cost next to billing) must not crowd out stay/satisfaction.
        return 5 if primary and _is_money_col(primary) else 2
    if tokens & {"stay", "duration", "handle", "handling", "wait",
                 "waiting", "response", "resolution", "turnaround",
                 "aht", "talk"}:
        return 3
    if tokens & {"satisfaction", "rating", "csat", "nps", "ease"}:
        return 4
    if kind == "rate" or tokens & {"attendance", "sla", "fcr",
                                   "occupancy", "conversion"}:
        return 6
    if tokens & {"quantity", "qty", "units", "volume", "footfall"}:
        return 7
    if kind == "flow":
        return 8
    if tokens & {"age", "experience", "tenure"}:
        return 10
    if kind == "cumulative":
        return 11
    return 9  # other levels: humidity/rainfall/wind/pressure/aqi...


def ranked_secondary_cols(df, prof, primary=None) -> list[str]:
    """Numeric columns worth a KPI card, best first.

    Excludes IDs/geo, discount (its own weighted card), OHLC
    open/high/low beside close, and constant columns (a card that
    can never move under filters is filler).
    """
    has_close = any(str(c).lower() in ("close", "adj close")
                    for c in prof.numeric_cols)
    cols = []
    for col in prof.numeric_cols:
        if col == primary or "discount" in str(col).lower():
            continue
        if measure_kind(df, col) in ("id", "geo"):
            continue
        if has_close and str(col).lower() in ("open", "high", "low"):
            continue
        if df[col].nunique(dropna=True) <= 1:
            continue
        cols.append(col)
    return sorted(cols, key=lambda c: (
        _secondary_priority(df, c, primary),
        prof.numeric_cols.index(c)))


def _measure_spec(df, col, primary=None) -> dict | None:
    """Kind-correct KPI spec for one measure column."""
    kind = measure_kind(df, col)
    label = _kpi_base_label(col)
    if kind == "flow":
        return _make_spec(df, f"Total {label}", "sum", col)
    if kind == "binary":
        return _make_spec(df, f"{label} rate", "mean", col,
                          percent=True, scale=100.0)
    if kind == "cumulative":
        return _make_spec(df, f"Latest {label}",
                          "latest_per_entity_sum", col,
                          entityCol=_entity_col(df, profile(df)))
    weight = weight_column_for(df, col)
    if weight:
        return _make_spec(df, f"Weighted avg {label}", "mean", col,
                          weightCol=weight)
    if kind == "rate" and (_tokens_of(col) & {"attrition", "churn",
                                              "retention",
                                              "conversion"}
                           or label.lower().endswith("rate")):
        # Attrition (0/1) is a rate %, not an "average attrition".
        rate_label = label if label.lower().endswith("rate") \
            else f"{label} rate"
        return _make_spec(df, rate_label, "mean", col, percent=True,
                          scale=percent_scale(df, col))
    return _make_spec(df, f"Average {label}", "mean", col)


def dashboard_kpi_specs(df: pd.DataFrame) -> list[dict]:
    """Filter-recomputable KPI cards for the HTML export.

    Same stakeholder selection as dashboard_kpis(), expressed as
    ops (sum/mean/rate/ratio/distinct/latest-per-entity...) so a
    filter change recomputes domain-correct cards instead of a
    naive Records + average-of-measure + top-share row.
    """
    prof = profile(df)
    measure = pick_measure(df, prof)
    order_id = next((c for c in prof.id_cols if "order" in c.lower()),
                    None)
    date_col = prof.date_cols[0] if prof.date_cols else None

    ops = call_center_metrics(df)
    if ops.get("ok"):
        specs = []
        for label, key in (("Incoming Calls", "incoming"),
                           ("Answered Calls", "answered"),
                           ("Abandoned Calls", "abandoned")):
            col = ops.get(key + "_col")
            if col:
                specs.append(_make_spec(df, label, "sum", col,
                                        exactValue=True))
            elif ops.get(key) is not None:
                # Stage derived from the other two counts.
                others = [ops[k + "_col"] for k in
                          ("incoming", "answered", "abandoned")
                          if k != key and ops.get(k + "_col")]
                op = ("sum_cols" if key == "incoming"
                      else "diff_cols")
                specs.append(_make_spec(df, label, op, None,
                                        cols=others,
                                        exactValue=True))
        if ops.get("incoming_col") or ops.get("answered_col"):
            for label, num in (("Answer Rate", "answered"),
                               ("Abandonment Rate", "abandoned")):
                if ops.get(num + "_col") and ops.get("incoming_col"):
                    specs.append(_make_spec(
                        df, label, "ratio", ops[num + "_col"],
                        percent=True, scale=100.0,
                        denominatorCol=ops["incoming_col"]))
        if ops.get("service_level_col"):
            col = ops["service_level_col"]
            specs.append(_make_spec(
                df, "Service Level", "mean", col, percent=True,
                scale=percent_scale(df, col),
                weightCol=ops.get("service_level_weight")))
        for key in ("answer_speed", "talk_duration", "waiting_time",
                    "handle_time"):
            col = ops.get(key + "_col")
            if col and len(specs) < 8:
                specs.append(_make_spec(
                    df, f"Weighted avg {_kpi_base_label(col)}",
                    "mean", col, weightCol=ops.get(key + "_weight")))
        return specs[:8]

    specs = [_make_spec(df, "Orders" if order_id else "Records",
                        "distinct" if order_id else "count_rows",
                        order_id)]

    # Stocks: distinct symbols + latest close PER symbol. Averaging
    # close across symbols is a number no stakeholder can act on.
    entity = _entity_col(df, prof)
    close_col = next((c for c in prof.numeric_cols
                      if str(c).lower() in ("close", "adj close",
                                            "closing price")), None)
    if close_col and entity and _tokens_of(entity) & {"symbol",
                                                       "ticker"}:
        symbols = sorted(str(v) for v in
                         df[entity].dropna().unique())
        specs.append(_make_spec(
            df, f"Distinct {_kpi_base_label(entity)}s"
            if not _kpi_base_label(entity).endswith("s")
            else f"Distinct {_kpi_base_label(entity)}",
            "distinct", entity))
        if 1 < len(symbols) <= 4:
            for symbol in symbols:
                specs.append(_make_spec(
                    df, f"Latest {_kpi_base_label(close_col)} — {symbol}",
                    "latest_for_entity", close_col,
                    entityCol=entity, entityValue=symbol,
                    dateCol=date_col))
        else:
            specs.append(_make_spec(
                df, f"Latest {_kpi_base_label(close_col)} per "
                    f"{_kpi_base_label(entity)}",
                "latest_per_entity_list", close_col,
                entityCol=entity, dateCol=date_col))
        for col in ranked_secondary_cols(df, prof, close_col):
            if len(specs) >= 6:
                break
            spec = _measure_spec(df, col, close_col)
            if spec:
                specs.append(spec)
        if len(specs) < 6 and date_col:
            specs.append(_make_spec(df, "Trading days", "distinct",
                                    date_col))
        return specs[:6]

    if measure:
        kind = measure_kind(df, measure)
        primary = _measure_spec(df, measure)
        if primary:
            specs.append(primary)
        if kind == "binary":
            specs.append(_make_spec(
                df, f"{_kpi_base_label(measure)} failures",
                "failures", measure))
        elif kind == "flow":
            profit = _find_numeric(prof, ["profit"])
            if profit and profit != measure:
                specs.append(_make_spec(
                    df, f"Total {_kpi_base_label(profit)}", "sum",
                    profit))
                specs.append(_make_spec(
                    df, "Profit margin", "ratio", profit,
                    percent=True, scale=100.0,
                    denominatorCol=measure))
            specs.append(_make_spec(
                df, "Avg order value" if order_id
                else f"Average {_kpi_base_label(measure)}",
                "mean_per_distinct" if order_id else "mean",
                measure, entityCol=order_id,
                detailMode="per_record"))
            discount = _find_numeric(prof, ["discount"])
            if discount:
                price = next(
                    (c for c in prof.numeric_cols
                     if any(h in c.lower() for h in
                            ("list price", "selling price",
                             "sale price", "unit price", "price"))
                     and "cost" not in c.lower()), None)
                qty = _find_numeric(prof,
                                    ["quantity", "qty", "units"])
                specs.append(_make_spec(
                    df, "Weighted avg discount" if price and qty
                    else "Avg discount", "discount", discount,
                    percent=True, scale=100.0,
                    priceCol=price, qtyCol=qty))
        elif kind in ("level", "rate") and _is_money_col(measure):
            # Salary/price level: median beside mean (skew matters).
            specs.append(_make_spec(
                df, f"Median {_kpi_base_label(measure)}", "median",
                measure, detailMode="median"))
    else:
        for col in prof.id_cols:
            if len(specs) >= 6:
                break
            if df[col].nunique(dropna=True) > 1:
                specs.append(_make_spec(
                    df, f"Distinct {_kpi_base_label(col)}",
                    "distinct", col))

    seen_cols = {s.get("col") for s in specs}
    for col in ranked_secondary_cols(df, prof, measure):
        if len(specs) >= 6:
            break
        if col in seen_cols:
            continue
        spec = _measure_spec(df, col, measure)
        if spec:
            specs.append(spec)
            seen_cols.add(col)
    if len(specs) < 6:
        priority = next((c for c in prof.categorical_cols
                         if "priority" in c.lower()), None)
        if priority:
            specs.append(_make_spec(
                df, "High priority share", "category_share", priority,
                percent=True, scale=100.0,
                values=["high", "urgent", "critical", "p1",
                        "highest"]))
    return specs[:6]


def dashboard_kpis(df: pd.DataFrame) -> list[dict]:
    """Six stakeholder KPI cards, varied measures, Indian grouping.

    Orders/records, total sales, total profit, margin, average order
    value, average discount (quantity/date only as fallbacks — date
    range belongs in the subtitle, not a KPI card).
    """
    prof = profile(df)
    measure = pick_measure(df, prof)
    order_id = next((c for c in prof.id_cols if "order" in c.lower()), None)
    has_order_id = order_id is not None
    order_count = (int(df[order_id].nunique(dropna=True))
                   if order_id else len(df))
    def card(label, raw, percent=False, unit="", help_text=None, exact_value=False):
        exact = (f"{raw:.1f}%" if percent else format_number(raw))
        if unit and not percent:
            exact = f"{unit}{exact}" if unit in "₹$€£" else f"{exact} {unit}"
        # Compact display prevents Streamlit metric truncation;
        # exact value stays in help/definitions.
        value = exact if percent or exact_value else format_compact(raw)
        if unit and not percent:
            value = f"{unit}{value}" if unit in "₹$€£" else f"{value} {unit}"
        return {"label": label, "value": value,
                "exact": exact,
                "help": help_text or f"Exact: {exact}"}

    def avg_card(col):
        """Average KPI, weighted by volume when rows are aggregated.

        Agent-day AHT/CSAT/SLA must weight by calls handled; the
        label/help say so instead of hiding a simple row mean.
        """
        value, weight = weighted_mean(df, col)
        if value is None:
            return None
        label = pretty_label(col)
        if label.lower().startswith(("avg ", "average ")):
            label = label.split(" ", 1)[1]
        percent = is_percent_measure(df, col)
        if percent:
            value = float(value) * percent_scale(df, col)
        valid = int(df[col].notna().sum())
        help_text = (
            f"Weighted by {pretty_label(weight)} "
            f"({format_number(float(df[weight].sum()))} total) over "
            f"{format_number(valid)} records — high-volume rows count "
            "more than low-volume rows."
            if weight else
            f"Mean of {pretty_label(col)} over "
            f"{format_number(valid)} records with a value.")
        if measure_kind(df, col) == "rate" and (
                _tokens_of(col) & {"attrition", "churn", "retention",
                                   "conversion"}
                or label.lower().endswith("rate")):
            rate_label = label if label.lower().endswith("rate") \
                else f"{label} rate"
            return card(rate_label, float(value), percent=True,
                        help_text=help_text)
        # Label carries the stated unit (Handle Time (minutes),
        # Temperature (°C)); the HTML spec cards put it on the value.
        return card(("Weighted avg " if weight else "Average ") + label,
                    float(value), percent=percent,
                    help_text=help_text)

    def enrich(cards):
        """Fill thin KPI rows from whatever the data actually has.

        Ticket/ops files used to show only Records + success rate.
        Generic additions, in stakeholder order: failure count for a
        binary outcome, distinct customers, latest-month volume
        (partial month labelled in the card title itself, previous
        month in help), CSAT/resolution-style averages, high-priority
        share, top-category share. Nothing is invented: every card
        needs its column present in this file.
        """
        if len(cards) >= 6:
            return cards[:6]
        def _norm_label(text):
            # "Avg Satisfaction" (domain KPI) and "Average Satisfaction"
            # (generic enrich) are the same card in any domain.
            return text.lower().replace("avg ", "average ", 1)
        labels = {_norm_label(c["label"]) for c in cards}
        if measure and is_binary_measure(df, measure):
            vals = pd.to_numeric(df[measure], errors="coerce").dropna()
            failures = int((vals == 0).sum())
            label = f"{pretty_label(measure)} failures"
            if _norm_label(label) not in labels and len(vals):
                cards.append(card(
                    label, failures,
                    help_text=(f"{format_number(failures)} of "
                               f"{format_number(len(vals))} records "
                               f"({failures / len(vals) * 100:.1f}%) "
                               "did not meet the outcome.")))
        if len(cards) < 6:
            entity = next(
                (c for c in prof.id_cols + prof.categorical_cols
                 if any(h in c.lower() for h in
                        ("customer", "client", "user", "account",
                         "member", "patient", "student"))
                 and 1 < df[c].nunique(dropna=True) < len(df)), None)
            if entity:
                label = f"Distinct {pretty_label(entity)}"
                if _norm_label(label) not in labels:
                    cards.append(card(label,
                                      int(df[entity].nunique(dropna=True))))
                    labels.add(_norm_label(label))
        # Relationship/ID tables (film_actor, inventory): distinct
        # entity counts are the honest KPIs when no measure exists.
        if len(cards) < 6:
            for col in prof.id_cols:
                if len(cards) >= 6:
                    break
                distinct = int(df[col].nunique(dropna=True))
                if distinct <= 1:
                    continue
                if distinct >= len(df) and prof.numeric_cols:
                    continue
                label = f"Distinct {pretty_label(col)}"
                if _norm_label(label) not in labels:
                    cards.append(card(
                        label, distinct,
                        help_text=(f"{format_number(distinct)} distinct "
                                   f"{pretty_label(col)} values across "
                                   f"{format_number(len(df))} rows.")))
                    labels.add(_norm_label(label))
        if len(cards) < 6 and prof.date_cols and not any(
                h in prof.date_cols[0].lower()
                for h in ("last_update", "last update", "updated")):
            dates = pd.to_datetime(df[prof.date_cols[0]],
                                   errors="coerce").dropna()
            if len(dates):
                counts = dates.dt.to_period("M").value_counts().sort_index()
                if len(counts) >= 2:
                    period, count = counts.index[-1], int(counts.iloc[-1])
                    prev_period, prev_count = (counts.index[-2],
                                               int(counts.iloc[-2]))
                    coverage = period_coverage(df)
                    last = coverage.get("last") or {}
                    partial = bool(last.get("partial")
                                   and last.get("period") == str(period))
                    label = (f"Records in {period}"
                             + (" (partial)" if partial else ""))
                    help_text = (
                        f"Previous month {prev_period}: "
                        f"{format_number(prev_count)} records."
                        + (f" {last['note'].capitalize()} — volume is "
                           "not directly comparable with the full "
                           "previous month; compare rates, or volume "
                           "per day." if partial else ""))
                    if _norm_label(label) not in labels:
                        cards.append(card(label, count,
                                          help_text=help_text))
        if len(cards) < 6:
            for col in prof.numeric_cols:
                if len(cards) >= 6 or col == measure:
                    continue
                if any(h in col.lower() for h in
                       ("csat", "satisfaction", "resolution",
                        "response time", "handle time", "duration",
                        "wait", "sla", "fcr", "rating", "rental",
                        "replacement cost", "price", "length")):
                    _card = avg_card(col)
                    if _card and _norm_label(_card["label"]) not in labels:
                        cards.append(_card)
        if len(cards) < 6:
            priority = next((c for c in prof.categorical_cols
                             if "priority" in c.lower()), None)
            if priority:
                vals = df[priority].dropna().astype(str).str.lower()
                high = vals.isin(["high", "urgent", "critical",
                                  "p1", "highest"])
                if len(vals) and high.any():
                    cards.append(card(
                        "High priority share",
                        float(high.mean() * 100), percent=True,
                        help_text=(f"{format_number(int(high.sum()))} of "
                                   f"{format_number(len(vals))} records "
                                   f"are high priority in "
                                   f"{pretty_label(priority)}.")))
        if len(cards) < 6:
            cats = [c for c in prof.categorical_cols
                    if c not in prof.id_cols
                    and 1 < df[c].nunique(dropna=True) <= 50
                    and "currency" not in c.lower()
                    and "source" not in c.lower()]
            cats.sort(key=category_priority)
            if cats:
                top = df[cats[0]].dropna().astype(str).value_counts()
                if len(top):
                    label = f"Top {pretty_label(cats[0])} share"
                    if _norm_label(label) not in labels:
                        cards.append(card(
                            label, float(top.iloc[0] / top.sum() * 100),
                            percent=True,
                            help_text=(f"'{top.index[0]}' is "
                                       f"{top.iloc[0] / top.sum() * 100:.1f}% "
                                       f"of records "
                                       f"({format_number(int(top.iloc[0]))} "
                                       f"of {format_number(int(top.sum()))}).")))
        return cards[:6]

    cards = [card("Orders" if has_order_id else "Records", order_count)]
    _ops = call_center_metrics(df)
    if _ops.get("ok"):
        # Call-center aggregate file: stakeholder KPIs are the call
        # funnel + reconciled rates + weighted durations. Highest/
        # lowest talk duration or a Records-only row would bury them.
        ops_cards = []
        for label, key in (("Incoming Calls", "incoming"),
                           ("Answered Calls", "answered"),
                           ("Abandoned Calls", "abandoned")):
            if _ops.get(key) is not None:
                ops_cards.append(card(
                    label, _ops[key], exact_value=True,
                    help_text=(f"Exact total: {format_number(_ops[key])}. "
                               + ("Incoming = Answered + Abandoned "
                                  f"({format_number(_ops['answered'])} + "
                                  f"{format_number(_ops['abandoned'])})."
                                  if not _ops.get("reconciliation_diff")
                                  else "Reconciliation gap: Incoming "
                                  f"{format_number(_ops['incoming'])} vs "
                                  "Answered + Abandoned "
                                  f"{format_number(_ops['answered'] + _ops['abandoned'])} "
                                  f"(difference {format_number(_ops['reconciliation_diff'])}; "
                                  "other outcomes/unclassified calls)."))))
        if _ops.get("answer_rate_pct") is not None:
            ops_cards.append(card(
                "Answer Rate", _ops["answer_rate_pct"], percent=True,
                help_text=("Answered / Incoming calls = "
                           f"{format_number(_ops['answered'])} / "
                           f"{format_number(_ops['incoming'])}.")))
        if _ops.get("abandonment_rate_pct") is not None:
            ops_cards.append(card(
                "Abandonment Rate", _ops["abandonment_rate_pct"],
                percent=True,
                help_text=("Abandoned / Incoming calls = "
                           f"{format_number(_ops['abandoned'])} / "
                           f"{format_number(_ops['incoming'])}.")))
        if _ops.get("service_level_pct") is not None:
            ops_cards.append(card(
                "Service Level", _ops["service_level_pct"], percent=True,
                help_text=("Weighted by "
                           f"{pretty_label(_ops.get('service_level_weight'))} "
                           "(incoming/offered denominator).")))
        for key in ("answer_speed", "talk_duration", "waiting_time",
                    "handle_time"):
            col = _ops.get(key + "_col")
            if col and _ops.get(key) is not None:
                _label = pretty_label(col)
                _label = _label.replace(" (AVG)", "").replace(" Avg", "")
                ops_cards.append(card(
                    f"Weighted avg {_label}", _ops[key], exact_value=True,
                    help_text=("Weighted by "
                               f"{pretty_label(_ops.get(key + '_weight'))} "
                               f"over {format_number(len(df))} records.")))
        return ops_cards
    try:
        from src.domain_analytics import domain_analysis
        _domain = domain_analysis(df)
    except Exception:
        _domain = {"ok": False}
    _usable_domain_kpis = 0
    if _domain.get("ok") and _domain.get("kpis"):
        _usable_domain_kpis = sum(
            1 for _k, _v in _domain["kpis"].items()
            if _v is not None and str(_k) not in (
                "records", "respondents", "locations", "text_records",
                "nps_scale", "hottest_at", "peak_date")
            and not str(_k).endswith("_unit"))
    if _usable_domain_kpis >= 3:
        _dkpis = _domain["kpis"]
        _unit_for = {
            "avg_temperature": _dkpis.get("temperature_unit", ""),
            "max_temperature": _dkpis.get("temperature_unit", ""),
            "min_temperature": _dkpis.get("temperature_unit", ""),
            "avg_rainfall_per_record": _dkpis.get("rainfall_unit", ""),
            "max_rainfall_record": _dkpis.get("rainfall_unit", ""),
            "avg_wind_speed": _dkpis.get("wind_speed_unit", ""),
            "max_wind_speed": _dkpis.get("wind_speed_unit", ""),
            "avg_pressure": _dkpis.get("pressure_unit", ""),
        }
        for _key, _val in _dkpis.items():
            if len(cards) >= 6 or _val is None:
                continue
            if str(_key) in ("records", "respondents", "locations",
                             "text_records", "nps_scale", "hottest_at",
                             "peak_date") \
                    or str(_key).endswith("_unit"):
                continue  # Records card / unit metadata, not a KPI
            _label = pretty_label(str(_key))
            _help = None
            if _key == "nps":
                _label = "NPS (-100 to +100)"
                _help = ("NPS = % promoters (9–10) − % detractors "
                         "(0–6); passives (7–8) excluded. Not a "
                         "percent and not the average 0–10 score.")
            elif _key == "avg_nps_score":
                _label = "Average NPS response (0–10)"
                _help = ("Mean of the 0–10 recommend answers; NPS "
                         "itself is promoters − detractors.")
            elif _key == "max_drawdown_pct":
                _label = "Deepest max drawdown"
                _help = ("Worst peak-to-trough fall of the deepest-"
                         "drawdown symbol.")
            if isinstance(_val, (int, float)) and not isinstance(_val, bool):
                _unit = _unit_for.get(str(_key), "")
                _sym = currency_symbol(df)
                if _sym and any(h in str(_key).lower() for h in ("close","price","sales","profit","revenue","amount","balance","income","spending")):
                    _unit = _sym + _unit
                if "not stated" in str(_unit):
                    _unit = ""
                    _help = _help or "Unit not stated in file."
                cards.append(card(_label, float(_val),
                                  percent=("_pct" in str(_key) or str(_key).startswith("pct_")),
                                  unit=_unit, help_text=_help))
            elif isinstance(_val, str) and len(_val) <= 24:
                cards.append({"label": _label, "value": _val,
                              "exact": _val, "help": _val})
        if len(cards) >= 3:
            return enrich(cards)
    _kind = measure_kind(df, measure) if measure else "flow"
    if measure and _kind in ("level", "rate", "cumulative"):
        # Temperature/close/satisfaction/cumulative cases: average or
        # latest + range, never a summed total.
        if _kind == "cumulative":
            _latest = latest_value(df, measure,
                                   entity=_entity_col(df, prof))
            if _latest is not None:
                cards.append(card(f"Latest {pretty_label(measure)}",
                                  _latest))
        else:
            _avg = avg_card(measure)
            if _avg:
                cards.append(_avg)
        if _kind in ("level", "rate") and _is_money_col(measure):
            cards.append(card(
                f"Median {_kpi_base_label(measure)}",
                float(df[measure].median())))
        # Secondary measures first (attrition/rating/attendance for
        # HR, humidity/rainfall for weather): Highest/Lowest of the
        # headline used to waste two of six slots before any other
        # measure appeared. Range lives in the average card's help
        # via enrich/definitions; extremes only fill leftover slots.
        for col in ranked_secondary_cols(df, prof, measure):
            if len(cards) >= 6:
                break
            _k = measure_kind(df, col)
            if _k == "flow":
                cards.append(card(f"Total {pretty_label(col)}",
                                  float(df[col].sum())))
            elif _k == "binary":
                _rate, _w = weighted_mean(df, col)
                cards.append(card(f"{pretty_label(col)} rate",
                                  float(_rate * 100), percent=True,
                                  help_text=(f"Weighted by "
                                             f"{pretty_label(_w)}."
                                             if _w else None)))
            elif _k == "cumulative":
                _lat = latest_value(df, col, entity=_entity_col(df, prof))
                if _lat is not None:
                    cards.append(card(f"Latest {pretty_label(col)}", _lat))
            else:
                _avg = avg_card(col)
                if _avg:
                    cards.append(_avg)
        if len(cards) < 6:
            cards.append(card(f"Highest {pretty_label(measure)}",
                              float(df[measure].max()),
                              unit=_kpi_unit(df, measure)))
        if len(cards) < 6:
            cards.append(card(f"Lowest {pretty_label(measure)}",
                              float(df[measure].min()),
                              unit=_kpi_unit(df, measure)))
        _sym = currency_symbol(df)
        if _sym:
            for _c in cards:
                if any(h in _c["label"].lower() for h in
                       ("sales", "profit", "revenue", "amount", "price",
                        "salary", "cost", "fees", "close")) \
                        and not str(_c["value"]).startswith(_sym) \
                        and not str(_c["value"]).endswith("%"):
                    _c["value"] = _sym + str(_c["value"])
                    _c["exact"] = _sym + str(_c["exact"])
        return enrich(cards)
    if measure and not is_binary_measure(df, measure):
        _money = any(h in measure.lower() for h in
                     ("sales", "profit", "price", "salary", "amount",
                      "revenue", "cost", "fees"))
        _currency = currency_info(df)
        _unit = _currency["label"] if _money else ""
        _symbol = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(
            _currency.get("code") or "", "")
        _card = card(f"Total {pretty_label(measure)}",
                     float(df[measure].sum()))
        if _symbol:
            _card["value"] = _symbol + _card["value"]
            _card["exact"] = _symbol + _card["exact"]
        if _unit:
            _card["help"] += f" · {_unit}"
        cards.append(_card)
    profit = _find_numeric(prof, ["profit"])
    if profit and profit != measure:
        _pcard = card(f"Total {pretty_label(profit)}",
                      float(df[profit].sum()))
        _psymbol = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(
            currency_info(df).get("code") or "", "")
        if _psymbol:
            _pcard["value"] = _psymbol + _pcard["value"]
            _pcard["exact"] = _psymbol + _pcard["exact"]
            _pcard["help"] += f" · {currency_info(df)['label']}"
        cards.append(_pcard)
        if measure and df[measure].sum():
            margin = df[profit].sum() / df[measure].sum() * 100
            cards.append(card("Profit margin", margin, percent=True))
    if measure and order_count:
        _vals = set(pd.to_numeric(df[measure], errors="coerce")
                    .dropna().unique())
        if _vals and _vals <= {0, 1}:
            # Binary outcome (e.g. rca_correct): rate %, not "average 0.94".
            cards.append(card(f"{pretty_label(measure)} rate",
                              float(df[measure].mean() * 100),
                              percent=True))
        else:
            cards.append(card("Avg order value" if has_order_id
                              else f"Average {pretty_label(measure)}",
                              float(df[measure].sum() / order_count)))
    _wd, _weighted = weighted_discount(df)
    if _wd is not None:
        cards.append(card("Weighted avg discount" if _weighted
                          else "Avg discount", _wd, percent=True))
    quantity = _find_numeric(prof, ["quantity", "qty", "units"])
    if quantity and quantity != measure and len(cards) < 6:
        cards.append(card(f"Total {pretty_label(quantity)}",
                          float(df[quantity].sum())))
    # Generic domains (hospital/education): ranked secondary
    # measures (outcome rate, stay, satisfaction) so cards are not
    # just Records/Total/Average of one measure.
    _seen_labels = {c["label"].lower() for c in cards}
    for col in ranked_secondary_cols(df, prof, measure):
        if len(cards) >= 6:
            break
        _k = measure_kind(df, col)
        if _k == "flow":
            _new = card(f"Total {pretty_label(col)}",
                        float(df[col].sum()))
        elif _k == "binary":
            _rate, _w = weighted_mean(df, col)
            _new = card(f"{pretty_label(col)} rate",
                        float(_rate * 100), percent=True,
                        help_text=(f"Weighted by {pretty_label(_w)}."
                                   if _w else None))
        elif _k == "cumulative":
            continue
        else:
            _new = avg_card(col)
        if _new and _new["label"].lower() not in _seen_labels:
            cards.append(_new)
            _seen_labels.add(_new["label"].lower())
    _sym = currency_symbol(df)
    if _sym:
        for _c in cards:
            if any(h in _c["label"].lower() for h in ("sales","profit","revenue","amount","order value","price","salary","cost","fees")) and not str(_c["value"]).startswith(_sym) \
                        and not str(_c["value"]).endswith("%"):
                _c["value"] = _sym + str(_c["value"]); _c["exact"] = _sym + str(_c["exact"])
    return enrich(cards)


# Operational / low-value breakdowns: useful as filters, not headline
# charts. They only appear when the user asks for many charts.
_OPERATIONAL_HINTS = ("ship mode", "shipping", "country", "postal",
                      "source", "status", "notes", "remark", "comment",
                      "email", "phone")
_AUTO_CHARTS = 8


def dashboard_charts(df: pd.DataFrame,
                     chart_count: int | None = None) -> list[dict]:
    """Stakeholder chart set: varied measures, no repetition.

    Auto = up to 8 charts answering different questions:
    trend (sales over time), sales share by main category, profit by
    category, profit margin % by category, sales by next breakdown
    (region/segment), average discount % (or quantity), top ranking
    (sub-category/state/product), orders by segment/channel.
    Asking for more charts adds quantity/state/ship-mode/monthly-profit
    extras; asking for fewer keeps the highest-priority ones.
    Each spec carries aggregation + value_format so the Streamlit UI
    and the HTML export compute the SAME numbers when filtered.
    """
    prof = profile(df)
    measure = pick_measure(df, prof)
    profit = _find_numeric(prof, ["profit"])
    quantity = _find_numeric(prof, ["quantity", "qty", "units"])
    discount = _find_numeric(prof, ["discount"])
    charts: list[dict] = []
    seen: set[tuple] = set()
    limit = _AUTO_CHARTS if chart_count is None else max(
        1, min(chart_count, MAX_CHARTS))
    # When user explicitly asks for >8, extras may fill up to that.
    hard_limit = MAX_CHARTS if chart_count is not None else _AUTO_CHARTS

    categories = [c for c in prof.categorical_cols
                  if c not in prof.id_cols and not is_id_like(c)
                  and 1 < df[c].nunique() <= MAX_GROUPS]
    categories.sort(key=category_priority)
    main = categories[0] if categories else None
    meaningful = [c for c in categories
                  if not any(h in c.lower() for h in _OPERATIONAL_HINTS)]
    # One consistent order for the main category across every chart
    # (by main measure), so colors/positions do not swap between
    # sales, profit, margin and discount views.
    main_order = []
    if main and measure:
        _main_data = category_data(df, category=main, measure=measure,
                                   top_n=MAX_GROUPS)
        if not _main_data.empty:
            main_order = [str(v) for v in _main_data[main].tolist()]

    def _measure_core(col):
        tokens = str(col or "").lower().replace("_", " ").split()
        drop = {"new", "total", "latest", "cumulative", "daily",
                "monthly", "avg", "average", "sum", "count"}
        return " ".join(t for t in tokens if t not in drop)

    def add(title, data, x, kind, purpose, reason, chart_measure=None,
            group_by=None, aggregation="sum", denominator=None,
            value_format="number", auto=True, subtitle=None,
            has_other=False, y_values=None, series_entity=None,
            columns=None):
        key = (chart_measure or measure, group_by, aggregation)
        cap = limit if auto else hard_limit
        if data is None or data.empty or key in seen or len(charts) >= cap:
            return
        # Near-duplicate guard: 'New Deaths by State' and 'Latest
        # Total Deaths by State' tell the same story twice (flow vs
        # its own cumulative). Keep the first, skip the twin — the
        # slot goes to a different measure instead.
        _new_measure = chart_measure or measure
        if group_by and group_by != "__month__" and _new_measure:
            for _existing in charts:
                _old_measure = _existing.get("measure")
                if _existing.get("group_by") != group_by \
                        or not _old_measure \
                        or _measure_core(_old_measure) \
                        != _measure_core(_new_measure):
                    continue
                if {measure_kind(df, _old_measure),
                        measure_kind(df, _new_measure)} \
                        == {"cumulative", "flow"}:
                    return
        # Count/distribution/nunique values are record counts even
        # when the measure is money or a percent: "Orders by
        # Segment" is not ₹ and an Answer Rate distribution bar is
        # records per band, not a percent.
        _count_like = aggregation in ("count", "distribution",
                                      "nunique")
        if _count_like:
            value_format = "number"
        seen.add(key)
        if y_values:
            data = data.copy()
            for _col in y_values:
                if _col in data.columns:
                    data[_col] = data[_col].round(2)
        if "value" in data.columns:
            data = data.copy()
            # Percent to 0.1 point, money/count to whole units;
            # levels/rates (temperature, satisfaction, close) keep
            # decimals — rounding 30.4°C and 29.6°C both to 30
            # would erase the difference the chart exists to show.
            if value_format == "percent":
                data["value"] = data["value"].apply(
                    lambda v: float(f"{float(v):.1f}"))
            elif aggregation in ("mean", "last", "median") or \
                    float(data["value"].abs().max() or 0) < 100:
                data["value"] = data["value"].round(2)
            else:
                data["value"] = data["value"].round(0)
        _measure = chart_measure or measure
        _breakdown = (prof.date_cols[0] if group_by == "__month__"
                      and prof.date_cols else group_by)
        _subtitle = subtitle or chart_subtitle(
            measure=_measure, breakdown=_breakdown,
            aggregation=aggregation, kind=kind, groups=len(data),
has_other=has_other,
            value_format=value_format, denominator=denominator)
        charts.append({
            "title": title, "subtitle": _subtitle,
            "data": data, "x": x, "y": y_values or "value",
            "series_entity": series_entity,
            "kind": kind, "purpose": purpose,
            "default_chart": best_fit_chart_type(
                kind, data=data, x=x, y=y_values or "value",
                purpose=purpose, value_format=value_format),
            # reason kept for export/back-compat = the subtitle the
            # stakeholder actually reads (never a wrong 'share' claim
            # on an average/latest chart).
            "reason": _subtitle, "measure": _measure,
            "group_by": group_by, "aggregation": aggregation,
            "denominator": denominator, "value_format": value_format,
            "columns": columns,
            "entity": (_entity_col(df, prof)
                       if aggregation == "last"
                       and group_by == "__month__" else None),
            "combine": ("sum" if measure_kind(
                df, chart_measure or measure) == "cumulative"
                or "balance" in str(chart_measure or measure).lower()
                else "mean"),
            "currency_symbol": (currency_symbol(df)
                                if not _count_like
                                and value_format != "percent" and any(
                                    h in str(chart_measure or measure).lower()
                                    for h in ("sales", "profit", "price",
                                              "salary", "amount", "close",
                                              "revenue", "cost", "fees"))
                                else ""),
            "value_scale": (percent_scale(df, chart_measure or measure)
                            if aggregation == "distribution" else 1.0),
            "band_unit": (("%" if is_percent_measure(
                               df, chart_measure or measure)
                           else measure_unit(chart_measure or measure))
                          if aggregation == "distribution" else ""),
            "band_prefix": (currency_symbol(df)
                            if aggregation == "distribution"
                            and _is_money_col(chart_measure or measure)
                            else ""),
            "axis_label": ("Records" if aggregation in
                           ("count", "distribution") else
                           f"Distinct {pretty_label(chart_measure or measure)}"
                           if aggregation == "nunique" else
                           f"{pretty_label(chart_measure or measure)}"
                           + (" %" if value_format == "percent"
                              and "(%)" not in pretty_label(
                                  chart_measure or measure) else
                              (f" ({currency_info(df)['code']})"
                               if currency_info(df).get("code") else "")
                              if any(h in str(chart_measure or measure).lower()
                                     for h in ("sales", "profit", "price",
                                               "salary", "amount", "close",
                                               "revenue", "cost", "fees"))
                              else "")),
        })

    def breakdown(col, col_measure, agg="sum", denominator=None, top_n=10,
                  purpose=None, icon="🏆", title=None, reason=None,
                  value_format="number", auto=True, include_other=False,
                  order=None):
        if not col or not col_measure:
            return
        if agg == "sum" and measure_kind(df, col_measure) != "flow":
            agg = default_aggregation(df, col_measure)
        if agg in ("mean", "last", "max", "min"):
            purpose = "ranking"  # averages/latest are not shares
        data = category_data(df, category=col, measure=col_measure,
                             top_n=top_n, agg=agg, denominator=denominator,
                             include_other=include_other, order=order)
        groups = int(df[col].nunique())
        purpose = purpose or purpose_for(col)
        if title is None:
            prefix = f"Top {top_n} " if groups > top_n else ""
            title = (f"{icon} {prefix}{pretty_label(col)} by "
                     f"{pretty_label(col_measure)}"
                     if agg == "count" else
                     f"{icon} {pretty_label(col_measure)} by "
                     f"{pretty_label(col)}")
            if agg == "mean":
                title = (f"{icon} Average {pretty_label(col_measure)} "
                         f"by {pretty_label(col)}")
            if agg == "last":
                title = (f"{icon} Latest {pretty_label(col_measure)} "
                         f"by {pretty_label(col)}")
            if agg in ("max", "min"):
                title = (f"{icon} {'Highest' if agg == 'max' else 'Lowest'} "
                         f"{pretty_label(col_measure)} "
                         f"by {pretty_label(col)}")
            if agg == "ratio":
                title = f"{icon} Profit margin % by {pretty_label(col)}"
        add(title, data, col, "category", purpose,
            reason or ("Share of total." if purpose == "share"
                       else "Ranking — who is ahead."),
            chart_measure=col_measure, group_by=col, aggregation=agg,
            denominator=denominator, value_format=value_format, auto=auto,
            has_other=bool(include_other and groups > top_n))

    # Binary KPI (rca_correct/sla_met): rates, never summed counts.
    if measure and is_binary_measure(df, measure):
        from src.analyzer import is_audit_date as _is_audit
        if prof.date_cols and not _is_audit(prof.date_cols[0]):
            work = df.copy()
            work[prof.date_cols[0]] = pd.to_datetime(
                work[prof.date_cols[0]], errors="coerce")
            monthly = (work.dropna(subset=[prof.date_cols[0]])
                       .groupby(work[prof.date_cols[0]].dt.to_period("M"))
                       [measure].mean() * 100)
            trend = monthly.rename("value").reset_index()
            trend[trend.columns[0]] = trend[trend.columns[0]].astype(str)
            _cov = period_coverage(df)
            _partial = _partial_short(_cov)
            if len(trend) >= 2:
                add(f"📈 Monthly {pretty_label(measure)} rate %", trend,
                trend.columns[0], "trend", "trend",
                "Rate over time — volume changes do not fake a rise.",
                group_by="__month__", aggregation="mean",
                value_format="percent",
                subtitle=(f"Monthly {pretty_label(measure)} rate % · "
                          f"{len(trend)} months · rate over time, "
                          "volume does not fake a rise" + _partial))
        _binary_groups = [
            c for c in meaningful
            if df[c].nunique(dropna=True) < len(df)
            and not any(h in c.lower() for h in
                        ("first name", "last name", "username", "email"))][:3] + [
            c for c in prof.id_cols
            if 1 < df[c].nunique(dropna=True) <= MAX_GROUPS
            and df[c].nunique(dropna=True) < len(df)]
        for col in _binary_groups[:4]:
            data = (df.groupby(col)[measure].mean() * 100) \
                .rename("value").reset_index() \
                .sort_values("value", ascending=False)
            add(f"📊 {pretty_label(measure)} rate % by {pretty_label(col)}",
                data, col, "category", "ranking",
                "Success rate per group, not summed 1s.",
                group_by=col, aggregation="mean", value_format="percent")
        if main and df[main].nunique(dropna=True) < len(df) and not any(
                h in main.lower() for h in
                ("first name", "last name", "username", "email")):
            breakdown(main, measure, agg="count", purpose="share",
                      icon="🧾", include_other=True,
                      title=f"🧾 Records by {pretty_label(main)}",
                      reason="Volume behind each rate.")
        for col in prof.id_cols:
            if 1 < df[col].nunique(dropna=True) <= MAX_GROUPS and \
                    df[col].nunique(dropna=True) < len(df):
                _data = (df.groupby(col).size().rename("value")
                         .reset_index()
                         .sort_values("value", ascending=False))
                add(f"🧾 Records by {pretty_label(col)}", _data, col,
                    "category", "share", "Volume behind each rate.",
                    group_by=col, aggregation="count")
                break
        return charts[:limit] if chart_count is not None else charts

    # 1) Trend (cohort dates get a count-by-cohort chart instead)
    from src.analyzer import is_audit_date, is_cohort_date
    if prof.date_cols and is_cohort_date(prof.date_cols[0]) and not is_audit_date(prof.date_cols[0]):
        _work = df.copy()
        _work[prof.date_cols[0]] = pd.to_datetime(
            _work[prof.date_cols[0]], errors="coerce")
        _cohort = (_work.dropna(subset=[prof.date_cols[0]])
                   .groupby(_work[prof.date_cols[0]].dt.to_period("M"))
                   .size().rename("value").reset_index())
        if not _cohort.empty:
            _cohort[_cohort.columns[0]] = _cohort[
                _cohort.columns[0]].astype(str)
            add(f"📅 Records by {pretty_label(prof.date_cols[0])} month",
                _cohort, _cohort.columns[0], "trend", "trend",
                "Cohort size over time — measure totals by cohort "
                "month would be misleading.",
                group_by="__month__", aggregation="count",
                subtitle="Cohort size by month · records starting in "
                         "each month, not a measure trend")
    trend = trend_data(df, measure=measure)
    if not trend.empty:
        trend = trend.copy()
        trend[trend.columns[0]] = pd.to_datetime(
            trend[trend.columns[0]]).dt.strftime("%Y-%m")
        _tagg = default_aggregation(df, measure) if measure else "sum"
        _tword = {"mean": "average ", "last": "latest ",
                  "max": "highest ", "min": "lowest "}.get(_tagg, "")
        _cov = period_coverage(df)
        _partial = _partial_short(_cov)
        # Level/rate/cumulative over repeating entities (close by
        # symbol, temperature by city): one line per entity. A single
        # line would silently average different entities' prices.
        _entity_trend = entity_trend_data(df, measure,
                                          aggregation=_tagg) \
            if measure else None
        if _entity_trend:
            _ent = _entity_trend["entity"]
            _names = _entity_trend["entities"]
            add(f"📈 Monthly {_tword}{pretty_label(measure)} by "
                f"{pretty_label(_ent)}",
                _entity_trend["data"], "month", "trend", "trend",
                "One line per entity.", group_by="__month__",
                aggregation=_tagg, y_values=_names,
                series_entity=_ent,
                subtitle=(
                    f"{_tword.capitalize() or 'Monthly '}"
                    f"{pretty_label(measure)} · one line per "
                    f"{pretty_label(_ent)} · not averaged or summed "
                    f"across {plural_label(_ent)} · "
                    f"{len(_entity_trend['data'])} months" + _partial))
        else:
            # Single line: state exactly how entities were combined.
            _ent = _entity_col(df, prof) if measure else None
            _n_ent = int(df[_ent].nunique(dropna=True)) \
                if _ent and _ent in df.columns else 0
            _combine = ""
            if _ent and _n_ent > 1:
                if _tagg == "sum":
                    _combine = (f" · summed across {_n_ent} "
                                f"{pretty_label(_ent)} values")
                elif _tagg == "last" and measure_kind(df, measure) \
                        == "cumulative":
                    _combine = (f" · latest per {pretty_label(_ent)}, "
                                f"summed across {_n_ent} "
                                f"{pretty_label(_ent)} values")
                elif _tagg == "last":
                    _combine = (f" · mean across {_n_ent} "
                                f"{pretty_label(_ent)} values "
                                "(latest value of each, averaged — "
                                "not any single entity)")
                elif _tagg == "mean":
                    _combine = (f" · mean across {_n_ent} "
                                f"{pretty_label(_ent)} values")
            _subtitle = chart_subtitle(
                measure=measure,
                breakdown=prof.date_cols[0] if prof.date_cols else None,
                aggregation=_tagg, kind="trend", groups=len(trend))
            add(f"📈 Monthly {_tword}{pretty_label(measure)} trend",
                trend, trend.columns[0], "trend", "trend",
                "Direction over time.", group_by="__month__",
                aggregation=_tagg,
                subtitle=_subtitle + _combine + _partial)
    # 2) Sales share by main category (Other keeps the whole honest)
    if main and measure:
        breakdown(main, measure, purpose="share", include_other=True,
                  reason="Share of total.")
    # 3) Profit by main category (bar: compare money, not share again)
    if main and profit and profit != measure:
        breakdown(main, profit, purpose="ranking", icon="💰",
                  reason="Where the profit money comes from.",
                  order=main_order)
    # 4) Profit margin % by main category (efficiency, different story)
    if main and profit and measure and profit != measure:
        breakdown(main, profit, agg="ratio", denominator=measure,
                  purpose="ranking", icon="📊", value_format="percent",
                  reason="Profit per 100 of sales — efficiency, not size.",
                  order=main_order)
    # 5) Sales by next meaningful breakdown (region/segment/...)
    second = next((c for c in meaningful if c != main), None)
    if second and measure:
        breakdown(second, measure,
                  include_other=purpose_for(second) == "share",
                  reason="Share of total." if purpose_for(second) == "share"
                  else "Ranking — who is ahead.")
    # 6) Average discount % by main category, else quantity volume
    if main and discount:
        # Stored as fraction (0.03) or percent (3): normalize to percent
        # for display via a temporary scaled measure name is avoided by
        # scaling the aggregated values when needed.
        _series, _weighted = weighted_discount(df, group_by=main)
        data = _series.rename("value").rename_axis(main).reset_index()
        if main_order and not data.empty:
            rank = {v: i for i, v in enumerate(main_order)}
            data = data.sort_values(
                by=main, key=lambda col: col.astype(str).map(
                    lambda v: rank.get(v, len(rank))))
        _label = "Weighted avg discount %" if _weighted else "Average discount %"
        add(f"🏷️ {_label} by {pretty_label(main)}", data, main,
            "category", "ranking",
            ("Discount amount / gross value per group (large orders "
             "count more)." if _weighted else
             "Simple row-average discount per group."),
            chart_measure=discount, group_by=main,
            aggregation="weighted_mean" if _weighted else "mean",
            value_format="percent")
    elif main and quantity and quantity != measure:
        breakdown(main, quantity, purpose="ranking", icon="📦",
                  reason="Volume (units), next to money.")
    # 7) Top ranking: sub-category / state / product / salesperson
    ranking_col = next(
        (c for c in meaningful
         if c not in (main, second)
         and any(h in c.lower() for h in
                 ("sub category", "subcategory", "state", "product",
                  "salesperson", "seller", "city"))), None)
    if ranking_col and measure:
        breakdown(ranking_col, measure, purpose="ranking",
                  reason="Top contributors.")
    # 8) Orders by segment/channel/payment (count, not money again)
    count_col = next(
        (c for c in meaningful
         if c not in (main, second, ranking_col)
         and any(h in c.lower() for h in
                 ("segment", "channel", "payment", "type"))), None)
    if count_col:
        breakdown(count_col, measure, agg="count", purpose="share",
                  icon="🧾", include_other=True,
                  title=f"🧾 Orders by {pretty_label(count_col)}",
                  reason="Order volume share.")
    # Generic domains: only trend + 2 breakdowns is thin. Add varied
    # measures (rate/level averages, other flows, counts) up to 6.
    if main and len(charts) < 6:
        for col in prof.numeric_cols:
            if len(charts) >= 6 or col == measure:
                continue
            if measure_kind(df, col) == "cumulative" and not any(
                    h in main.lower() for h in
                    ("state", "symbol", "account", "city", "device",
                     "region", "country")):
                continue  # latest balance by category is nonsense
            vals = set(df[col].dropna().unique())
            binary = bool(vals) and vals <= {0, 1}
            level = binary or measure_kind(df, col) != "flow"
            if binary:
                data = (df.groupby(main)[col].mean() * 100) \
                    .rename("value").reset_index()
                add(f"📊 {pretty_label(col)} rate % by {pretty_label(main)}",
                    data, main, "category", "ranking",
                    "Rate per group — where outcomes differ.",
                    chart_measure=col, group_by=main,
                    aggregation="mean", value_format="percent")
            elif level:
                breakdown(main, col, agg=default_aggregation(df, col),
                          purpose="ranking", icon="📊",
                          reason="Level per group (average/latest, "
                                 "never summed).")
            else:
                breakdown(main, col, purpose="ranking", icon="📦",
                          reason="Another flow measure per group.")
        if len(charts) < 6 and measure:
            breakdown(main, measure, agg="mean", purpose="ranking",
                      icon="📊", reason="Average per group — size vs level.")
            breakdown(main, measure, agg="count", purpose="share",
                      icon="🧾", include_other=True,
                      title=f"🧾 Records by {pretty_label(main)}",
                      reason="Record volume share.")
        if len(charts) < 6 and measure:
            # Distribution (salary bands, marks bands): value counts of
            # the measure itself — real variety for thin files.
            vals = df[measure].dropna()
            if len(vals) >= 10:
                if vals.nunique() <= 12:
                    dist = vals.value_counts().sort_index()
                    data = pd.DataFrame(
                        {"band": [format_number(v) for v in dist.index],
                         "value": dist.values})
                else:
                    binned = pd.cut(vals, bins=8)
                    dist = binned.value_counts().sort_index()
                    data = pd.DataFrame(
                        {"band": [f"{format_number(i.left)}–"
                                  f"{format_number(i.right)}"
                                  for i in dist.index],
                         "value": dist.values})
                add(f"📊 {pretty_label(measure)} distribution", data,
                    "band", "category", "ranking",
                    "How values spread — bands, not totals.",
                    chart_measure=measure,
                    group_by="__distribution__",
                    aggregation="distribution",
                    subtitle=(f"Records per {pretty_label(measure)} "
                              "band · distribution, not a total"))
        for col in meaningful + [c for c in categories
                                 if c not in meaningful]:
            if len(charts) >= 6:
                break
            if col not in (main, second):
                breakdown(col, measure, agg="count", purpose="share",
                          icon="🧾", include_other=True,
                          title=f"🧾 Records by {pretty_label(col)}",
                          reason="Record volume share.")

    # No category/date to break down (call-center aggregate, pure
    # numeric file): zero charts is a defect, not a dashboard. Show
    # the call funnel / outcome share and distributions of the
    # measures that exist. Index/ID columns are never charted.
    if len(charts) < 3:
        _ops = call_center_metrics(df)
        if _ops.get("ok"):
            _stages = [(label, _ops[key], _ops[key + "_col"])
                       for label, key in (("Incoming", "incoming"),
                                          ("Answered", "answered"),
                                          ("Abandoned", "abandoned"))
                       if _ops.get(key) is not None
                       and _ops.get(key + "_col")]
            if len(_stages) >= 2:
                _data = pd.DataFrame(
                    {"stage": [x[0] for x in _stages],
                     "value": [x[1] for x in _stages]})
                add("📞 Call funnel — incoming, answered, abandoned",
                    _data, "stage", "category", "ranking",
                    "Call volume funnel.",
                    chart_measure=_stages[0][2], group_by="__totals__",
                    aggregation="totals",
                    columns=[x[2] for x in _stages],
                    subtitle=("Exact call totals · Incoming = "
                              "Answered + Abandoned · no date column, "
                              "so this is not a time trend"))
            _outcomes = [(label, _ops[key], _ops[key + "_col"])
                         for label, key in (("Answered", "answered"),
                                            ("Abandoned", "abandoned"))
                         if _ops.get(key) is not None
                         and _ops.get(key + "_col")]
            if len(_outcomes) == 2:
                _data = pd.DataFrame(
                    {"outcome": [x[0] for x in _outcomes],
                     "value": [x[1] for x in _outcomes]})
                add("📞 Answered vs abandoned share", _data, "outcome",
                    "category", "share", "Outcome share of incoming.",
                    chart_measure=_outcomes[0][2],
                    group_by="__totals__", aggregation="totals",
                    columns=[x[2] for x in _outcomes],
                    subtitle=(f"Answer rate {_ops['answer_rate_pct']:.1f}% · "
                              f"abandonment {_ops['abandonment_rate_pct']:.1f}% "
                              "of incoming calls"))
        # Distributions: how each key measure spreads across records.
        _dist_cols = []
        for _col in ([measure] if measure else []) + prof.numeric_cols:
            if _col and _col not in _dist_cols \
                    and measure_kind(df, _col) not in ("id", "geo",
                                                       "cumulative"):
                _dist_cols.append(_col)
        for _col in _dist_cols:
            if len(charts) >= 6:
                break
            if any(c.get("measure") == _col
                   and c.get("aggregation") == "distribution"
                   for c in charts):
                continue
            _vals = pd.to_numeric(df[_col], errors="coerce").dropna()
            if len(_vals) < 10 or _vals.nunique() < 4:
                continue
            _scale = percent_scale(df, _col)
            _vals = _vals * _scale
            try:
                _binned = pd.cut(_vals, bins=8)
            except ValueError:
                continue
            _counts = _binned.value_counts().sort_index()
            _fmt = (lambda v: f"{v:.1f}" if abs(v) < 100
                    else format_number(v))
            _data = pd.DataFrame(
                {"band": [f"{_fmt(i.left)}–{_fmt(i.right)}"
                          for i in _counts.index],
                 "value": _counts.values})
            _pct = is_percent_measure(df, _col)
            add(f"📊 {pretty_label(_col)} distribution", _data, "band",
                "category", "ranking", "How values spread.",
                chart_measure=_col, group_by="__distribution__",
                aggregation="distribution",
                # Bars are record counts; the band labels carry
                # the percent scale via value_scale/band_unit.
                value_format="number",
                subtitle=(f"Records per {pretty_label(_col)} band · "
                          f"{len(_vals):,} records · distribution, "
                          "not a total or time trend"))
    # Relationship/ID tables (inventory, film_actor): counts and
    # distinct entities per ID are meaningful; a last_update trend
    # is not. Add these whenever the dashboard would otherwise be thin.
    if not measure:
        _id_cols = [c for c in prof.id_cols
                    if df[c].nunique(dropna=True) > 1]
        for group_col in _id_cols:
            if len(charts) >= 6:
                break
            if df[group_col].nunique(dropna=True) <= MAX_GROUPS and \
                    df[group_col].nunique(dropna=True) < len(df):
                _data = (df.groupby(group_col).size().rename("value")
                         .reset_index()
                         .sort_values("value", ascending=False))
                add(f"🧾 Records by {pretty_label(group_col)}", _data,
                    group_col, "category", "share",
                    "Record volume per identifier.",
                    chart_measure=None, group_by=group_col,
                    aggregation="count",
                    subtitle=(f"Rows per {pretty_label(group_col)} · "
                              "relationship table, not a measure total"))
        for group_col in sorted(
                _id_cols, key=lambda c: df[c].nunique(dropna=True)):
            if df[group_col].nunique(dropna=True) >= len(df):
                continue  # unique key: distinct-per-row is always 1
            for distinct_col in _id_cols:
                if group_col == distinct_col or len(charts) >= 6:
                    continue
                _data = (df.groupby(group_col)[distinct_col].nunique()
                         .rename("value").reset_index()
                         .sort_values("value", ascending=False)
                         .head(10))
                if len(_data) < 2:
                    continue
                add(f"🔗 Distinct {pretty_label(distinct_col)} by "
                    f"{pretty_label(group_col)}", _data, group_col,
                    "category", "ranking",
                    "Distinct linked entities per identifier.",
                    chart_measure=distinct_col, group_by=group_col,
                    aggregation="nunique",
                    subtitle=(f"Distinct {pretty_label(distinct_col)} "
                              f"values per {pretty_label(group_col)} · "
                              "top 10 · IDs counted, never summed"))
        for group_col in _id_cols:
            if len(charts) >= 6:
                break
            if df[group_col].nunique(dropna=True) <= MAX_GROUPS:
                continue
            _data = (df.groupby(group_col).size().rename("value")
                     .reset_index()
                     .sort_values("value", ascending=False).head(10))
            if len(_data) and int(_data["value"].max()) <= 1:
                continue  # every ID appears once: no hub to rank
            add(f"🧾 Top {pretty_label(group_col)} by records", _data,
                group_col, "category", "ranking",
                "Most-linked identifier values.",
                chart_measure=None, group_by=group_col,
                aggregation="count",
                subtitle=(f"Rows per {pretty_label(group_col)} · "
                          "top 10 relationship hubs"))
    # ---- Extras only when user asks for more than the auto set
    if chart_count is not None and chart_count > _AUTO_CHARTS:
        if main and quantity and quantity != measure:
            breakdown(main, quantity, purpose="ranking", icon="📦",
                      reason="Volume (units), next to money.", auto=False)
        for col in categories:
            if col in (main, second, ranking_col, count_col):
                continue
            if measure:
                breakdown(col, measure, include_other=True, auto=False,
                          reason="Extra breakdown (you asked for more charts).")
        if profit and profit != measure:
            monthly = trend_data(df, measure=profit)
            if not monthly.empty:
                monthly = monthly.copy()
                monthly[monthly.columns[0]] = pd.to_datetime(
                    monthly[monthly.columns[0]]).dt.strftime("%Y-%m")
                add(f"💰 Monthly {pretty_label(profit)} trend", monthly,
                    monthly.columns[0], "trend", "trend",
                    "Monthly profit direction.", chart_measure=profit,
                    group_by="__month__", auto=False)
    return charts[:limit] if chart_count is not None else charts


def _partial_short(cov):
    """Short partial-month flag for chart subtitles (full note lives
    in Definitions/help; the long sentence truncated in captions)."""
    parts = []
    for edge in (cov.get("first"), cov.get("last")):
        if edge and edge.get("partial"):
            label = pd.Period(edge["period"], freq="M").strftime("%b %Y")
            parts.append(f"{label} partial month "
                         f"({edge['days_covered']}/{edge['days_in_month']}d)")
    parts = list(dict.fromkeys(parts))
    return (" · ⚠️ " + "; ".join(parts) if parts else "")


def thin_table_guidance(df: pd.DataFrame) -> str | None:
    """Guidance for ID/relationship tables with no real measure."""
    prof = profile(df)
    if prof.numeric_cols or not prof.id_cols:
        return None
    ids = ", ".join(pretty_label(c) for c in prof.id_cols[:5])
    return (f"This is a thin ID/relationship table ({ids}) with no "
            "numeric measure, so KPIs/charts show row and distinct-ID "
            "counts only. Join a related table on the shared ID "
            "(for example film, payment or rental) to add measures, "
            "categories and dates for a richer dashboard.")


def dashboard_plan(df: pd.DataFrame,
                   chart_count: int | None = None) -> dict:
    """One-call dashboard plan: KPIs + charts + how the count was decided."""
    charts = dashboard_charts(df, chart_count=chart_count)
    auto_total = len(dashboard_charts(df))
    guidance = thin_table_guidance(df)
    return {
        "guidance": guidance,
        "definitions": data_definitions(df),
        "qa_examples": qa_examples(df),
        "kpis": dashboard_kpis(df),
        "charts": charts,
        "chart_count": len(charts),
        "auto_chart_count": auto_total,
        "note": (f"Agent analyzed {len(df):,} rows and selected "
                 f"{len(charts)} chart(s)"
                 + (f" (data supports {auto_total}; you chose "
                    f"{chart_count})" if chart_count else
                    " based on the columns in your data")
                 + ". Each chart starts in its best-fit type — switch "
                   "any chart to bar/pie/donut/line/area/table."
                 + (f" {guidance}" if guidance else "")),
    }


_BULLET_CACHE: dict = {}


def bullet_insights(df: pd.DataFrame, horizon: int = 3,
                    measure: str | None = None) -> dict:
    """Cached wrapper: dashboard + HTML/PDF/Excel exports ask for the
    same insights within one session; recomputing on 1M rows each time
    dominated export time."""
    key = (dataset_fingerprint(df), horizon, measure)
    if key[0] is not None and key in _BULLET_CACHE:
        return _BULLET_CACHE[key]
    result = _bullet_insights_uncached(df, horizon, measure)
    if key[0] is not None:
        if len(_BULLET_CACHE) > 8:
            _BULLET_CACHE.clear()
        _BULLET_CACHE[key] = result
    return result


def _bullet_insights_uncached(df: pd.DataFrame, horizon: int = 3,
                              measure: str | None = None) -> dict:
    """Bullet sections for the dashboard: what is wrong, future, actions.

    Returns {"wrong": [...], "future": [...], "actions": [...],
    "key": [...]}. Every bullet carries a computed number. SLA / KPI
    drops get manage-and-improve steps, not just a warning.
    """
    from src.data_quality import data_quality
    from src.forecast import forecast
    from src.rca import kpi_drop_rca
    from src.recommend import recommendations

    prof = profile(df)
    if measure not in prof.numeric_cols:
        measure = pick_measure(df, prof)
    wrong: list[str] = []
    future: list[str] = []
    actions: list[str] = []

    dq = data_quality(df)
    for issue in dq["issues"]:
        # Stakeholder view: trivial issues (1 missing cell, constant
        # label column, normal big-order outliers) are not "what is
        # wrong" headlines — they stay in Advanced/data quality.
        if issue["check"] in ("constant_column", "outliers_iqr"):
            continue
        if issue["check"] == "missing_values" and dq["missing_pct"] < 0.1:
            continue
        wrong.append(issue["detail"])

    _ops = call_center_metrics(df)
    if _ops.get("ok"):
        if _ops.get("abandonment_rate_pct") is not None and \
                _ops["abandonment_rate_pct"] >= 5:
            wrong.append(
                f"Abandonment is {_ops['abandonment_rate_pct']:.1f}% "
                f"({format_number(_ops['abandoned'])} of "
                f"{format_number(_ops['incoming'])} incoming calls) — "
                "above a 5% operational review threshold; answer rate "
                f"is {_ops['answer_rate_pct']:.1f}%.")
            actions.append(
                "Reduce abandonment: (1) add capacity at peak queue "
                "times, (2) offer callback instead of long waits, "
                "(3) track abandonment and waiting time together "
                "weekly, (4) check whether service level improves "
                "without talk duration being rushed.")
        if _ops.get("service_level_pct") is not None and \
                _ops["service_level_pct"] < 80:
            wrong.append(
                f"Service level is {_ops['service_level_pct']:.1f}% "
                "(weighted by incoming calls) — below an 80% "
                "operational review threshold.")
        if _ops.get("reconciliation_rows"):
            wrong.append(
                "Call counts do not reconcile on "
                f"{_ops['reconciliation_rows']} row(s): Incoming != "
                "Answered + Abandoned there, so rates from those "
                "rows need source verification.")
        if not prof.date_cols:
            wrong.append(
                "No real date column: trend, forecast and month "
                "comparison are disabled for this call-center file; "
                "Index/row order is not time.")
    _guidance = thin_table_guidance(df)
    if _guidance:
        wrong.append(_guidance)
        actions.append(
            "Join a related table on the shared ID before drawing "
            "business conclusions from this relationship table alone.")
    recs = recommendations(df, horizon=horizon)
    rca = kpi_drop_rca(df)
    _rca_drop = bool(rca.get("ok") and rca.get("change_points", 0) < 0)
    for rec in recs:
        title = rec["title"]
        # A binary KPI drop is explained once by RCA below; a generic
        # weakest/drop recommendation from summed 1s contradicts it.
        if _rca_drop and any(w in title.lower()
                             for w in ("weakest", "dropping", "stable")):
            continue
        if any(w in title.lower() for w in ("dropping", "risk", "weakest")):
            wrong.append(f"{title} — {rec['evidence']}")
        if "missing" in title.lower() and dq["missing_pct"] >= 0.1:
            wrong.append(f"{title} — {rec['evidence']}")
        actions.append(f"{title}: " + " ".join(
            f"({i + 1}) {step}" for i, step in enumerate(rec["steps"])))

    if rca.get("ok"):
        if _rca_drop:
            # RCA first, and only the non-duplicated evidence: summary
            # already names the contributor, reasons repeat it.
            wrong.insert(0, rca["summary"])
            for reason in rca["reasons"]:
                if reason.startswith("Inside "):
                    wrong.insert(1, reason)
        kpi_name = str(rca.get("kpi", "KPI"))
        if "sla" in kpi_name.lower() or any(
                "sla" in c.lower() for c in df.columns):
            actions.append(
                "Improve and manage SLA: (1) work the segment causing "
                "most of the drop first (see RCA breakdown); (2) set a "
                "daily SLA board — tickets at risk of breaching today, "
                "owner named for each; (3) add capacity/queue priority "
                "for the breaching category before adding general staff; "
                "(4) review breached tickets weekly for repeat causes "
                "(waiting on customer, missing info, handoff delay) and "
                "fix the top cause; (5) track SLA % weekly and escalate "
                "if it falls two weeks in a row.")
        if _rca_drop:
            _sla = [a for a in actions if a.startswith("Improve and manage SLA")]
            actions = _sla + list(rca["steps"]) + \
                [a for a in actions if a not in _sla]

    _ysym = currency_symbol(df) if any(
        h in str(measure or "").lower() for h in
        ("sales", "profit", "revenue", "amount", "price", "close",
         "salary", "cost", "fees")) else ""
    yoy = ({"ok": False} if is_binary_measure(df, measure)
           else growth_summary(df, measure=measure))
    if yoy.get("ok"):
        offsets = yoy.get("category_offsets") or []
        neg = [o for o in offsets if o["change"] < 0]
        if neg and yoy["change"] > 0:
            wrong.append(
                "Growth is partly offset: " + ", ".join(
                    f"{o['category']} {_ysym}{format_number(o['change'])} YoY"
                    for o in neg) + " — headline growth hides this decline.")
            actions.append(
                f"Turn around {neg[0]['category']}: it fell "
                f"{_ysym}{format_number(abs(neg[0]['change']))} year-on-year while "
                "the total grew; check its price/stock/assortment before "
                "spending more on the growing categories.")
    fc = forecast(df, horizon=horizon, measure=measure)
    if fc.get("ok"):
        future.append(f"Single forecast model: {fc.get('model', fc['method'])} "
                      "(same numbers in chart, Q&A and exports).")
        _word = fc.get("period_word") or "average"
        _fsym = currency_symbol(df) if any(h in str(measure or "").lower() for h in ("sales","profit","revenue","amount","price","close","salary","cost","fees")) else ""
        future.append(
            f"{pretty_label(measure)} predicted {_word} for "
            f"{fc.get('period_label')}: "
            f"{_fsym}{format_number(fc.get('total_predicted'))} (plan range "
            f"{_fsym}{format_number(fc.get('total_lower'))}–"
            f"{_fsym}{format_number(fc.get('total_upper'))}).")
        _rows = list(fc["forecast"].itertuples())
        # Every forecast month belongs in Future insights: truncating
        # to 3 when horizon > 6 hid months the user asked for.
        for row in _rows:
            future.append(
                f"{row.month}: {pretty_label(measure)} predicted "
                f"~{_fsym}{format_number(row.predicted)} (plan range "
                f"{_fsym}{format_number(row.lower)}–"
                f"{_fsym}{format_number(row.upper)}).")
        if fc.get("aggregation_note"):
            future.append(fc["aggregation_note"])
        _eb = fc.get("entity_breakdown")
        if _eb is not None and not getattr(_eb, "empty", True):
            _ecol = _eb.columns[0]
            future.append("Per-entity forecast (not collapsed): " + "; ".join(
                f"{r[_ecol]} latest {_fsym}{format_number(r['latest'])}, forecast average {_fsym}{format_number(r['forecast_average'])}"
                for _, r in _eb.iterrows()) + ".")
        bt = fc.get("backtest") or {}
        if bt:
            bench = (fc.get("benchmark") or {}).get("backtest_mape_pct")
            _mape = bt.get("mape_pct")
            future.append(
                "Forecast trust check: selected-model backtest MAPE "
                + (f"{_mape:.1f}%" if _mape is not None else "not available")
                + " vs seasonal-naive benchmark "
                + (f"{bench}%" if bench is not None else "not available")
                + " — use the range, not one exact number.")
    else:
        future.append("Future prediction not shown: "
                      f"{fc.get('reason') or 'not possible on this data'}")

    # Anomaly alerts are a "what is wrong" signal too; saying
    # "no major problem" while the alerts panel lists spikes/drops
    # is a direct contradiction.
    try:
        from src.customer_analytics import anomaly_alerts
        _alerts = anomaly_alerts(df, measure=measure)
        if _alerts.get("ok") and len(_alerts.get("table", [])):
            wrong.append(_alerts["summary"] + " " + _alerts["limits"])
    except Exception:
        pass
    # Domain signals (stock drawdown, negative NPS, heat/AQI, epidemic
    # share) belong in the bullets too — otherwise a -45% drawdown
    # file still says "watch margin and the weakest segment".
    try:
        from src.domain_analytics import domain_analysis
        _domain = domain_analysis(df)
        if _domain.get("ok"):
            for _item in _domain.get("insights", []):
                if _item.get("score", 0) >= 55 and not any(
                        w in _item["insight"].lower()
                        for w in (" led ", "best", "healthy")):
                    wrong.append(f"{_item['insight']} — "
                                 f"{_item['evidence']}")
                    actions.append(f"{_item['insight']}: "
                                   f"{_item['action']}")
    except Exception:
        pass
    if not wrong:
        wrong.append("No major problem found in the headline numbers — "
                     "no sharp drop and no material data issue. Watch "
                     "the weakest segment in the charts.")
    return {"wrong": list(dict.fromkeys(wrong))[:6], "future": future,
            "actions": list(dict.fromkeys(actions))[:6],
            "key": insights(df)}


def qa_examples(df: pd.DataFrame) -> list[str]:
    """Column-aware Q&A examples — only entities/measures in THIS file.

    Generic across domains: never suggest Rahul/SLA/salesperson when
    those columns do not exist.
    """
    prof = profile(df)
    measure = pick_measure(df, prof)
    label = pretty_label(measure).replace("*", "").lower() if measure else "value"
    cats = [c for c in prof.categorical_cols
            if c not in prof.id_cols and 1 < df[c].nunique() <= 50]
    cats.sort(key=category_priority)
    examples = []
    if call_center_metrics(df).get("ok"):
        examples.extend([
            "what is the answer rate?",
            "what is the abandonment rate?",
            "what is the service level?",
            "average answer speed",
            "average talk duration",
            "average waiting time"])
        return examples[:6]
    if cats:
        main = cats[0]
        examples.append(f"which {main.lower()} has the highest {label} and why?")
        examples.append(f"{label} by {main.lower()}")
    ranking = next((c for c in cats if any(
        h in c.lower() for h in ("state", "city", "product", "salesperson",
                                 "seller", "customer", "employee"))), None)
    if ranking:
        examples.append(f"top 3 {ranking.lower()} by {label}")
    profit = _find_numeric(prof, ["profit"])
    segment = next((c for c in cats if "segment" in c.lower()), None)
    if profit and segment:
        examples.append(f"most profitable {segment.lower()}")
    if prof.date_cols and measure:
        examples.append("year-on-year growth")
        examples.append("predict next 3 months")
        _fc_label = (pretty_label(profit).replace("*", "").lower()
                     if profit else label)
        examples.append(f"predict {_fc_label} next year")
    sla = next((c for c in df.columns if "sla" in c.lower()), None)
    if sla:
        examples.append("SLA is dropping, how to increase it?")
    person = next((c for c in cats if any(
        h in c.lower() for h in ("salesperson", "seller", "employee"))), None)
    if person and len(df):
        top_person = df[person].dropna().astype(str).value_counts()
        if len(top_person):
            examples.append(f"{label} report for {top_person.index[0]} "
                            "past 5 months")
    return list(dict.fromkeys(examples))[:6]


def dashboard_filter_columns(df: pd.DataFrame, max_filters: int = 4) -> list[str]:
    """Categorical columns worth offering as dashboard filters.

    Meaningful breakdowns first (category/region/segment/...),
    2-50 distinct values, never ID columns. Pure/testable; the
    Streamlit page renders multiselects for these.
    """
    prof = profile(df)
    cols = [c for c in prof.categorical_cols
            if c not in prof.id_cols and not is_id_like(c)
            and 1 < df[c].nunique() <= MAX_GROUPS]
    cols.sort(key=category_priority)
    meaningful = [c for c in cols
                  if not any(h in c.lower() for h in _OPERATIONAL_HINTS)]
    return (meaningful or cols)[:max_filters]


def filter_banner_text(total_rows: int, shown_rows: int,
                       selections: dict | None = None,
                       date_range=None, full_date_range=None) -> str | None:
    """Prominent, truthful filter banner (None when nothing narrowed).

    A full-range date picker is not a filter; claiming "Filters
    applied: date range" on an unfiltered dashboard misleads.
    """
    parts = _filter_parts(selections, date_range, full_date_range)
    if not parts:
        return None
    return ("🔎 Filters applied: " + " · ".join(parts)
            + f" — showing {format_number(shown_rows)} of "
              f"{format_number(total_rows)} rows. KPIs, charts, "
              "insights, Q&A, forecast and exports use this filtered "
              "data only.")


def _filter_parts(selections, date_range, full_date_range) -> list:
    parts = [f"{pretty_label(c)} = {', '.join(map(str, v))}"
             for c, v in (selections or {}).items() if v]
    if date_range and len(date_range) == 2:
        narrowed = True
        if full_date_range and len(full_date_range) == 2:
            narrowed = (str(date_range[0]) > str(full_date_range[0])
                        or str(date_range[1]) < str(full_date_range[1]))
        if narrowed:
            parts.append(f"Date {date_range[0]} to {date_range[1]}")
    return parts


def filter_scope_text(total_rows: int, shown_rows: int,
                      selections: dict | None = None,
                      date_range=None, full_date_range=None) -> str:
    """Short per-section scope line, always truthful about row counts.

    Shown under every dashboard section (KPIs, insights, charts,
    industry, Q&A, forecast, exports) so a stakeholder never reads a
    filtered number as a whole-file number — or vice versa. The
    shown count must be the FILTERED count; passing the total here
    was the "Scope: showing 600 of 600" bug under a North filter.
    """
    parts = _filter_parts(selections, date_range, full_date_range)
    if not parts:
        return (f"Scope: all {format_number(total_rows)} rows — "
                "no filters applied.")
    return ("Scope: " + " · ".join(parts)
            + f" — {format_number(shown_rows)} of "
              f"{format_number(total_rows)} rows.")


def apply_dashboard_filters(df: pd.DataFrame, selections: dict | None = None,
                            date_range=None) -> pd.DataFrame:
    """Apply {column: [values]} + optional (start, end) date filter.

    Empty selection for a column means "all values" (no filtering),
    matching multiselect UX. Unknown columns are ignored.
    """
    out = df
    for col, values in (selections or {}).items():
        if col in out.columns and values:
            out = out[out[col].astype(str).isin([str(v) for v in values])]
    prof = profile(df)
    if date_range and prof.date_cols:
        start, end = date_range
        col = prof.date_cols[0]
        dates = pd.to_datetime(out[col], errors="coerce")
        if start is not None:
            out = out[dates >= pd.Timestamp(start)]
            dates = pd.to_datetime(out[col], errors="coerce")
        if end is not None:
            out = out[dates < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return out
