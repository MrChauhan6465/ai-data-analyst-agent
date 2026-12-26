"""Power BI export pack (honest alternative to a fake .pbix).

A real .pbix/.pbit is a proprietary Power BI Desktop artefact with an
embedded data model; generating one outside Power BI Desktop is not
reliably supported, so we never rename a zip to .pbix and pretend.
Instead this pack gives everything needed to build the report in
minutes: cleaned data (CSV), ready DAX measures that match the
agent's aggregation semantics, a Power Query (M) script, a model
schema JSON, and step-by-step README instructions.

Measure order is by stakeholder relevance, not file column order:
sales/profit before quantity, treatment cost before age, latest
close + volume before open/high/low, and the call funnel before
rates/durations.  Call-centre answer/abandonment rates are derived
from the call counts (never a simple average of a rate column),
service level and durations are volume-weighted, and a stock close
is the latest value (never an average of OHLC prices).

Privacy: the pack embeds the cleaned data rows — share it only with
people allowed to see that data.
"""
from __future__ import annotations

import io
import json
import re
import zipfile

import pandas as pd

from src.analyzer import (call_center_metrics, category_priority,
                          currency_symbol, is_percent_measure,
                          measure_kind, measure_unit, percent_scale,
                          pick_measure, pretty_label, profile,
                          weight_column_for)

MAX_PACK_ROWS = 500_000

# Person / contact / operational columns make poor headline bars and
# slicers even when they happen to be low-cardinality in a small file
# (a 12-row sample has 12 customer names; that is not a breakdown).
_PERSON_HINTS = ("customer name", "client name", "patient name",
                 "student name", "employee name", "user name",
                 "username", "first name", "last name", "full name",
                 "email", "phone", "address")
_OPERATIONAL_HINTS = ("currency", "source", "ship mode", "shipping",
                      "postal", "notes", "remark", "comment")


def _norm(column) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(column).lower()).strip()


def _dax_name(column: str) -> str:
    name = re.sub(r"[^A-Za-z0-9 ]+", " ", pretty_label(column)).strip()
    return re.sub(r"\s+", " ", name) or "Measure"


def dax_ref(table: str, column: str) -> str:
    """DAX column reference with ] and ' escaped by doubling."""
    return ("'" + str(table).replace("'", "''") + "'["
            + str(column).replace("]", "]]") + "]")


def _base_name(column: str) -> str:
    """Measure base name without a redundant aggregation prefix.

    avg_talk_duration -> Talk Duration (the label adds Weighted Avg),
    total_sales -> Sales (the label adds Total), margin_pct -> Margin
    (the % lives in the format string, not the name).
    """
    name = _dax_name(column)
    name = re.sub(r"^(?:Weighted\s+)?(?:Average|Avg|Total|Latest)\s+",
                  "", name, flags=re.I)
    name = re.sub(r"\s+(?:Pct|Percent)$", "", name, flags=re.I)
    if measure_unit(column) in ("°C", "°F"):
        # temperature_c -> Temperature (the °C is the format unit,
        # not a trailing "C" in the measure name).
        name = re.sub(r"\s+[CF]$", "", name)
    return name.strip() or "Measure"


def _is_ohlc(df: pd.DataFrame, prof) -> bool:
    names = {_norm(c) for c in prof.numeric_cols}
    return ("close" in names or "adj close" in names) and bool(
        names & {"open", "high", "low", "volume"})


def _measure_rank(df, col, prof, primary, call) -> int:
    """Stakeholder relevance tier (lower = shown first)."""
    name = _norm(col)
    tokens = set(name.split())
    if call.get("ok"):
        for tier, key in enumerate(
                ("incoming_col", "answered_col", "abandoned_col")):
            if col == call.get(key):
                return tier
        if "answer rate" in name:
            return 3
        if "abandon" in name and tokens & {"rate", "pct", "percent"}:
            return 4
        if "service level" in name or tokens & {"sla"}:
            return 5
        if tokens & {"talk", "handle", "handling", "aht", "waiting",
                     "wait", "queue"} or "answer speed" in name:
            return 6
    if _is_ohlc(df, prof):
        if name in ("close", "adj close", "closing price"):
            return 0
        if name == "volume":
            return 1
        if name in ("open", "high", "low"):
            return 90 + ("open", "high", "low").index(name)
    if col == primary:
        return 5
    kind = measure_kind(df, col)
    if tokens & {"sales", "revenue", "turnover", "gmv"}:
        return 10
    if "profit" in tokens:
        return 11
    if tokens & {"amount", "income", "billing", "fees", "fee",
                 "charges", "charge"}:
        return 12
    if tokens & {"cost", "expense", "expenses", "spending", "spend"}:
        return 13
    if tokens & {"salary", "payroll", "wage", "wages"}:
        return 14
    if tokens & {"cases", "admissions", "deaths", "recoveries",
                 "patients", "orders", "tickets", "bookings",
                 "enrolments", "enrollments"}:
        return 16
    if tokens & {"temperature", "rainfall", "aqi", "rating",
                 "satisfaction", "csat", "sla", "nps"} \
            or "service level" in name:
        return 20
    if tokens & {"age", "experience", "tenure", "height", "weight",
                 "bmi"}:
        return 70
    if tokens & {"quantity", "qty", "units", "volume"}:
        return 40
    if kind == "flow":
        return 25
    if kind == "cumulative":
        return 35
    if kind == "binary":
        return 60
    if kind == "rate":
        return 50
    return 45  # generic level


def _format_string(df, col, label, kind, percent=False) -> str:
    """Power BI format string: currency only when the file states
    one, percent as a fraction format, units from the column name."""
    if percent:
        return "0.0%"
    name = _norm(col) if col else _norm(label)
    tokens = set(name.split())
    unit = measure_unit(col) if col else ""
    if unit and unit != "%":
        return f'0.0" {unit}"'
    for hints, suffix, decimals in (
            ({"minutes", "minute", "mins", "min"}, " min", 1),
            ({"seconds", "second", "secs", "sec"}, " sec", 0),
            ({"hours", "hour", "hrs"}, " hrs", 1),
            ({"days", "day"}, " days", 1),
            ({"kg"}, " kg", 1), ({"km"}, " km", 1),
            ({"years", "year"}, " years", 1)):
        if tokens & hints:
            return f'#,##0.{"0" * decimals}"{suffix}"' if decimals \
                else f'#,##0"{suffix}"'
    if "age" in tokens:
        return '0.0" years"'
    money = bool(tokens & {"sales", "profit", "revenue", "amount",
                           "cost", "fees", "fee", "salary", "price",
                           "close", "open", "high", "low", "balance",
                           "income", "spending", "billing", "charge",
                           "charges", "turnover", "wage", "wages"})
    symbol = currency_symbol(df) if money else ""
    # Prices / averages keep paise-cents; summed money reads whole.
    decimals = kind != "flow" or bool(
        tokens & {"price", "close", "open", "high", "low"})
    return f"{symbol}#,##0.00" if decimals else f"{symbol}#,##0"


def _weighted_expr(df, table, col, weight) -> str:
    """Volume-weighted average; blank rate/weight rows excluded from
    both numerator and denominator (a simple AVERAGE would let a
    10-call day outweigh a 100-call day)."""
    ref, wref = dax_ref(table, col), dax_ref(table, weight)
    keep = (f"FILTER('{table.replace(chr(39), chr(39) * 2)}', "
            f"NOT ISBLANK({ref}) && NOT ISBLANK({wref}))")
    expr = (f"DIVIDE(SUMX({keep}, {ref} * {wref}), "
            f"SUMX({keep}, {wref}))")
    if is_percent_measure(df, col) and percent_scale(df, col) == 1:
        expr += " / 100"  # stored as 80 meaning 80%; format is 0.0%
    return expr


def _latest_expr(df, table, col, prof, combine="AVERAGE") -> str:
    """Value at the latest date in the current filter context.

    AVERAGE for a price (latest close per symbol, averaged only if
    several symbols are selected — slice by symbol for one price);
    SUM for a cumulative/balance (latest per entity, added up).
    """
    date_ref = dax_ref(table, prof.date_cols[0])
    return (f"VAR LatestDate = MAX({date_ref}) "
            f"RETURN CALCULATE({combine}({dax_ref(table, col)}), "
            f"{date_ref} = LatestDate)")


def powerbi_measures(df: pd.DataFrame, table: str = "Data") -> list:
    """Ordered measure specs: [{column, label, expression,
    format_string, rank}] including derived measures (profit margin,
    call-centre answer/abandonment rates).  This is the single
    ordering both the DAX pack and the PBIP project consume, so the
    cards, bar and line visuals all use the primary measure."""
    prof = profile(df)
    call = call_center_metrics(df)
    primary = pick_measure(df, prof)
    order = {col: i for i, col in enumerate(prof.numeric_cols)}
    ranked = sorted(
        prof.numeric_cols,
        key=lambda c: (_measure_rank(df, c, prof, primary, call),
                       order[c]))[:15]
    specs = []
    for col in ranked:
        kind = measure_kind(df, col)
        name = _norm(col)
        tokens = set(name.split())
        base = _base_name(col)
        ref = dax_ref(table, col)
        percent = is_percent_measure(df, col) or kind == "binary"
        weight = weight_column_for(df, col)
        # Call-centre rates reconcile from counts, never averaged.
        if call.get("ok") and "answer rate" in name \
                and call.get("answered_col") and call.get("incoming_col"):
            label = "Answer Rate"
            expr = (f"DIVIDE(SUM({dax_ref(table, call['answered_col'])}), "
                    f"SUM({dax_ref(table, call['incoming_col'])}))")
            percent = True
        elif call.get("ok") and "abandon" in name \
                and tokens & {"rate", "pct", "percent"} \
                and call.get("abandoned_col") and call.get("incoming_col"):
            label = "Abandonment Rate"
            expr = (f"DIVIDE(SUM({dax_ref(table, call['abandoned_col'])}), "
                    f"SUM({dax_ref(table, call['incoming_col'])}))")
            percent = True
        elif weight:
            expr = _weighted_expr(df, table, col, weight)
            label = base if ("service level" in name
                             or tokens & {"sla"}) \
                else f"Weighted Avg {base}"
        elif kind == "flow":
            label, expr = f"Total {base}", f"SUM({ref})"
        elif kind == "cumulative" and prof.date_cols:
            label = f"Latest {base}"
            expr = _latest_expr(df, table, col, prof, combine="SUM")
        elif name in ("close", "adj close", "closing price", "open") \
                and prof.date_cols:
            label = f"Latest {base}"
            expr = _latest_expr(df, table, col, prof)
        elif name == "high":
            label, expr = f"Highest {base}", f"MAX({ref})"
        elif name == "low":
            label, expr = f"Lowest {base}", f"MIN({ref})"
        elif kind == "binary":
            label, expr = f"{base} Rate", f"AVERAGE({ref})"
        else:
            label = f"Average {base}"
            expr = f"AVERAGE({ref})"
            if percent and percent_scale(df, col) == 1:
                expr += " / 100"
        specs.append({
            "column": col, "label": label, "expression": expr,
            "format_string": _format_string(df, col, label, kind,
                                            percent=percent),
            "rank": _measure_rank(df, col, prof, primary, call),
            "_order": order[col],
        })
    # Derived: profit margin right after profit.
    cols = {_norm(c): c for c in prof.numeric_cols}
    sales = next((cols[k] for k in cols
                  if "sales" in k.split() or "revenue" in k.split()),
                 None)
    profit = next((cols[k] for k in cols if "profit" in k.split()),
                  None)
    if sales and profit and sales != profit:
        specs.append({
            "column": None, "label": "Profit Margin %",
            "expression": (f"DIVIDE(SUM({dax_ref(table, profit)}), "
                           f"SUM({dax_ref(table, sales)}))"),
            "format_string": "0.0%", "rank": 12, "_order": 999})
    # Derived call rates when the file has counts but no rate column.
    if call.get("ok") and call.get("incoming_col"):
        labels = {s["label"].lower() for s in specs}
        for label, key, rank in (("Answer Rate", "answered_col", 3),
                                 ("Abandonment Rate",
                                  "abandoned_col", 4)):
            if call.get(key) and label.lower() not in labels:
                specs.append({
                    "column": None, "label": label,
                    "expression": (
                        f"DIVIDE(SUM({dax_ref(table, call[key])}), "
                        f"SUM({dax_ref(table, call['incoming_col'])}))"),
                    "format_string": "0.0%", "rank": rank,
                    "_order": 998})
    specs.sort(key=lambda s: (s["rank"], s["_order"]))
    # Unique labels: sales_amount / Sales Amount / sales-amount must
    # not create three identical measure names.
    used = {"records"}
    for spec in specs:
        label, base, i = spec["label"], spec["label"], 2
        while label.lower() in used:
            label = f"{base} ({i})"; i += 1
        used.add(label.lower())
        spec["label"] = label
        del spec["_order"]
    return specs


def measure_labels(df: pd.DataFrame) -> list:
    """[(column, unique measure label)] in relevance order."""
    return [(s["column"], s["label"]) for s in powerbi_measures(df)
            if s["column"] is not None]


def primary_measure_labels(df: pd.DataFrame, limit: int = 4) -> list:
    """Card-worthy measures: relevance order, open/high/low excluded
    (a card averaging OHLC prices is the defect this guards)."""
    out = []
    for spec in powerbi_measures(df):
        if spec["column"] is not None \
                and _norm(spec["column"]) in ("open", "high", "low"):
            continue
        out.append(spec["label"])
        if len(out) >= limit:
            break
    return out


def _category_candidates(df, prof) -> list:
    """Low-cardinality meaningful categories, best first.

    Excludes IDs, person/contact columns and high-cardinality
    columns (customer_name with hundreds of values is a lookup, not
    a breakdown); 2-20 groups only, so a bar/slicer stays readable.
    """
    scored = []
    for col in prof.categorical_cols:
        if col in prof.id_cols or col in prof.text_cols:
            continue
        name = _norm(col)
        if any(h in name for h in _PERSON_HINTS):
            continue
        if name == "id" or name.endswith(" id") or "code" in name.split():
            continue
        groups = int(df[col].nunique(dropna=True))
        if not 2 <= groups <= 20:
            continue
        if groups >= len(df) and len(df) > 20:
            continue  # every row its own group: a lookup, not a slice
        score = category_priority(col)
        if any(h in name for h in _OPERATIONAL_HINTS):
            score += 60
        if groups > 12:
            score += 20
        scored.append((score, groups, col))
    return [col for _s, _g, col in sorted(scored)]


def primary_category_column(df: pd.DataFrame):
    """Best bar-chart category (category/region/segment/symbol...),
    or None when nothing low-cardinality and meaningful exists."""
    candidates = _category_candidates(df, profile(df))
    return candidates[0] if candidates else None


def slicer_category_column(df: pd.DataFrame, exclude=None):
    """Best slicer category, preferring one different from the bar
    category; falls back to the bar category itself (filtering a
    region bar by region is still useful).  None = no safe slicer."""
    candidates = _category_candidates(df, profile(df))
    for col in candidates:
        if col != exclude:
            return col
    return candidates[0] if candidates else None


def dax_measures(df: pd.DataFrame, table: str = "Data") -> str:
    lines = [
        "-- DAX measures generated by AI Data Analyst Agent, in",
        "-- stakeholder-relevance order (primary measure first).",
        "-- Aggregation matches the agent: flows SUM, rates/levels",
        "-- AVERAGE, cumulative/balance and stock close LATEST",
        "-- (never summed/averaged), call-centre rates derived from",
        "-- counts and durations/service level volume-weighted.",
        "-- Set each measure's format (Modeling > Format) to the",
        "-- Format string noted above it; percent measures return",
        "-- fractions, so 0.0% displays them correctly.",
        "-- Format: #,##0",
        f"Records = COUNTROWS('{table}')",
    ]
    for spec in powerbi_measures(df, table=table):
        lines.append(f"-- Format: {spec['format_string']}")
        lines.append(f"{spec['label']} = {spec['expression']}")
    return "\n".join(lines) + "\n"


def power_query_m(csv_name: str = "cleaned_data.csv") -> str:
    return f'''// Power Query (M) — paste into Power BI Desktop:
// Home > Transform data > New Source > Blank Query > Advanced Editor.
// Replace the file path with where you saved {csv_name}.
let
    Source = Csv.Document(
        File.Contents("C:\\\\path\\\\to\\\\{csv_name}"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true])
in
    Promoted
'''


def model_schema(df: pd.DataFrame) -> dict:
    prof = profile(df)
    return {
        "table": "Data",
        "rows": int(len(df)),
        "embedded_rows": int(min(len(df), MAX_PACK_ROWS)),
        "truncated": bool(len(df) > MAX_PACK_ROWS),
        "columns": [{"name": str(c), "dtype": str(df[c].dtype),
                     "role": ("date" if c in prof.date_cols else
                              "measure" if c in prof.numeric_cols else
                              "identifier" if c in prof.id_cols else
                              "category")}
                    for c in df.columns],
        "measures": [{"label": s["label"], "column": s["column"],
                      "format_string": s["format_string"]}
                     for s in powerbi_measures(df)],
        "primary_measure": (primary_measure_labels(df, 1) or [None])[0],
        "bar_category": primary_category_column(df),
        "slicer_category": slicer_category_column(
            df, exclude=primary_category_column(df)),
        "contains_raw_data": True,
        "privacy_warning": "cleaned_data.csv embeds data rows; share "
                           "only with people allowed to see them.",
    }


def build_powerbi_pack(df: pd.DataFrame, title: str = "Dashboard") -> bytes:
    truncated = len(df) > MAX_PACK_ROWS
    data = df.head(MAX_PACK_ROWS)
    prof = profile(df)
    specs = powerbi_measures(df)
    cards = primary_measure_labels(df, 3)
    primary = cards[0] if cards else "Records"
    bar_cat = primary_category_column(df)
    slicer_cat = slicer_category_column(df, exclude=bar_cat)
    date_col = prof.date_cols[0] if prof.date_cols else None
    format_rows = "\n".join(
        f"| {s['label']} | `{s['format_string']}` |" for s in specs)
    visuals = [f"KPI cards: Records" + (f", {', '.join(cards)}"
                                        if cards else "")]
    if bar_cat:
        visuals.append(f"bar chart: {primary} by {pretty_label(bar_cat)}")
    if date_col:
        visuals.append(f"line chart: {primary} by "
                       f"{pretty_label(date_col)}")
    if slicer_cat:
        visuals.append(f"slicer: {pretty_label(slicer_cat)}")
    readme = f"""# Power BI pack — {title}

Generated by AI Data Analyst Agent. This is **not** a .pbix file:
Power BI report files must be created in Power BI Desktop. This pack
contains everything to build the same report in minutes.

## Contents
- `cleaned_data.csv` — cleaned data ({len(data):,} rows
  {", truncated at pack limit" if truncated else ""}).
  **Privacy: this file embeds your data rows. Share only with people
  allowed to see that data.**
- `measures.dax` — ready measures in stakeholder-relevance order
  (primary measure first), matching the agent's aggregation rules:
  flows summed, rates averaged, balances and stock close latest,
  call-centre rates derived from counts, durations weighted.
- `power_query.m` — Power Query script to load the CSV.
- `model_schema.json` — column roles (measure/category/date/id),
  measure format strings and the recommended visuals.

## Build the report (5 minutes)
1. Open Power BI Desktop > Get data > Text/CSV > `cleaned_data.csv`
   (or paste `power_query.m` via Transform data > Blank Query >
   Advanced Editor and fix the file path).
2. Rename the table to `Data`.
3. Modeling > New measure: paste each measure from `measures.dax`,
   then set its format (Modeling > Format) from this table.
   Percent measures return fractions, so `0.0%` is correct; a
   currency symbol appears only when your file states a currency —
   otherwise apply your own currency format to the money measures.

| Measure | Format string |
| --- | --- |
| Records | `#,##0` |
{format_rows}
4. Add visuals: {"; ".join(visuals)}.
5. File > Save as `.pbix`, or publish to Power BI Service.
"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        safe_data = data.copy()
        for _c in safe_data.columns:
            if safe_data[_c].dtype == object:
                safe_data[_c] = safe_data[_c].apply(
                    lambda v: "'" + v if isinstance(v, str)
                    and v[:1] in ("=", "+", "-", "@") else v)
        zf.writestr("cleaned_data.csv", safe_data.to_csv(index=False))
        zf.writestr("measures.dax", dax_measures(df))
        zf.writestr("power_query.m", power_query_m())
        zf.writestr("model_schema.json",
                    json.dumps(model_schema(df), indent=2))
        zf.writestr("README-POWERBI.md", readme)
    return buffer.getvalue()
