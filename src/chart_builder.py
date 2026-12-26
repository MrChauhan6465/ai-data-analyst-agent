"""User-requested custom dashboard / chart builder.

The user picks measure, breakdown, aggregation, chart type, top-N and
filters, adds/removes charts, and the layout lives in session state
and travels into HTML/PDF/Excel exports. Pure logic here (no
Streamlit) so it is unit-testable; app.py renders the controls.
"""
from __future__ import annotations

import pandas as pd

from src.analyzer import (category_data, currency_symbol,
                          default_aggregation,
                          entity_trend_data, measure_kind,
                          monthly_measure_series, period_coverage,
                          pick_measure, plural_label, pretty_label, profile,
                          trend_data)
from src.charts import available_chart_types, chart_subtitle

AGGREGATIONS = ("sum", "mean", "count", "median", "min", "max", "last")
CHART_TYPES = ("Bar", "Horizontal bar", "Pie", "Donut", "Line", "Area",
               "Table")


def builder_options(df: pd.DataFrame) -> dict:
    """Safe measure/breakdown choices for the custom chart builder."""
    prof = profile(df)
    breakdowns = [c for c in prof.categorical_cols
                  if 1 < df[c].nunique(dropna=True) <= 200]
    if prof.date_cols:
        breakdowns = breakdowns + [f"{prof.date_cols[0]} (monthly)"]
    return {"measures": prof.numeric_cols, "breakdowns": breakdowns,
            "aggregations": list(AGGREGATIONS),
            "chart_types": list(CHART_TYPES),
            "filter_columns": [c for c in prof.categorical_cols
                               if c not in prof.id_cols
                               and 1 < df[c].nunique(dropna=True) <= 50],
            "default_measure": pick_measure(df, prof),
            "default_aggregation": default_aggregation(
                df, pick_measure(df, prof)),
            # Per-measure kind-correct default: temperature/satisfaction
            # -> mean, close/cumulative -> last (latest), sales -> sum.
            # The UI must start from these, never blanket "sum".
            "default_aggregations": {
                c: default_aggregation(df, c)
                for c in prof.numeric_cols}}


def make_chart_spec(df: pd.DataFrame, measure: str | None,
                    breakdown: str | None, chart_type: str = "Bar",
                    aggregation: str | None = None, top_n: int = 10,
                    filters: dict | None = None,
                    title: str | None = None) -> dict:
    """Validate user choices against the real columns; build the data.

    aggregation=None means the kind-correct default for the measure
    (mean for temperature/satisfaction/rates, last/latest for close
    and cumulative totals, sum only for flows) — never blanket sum.
    """
    try:
        top_n = max(1, min(50, int(top_n)))
    except (TypeError, ValueError):
        top_n = 10
    options = builder_options(df)
    if aggregation is None:
        aggregation = (default_aggregation(df, measure)
                       if measure else "count")
    if aggregation not in AGGREGATIONS:
        return {"ok": False, "reason": f"Aggregation must be one of {AGGREGATIONS}"}
    if chart_type not in CHART_TYPES:
        return {"ok": False, "reason": f"Chart type must be one of {CHART_TYPES}"}
    if aggregation != "count" and measure not in options["measures"]:
        return {"ok": False,
                "reason": f"Measure '{measure}' is not a numeric column. "
                          f"Available: {', '.join(options['measures']) or 'none'}"}
    if breakdown not in options["breakdowns"]:
        # Refreshing an existing chart on filtered data: the breakdown
        # column may now have a single value (e.g. region filtered to
        # North) — that is a valid one-bar chart, not a refusal.
        prof = profile(df)
        base = breakdown[:-len(" (monthly)")] \
            if isinstance(breakdown, str) \
            and breakdown.endswith(" (monthly)") else breakdown
        if base not in prof.categorical_cols \
                and base not in prof.date_cols:
            return {"ok": False,
                    "reason": f"Breakdown '{breakdown}' is not available. "
                              f"Available: {', '.join(options['breakdowns']) or 'none'}"}
    work = df
    applied = {}
    for col, values in (filters or {}).items():
        if col not in df.columns or not values:
            continue
        vals = [str(v) for v in values]
        work = work[work[col].astype(str).isin(vals)]
        applied[col] = vals
    if work.empty:
        return {"ok": False, "reason": "No rows match the chosen filters."}
    is_time = breakdown.endswith(" (monthly)")
    y_values = None
    series_entity = None
    if is_time:
        date_col = breakdown[:-len(" (monthly)")]
        # Level/rate/cumulative over repeating entities (close by
        # symbol): one line per entity, never a silent mean across
        # entities presented as 'the' latest close.
        _entity_trend = entity_trend_data(work, measure,
                                          aggregation=aggregation) \
            if aggregation != "count" else None
        if _entity_trend:
            data = _entity_trend["data"]
            y_values = _entity_trend["entities"]
            series_entity = _entity_trend["entity"]
        else:
            tmp = work.copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna(subset=[date_col])
            grouped = tmp.groupby(tmp[date_col].dt.to_period("M"))
            if aggregation == "count":
                series = grouped.size()
            elif aggregation == "median":
                series = grouped[measure].median()
            else:
                series = monthly_measure_series(tmp, measure,
                                                aggregation=aggregation)
                series.index = series.index.to_period("M")
            data = series.reset_index()
            data.columns = ["month", "value"]
            data["month"] = data["month"].astype(str)
        x, kind = "month", "trend"
        if chart_type in ("Pie", "Donut"):
            chart_type = "Line"  # pie of a time series misleads
    else:
        if aggregation == "count":
            data = category_data(work, category=breakdown, agg="count",
                                 top_n=top_n, include_other=True)
        elif aggregation in ("sum", "mean", "last", "max", "min"):
            data = category_data(work, category=breakdown, measure=measure,
                                 agg=aggregation, top_n=top_n,
                                 include_other=aggregation == "sum")
        else:
            series = getattr(work.groupby(breakdown)[measure],
                             aggregation)().sort_values(ascending=False)
            data = series.head(top_n).reset_index().rename(
                columns={series.name or 0: "value"})
        x, kind = breakdown, "category"
        if chart_type in ("Pie", "Donut") and (data["value"] < 0).any():
            chart_type = "Bar"
    if data.empty:
        return {"ok": False, "reason": "No data for that combination."}
    measure_label = "Count" if aggregation == "count" else pretty_label(measure)
    _agg_word = {"mean": "Average", "last": "Latest", "sum": "Total",
                 "count": "Count", "median": "Median", "max": "Highest",
                 "min": "Lowest"}.get(aggregation, aggregation.title())
    subtitle = chart_subtitle(
        measure=measure, breakdown=breakdown, aggregation=aggregation,
        kind=kind, groups=len(data),
        has_other=bool(aggregation in ("sum", "count")
                       and not is_time
                       and work[breakdown].nunique(dropna=True) > top_n
                       and x in data.columns
                       and (data[x].astype(str) == "Other").any()))
    if y_values and series_entity:
        subtitle = (f"{_agg_word} {measure_label} per "
                    f"{pretty_label(series_entity)} each month · one "
                    f"line per {pretty_label(series_entity)} "
                    f"({len(y_values)}: {', '.join(y_values)}) · not "
                    f"averaged or summed across "
                    f"{plural_label(series_entity)} · {len(data)} months")
    if is_time:
        _cov = period_coverage(work)
        if _cov["note"]:
            subtitle += (f" · {_cov['note']} — not directly "
                         "comparable with full months")
    if aggregation == "sum" and measure \
            and measure_kind(df, measure) != "flow":
        subtitle += (" · ⚠️ Sum chosen by you — this measure is a "
                     "level/rate, usually shown as average or latest")
    spec = {"ok": True, "measure": measure, "breakdown": breakdown,
            "aggregation": aggregation, "chart_type": chart_type,
            "top_n": int(top_n), "filters": applied, "kind": kind,
            "x": x, "y": y_values or "value", "data": data,
            "series_entity": series_entity, "subtitle": subtitle,
            "currency_symbol": (currency_symbol(df)
                                if aggregation != "count" and any(
                                    h in str(measure or "").lower()
                                    for h in ("sales", "profit", "price",
                                              "salary", "amount", "close",
                                              "revenue", "cost", "fees"))
                                else ""),
            "axis_label": (f"{measure_label} "
                           f"({currency_symbol(df)})"
                           if aggregation != "count" and currency_symbol(df)
                           and any(h in str(measure or "").lower()
                                   for h in ("sales", "profit", "price",
                                             "salary", "amount", "close",
                                             "revenue", "cost", "fees"))
                           else measure_label),
            "title": title or (
                f"{_agg_word} {measure_label} by "
                f"{pretty_label(series_entity)} (monthly)"
                if y_values and series_entity else
                f"{_agg_word} {measure_label} by "
                f"{pretty_label(breakdown.replace(' (monthly)', ''))}"
                + (" (monthly)" if is_time else "")),
            "rows_used": len(work)}
    return spec


class DashboardLayout:
    """Ordered list of user chart specs; session + export friendly."""

    def __init__(self, charts: list[dict] | None = None):
        self.charts: list[dict] = charts or []

    def add(self, spec: dict) -> dict:
        if not spec.get("ok"):
            return spec
        # Same measure+breakdown+agg+filters = update, not duplicate.
        key = (spec["measure"], spec["breakdown"], spec["aggregation"],
               tuple(sorted((k, tuple(v)) for k, v in spec["filters"].items())))
        for i, existing in enumerate(self.charts):
            ekey = (existing["measure"], existing["breakdown"],
                    existing["aggregation"],
                    tuple(sorted((k, tuple(v))
                                 for k, v in existing["filters"].items())))
            if ekey == key:
                self.charts[i] = spec
                return {"ok": True, "action": "updated", "index": i,
                        "count": len(self.charts)}
        self.charts.append(spec)
        return {"ok": True, "action": "added", "index": len(self.charts) - 1,
                "count": len(self.charts)}

    def refresh(self, df: pd.DataFrame) -> dict:
        """Recompute every chart against the CURRENT (filtered) data.

        Specs store aggregated data, so without this a chart added
        before a dashboard filter change keeps showing pre-filter
        numbers (stale). Charts that no longer match any rows keep
        their parameters with ok=False + stale_reason and empty data
        — never the old numbers — so clearing the filter restores
        them on the next refresh.
        """
        refreshed, stale = 0, []
        for i, spec in enumerate(self.charts):
            new = make_chart_spec(
                df, spec.get("measure"), spec.get("breakdown"),
                chart_type=spec.get("chart_type", "Bar"),
                aggregation=spec.get("aggregation"),
                top_n=spec.get("top_n", 10), filters=spec.get("filters"),
                title=spec.get("title"))
            if new.get("ok"):
                self.charts[i] = new
                refreshed += 1
            else:
                kept = dict(spec)
                kept["ok"] = False
                kept["stale_reason"] = new["reason"]
                kept["data"] = pd.DataFrame(
                    columns=[spec.get("x", "x"), "value"])
                kept["rows_used"] = 0
                self.charts[i] = kept
                stale.append({"title": spec.get("title"),
                              "reason": new["reason"]})
        return {"refreshed": refreshed, "stale": stale}

    def remove(self, index: int) -> bool:
        if 0 <= index < len(self.charts):
            self.charts.pop(index)
            return True
        return False

    def move(self, index: int, direction: int) -> bool:
        target = index + direction
        if 0 <= index < len(self.charts) and 0 <= target < len(self.charts):
            self.charts[index], self.charts[target] = \
                self.charts[target], self.charts[index]
            return True
        return False

    def clear(self):
        self.charts = []

    def to_export(self) -> list[dict]:
        """JSON-safe layout for HTML/PDF/Excel (data tables included)."""
        out = []
        for spec in self.charts:
            out.append({k: spec[k] for k in
                        ("title", "subtitle", "measure", "breakdown", "aggregation",
                         "chart_type", "top_n", "filters", "kind", "x", "y",
                         "rows_used", "ok", "stale_reason") if k in spec} |
                       {"rows": spec["data"].to_dict("records")})
        return out

    @classmethod
    def from_export(cls, df: pd.DataFrame, exported: list[dict]):
        """Rebuild a saved layout against (possibly new) data, honestly
        skipping charts whose columns no longer exist."""
        layout, skipped = cls(), []
        for item in exported or []:
            spec = make_chart_spec(
                df, item.get("measure"), item.get("breakdown"),
                chart_type=item.get("chart_type", "Bar"),
                aggregation=item.get("aggregation"),
                top_n=item.get("top_n", 10), filters=item.get("filters"),
                title=item.get("title"))
            if spec.get("ok"):
                layout.add(spec)
            else:
                skipped.append({"title": item.get("title"),
                                "reason": spec["reason"]})
        return layout, skipped
