"""Chart-type switcher logic (no Streamlit dependency, unit-testable).

The same aggregated table can be shown as different chart types. Which
types are offered depends on the data kind:
- category (e.g. sales by region): bar / horizontal bar / pie / donut /
  line / area / table
- trend (value over time): line / area / bar / table
  (pie is not offered: slices of a time series mislead)
- contribution (RCA points, can be negative): bar / horizontal bar / table
  (pie/donut are invalid with negative values)
- forecast (actual vs predicted series): line / area / bar / table
"""
from __future__ import annotations

import re

import pandas as pd

from src.analyzer import format_compact, format_number, pretty_label

PALETTE = ["#2563eb", "#e67e22", "#2e7d32", "#8e44ad", "#c0392b",
           "#16a085", "#b7950b", "#7d3c98", "#2e86c1", "#ba4a00",
           "#117a65", "#935116"]


def color_map(labels):
    """Stable label->color: same category, same color in every chart."""
    uniq = sorted({str(v) for v in labels})
    return {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(uniq)}


CHART_TYPES = {
    "category": ["Bar", "Horizontal bar", "Pie", "Donut", "Line", "Area", "Table"],
    "trend": ["Line", "Area", "Bar", "Table"],
    "contribution": ["Bar", "Horizontal bar", "Table"],
    "forecast": ["Line", "Area", "Bar", "Table"],
}

DEFAULT_CHART = {
    "category": "Bar",
    "trend": "Line",
    "contribution": "Bar",
    "forecast": "Line",
}


def available_chart_types(kind: str) -> list[str]:
    """Chart switcher options for one chart kind (copy, not the table)."""
    if kind not in CHART_TYPES:
        raise ValueError(f"Unknown chart kind: {kind!r}. Use one of {list(CHART_TYPES)}")
    return list(CHART_TYPES[kind])


def best_fit_chart_type(kind: str, data: pd.DataFrame | None = None,
                        x: str | None = None, y=None,
                        purpose: str | None = None,
                        value_format: str | None = None) -> str:
    """Pick the chart that suits THIS data first (user can switch after).

    - time series / forecast -> Line (trend is read left-to-right)
    - share of a whole with few groups (region, payment, category)
      -> Donut/Pie, because the question is "how much of the total?"
    - ranking (product, salesperson, many groups) -> Bar, or
      Horizontal bar when there are many / long labels to read
    - contribution points (can be negative) -> Horizontal bar
    """
    if kind not in DEFAULT_CHART:
        raise ValueError(f"Unknown chart kind: {kind!r}")
    if kind in ("trend", "forecast"):
        return "Line"
    if kind == "contribution":
        return "Horizontal bar"
    n = len(data) if data is not None else 0
    labels = []
    if data is not None and x is not None and x in data.columns:
        labels = [str(v) for v in data[x].tolist()]
    values_ok = True
    if data is not None and y is not None and not isinstance(y, (list, tuple)) \
            and y in data.columns:
        vals = pd.to_numeric(data[y], errors="coerce").dropna()
        values_ok = bool(len(vals) and (vals >= 0).all() and vals.sum() > 0)
    # Rates/margins/percents are compared, not parts of a whole:
    # a margin donut implies slices sum to 100%, which they do not.
    _y_name = str(y).lower() if isinstance(y, str) else ""
    if value_format == "percent" or purpose in ("margin", "percent", "rate") \
            or ("rental" not in _y_name and any(h in _y_name for h in ("margin", "percent", "pct", "rate"))):
        if n > 8 or (labels and max(len(v) for v in labels) > 18):
            return "Horizontal bar"
        return "Bar"
    if purpose == "share" and 2 <= n <= 6 and values_ok:
        return "Donut"
    if purpose == "ranking":
        if n > 8 or (labels and max(len(v) for v in labels) > 18):
            return "Horizontal bar"
        return "Bar"
    # No explicit purpose: infer from group count / label length.
    if 2 <= n <= 5 and values_ok:
        return "Donut"
    if n > 8 or (labels and max(len(v) for v in labels) > 18):
        return "Horizontal bar"
    return "Bar"


def default_chart_type(kind: str, data: pd.DataFrame | None = None,
                       x: str | None = None, y=None,
                       purpose: str | None = None) -> str:
    """Best-fit default; with no data it keeps the old simple defaults
    except category, where Bar remains the safe generic default."""
    if data is None and purpose is None:
        if kind not in DEFAULT_CHART:
            raise ValueError(f"Unknown chart kind: {kind!r}")
        return DEFAULT_CHART[kind]
    return best_fit_chart_type(kind, data=data, x=x, y=y, purpose=purpose)


def chart_subtitle(measure=None, breakdown=None, aggregation="sum",
                   kind="category", groups=None, has_other=False,
                   value_format="number", denominator=None) -> str:
    """One-line subtitle saying exactly what the values are.

    A stakeholder must not have to guess whether bars are totals,
    averages or latest values — or whether they add up to a whole.
    Average/latest charts are rankings, never 'share of total'.
    """
    m = pretty_label(measure) if measure else "Records"
    b = pretty_label(str(breakdown).replace(" (monthly)", "")) \
        if breakdown else ""
    agg = str(aggregation or "sum")
    if kind == "trend" or str(breakdown or "").endswith("(monthly)"):
        if value_format == "percent":
            text = f"Monthly {m} rate %"
            if groups:
                text += f" · {groups} months"
            return text + " · rate over time, volume does not fake a rise"
        word = {"sum": "Monthly total", "mean": "Monthly average",
                "last": "Latest monthly level",
                "max": "Monthly highest", "min": "Monthly lowest",
                "count": "Records per month",
                "median": "Monthly median"}.get(agg, "Monthly")
        text = f"{word} {m}" if agg != "count" else word
        if groups:
            text += f" · {groups} months"
        if agg == "last":
            text += " · latest, not summed"
        elif agg == "mean":
            text += " · average, not total"
        return text
    if agg == "count":
        text = f"Record count by {b} · share of all records"
    elif agg == "ratio":
        text = (f"{m} per 100 of {pretty_label(denominator)} by {b} · "
                "efficiency rate, not size" if denominator else
                f"{m} rate % by {b}")
    elif agg == "weighted_mean":
        text = f"Weighted average {m} by {b} · larger records count more"
    elif agg == "mean":
        text = f"Average {m} per record by {b} · ranking"
        if value_format == "percent":
            text = f"{m} rate % in each {b} · ranking, not share"
    elif agg == "last":
        text = f"Latest {m} by {b} · not summed"
    elif agg == "max":
        text = f"Highest {m} in each {b} · ranking"
    elif agg == "min":
        text = f"Lowest {m} in each {b} · ranking"
    elif agg == "median":
        text = f"Median {m} in each {b} · ranking"
    else:
        text = f"Total {m} by {b} · share of total"
    if groups:
        text += f" · {groups} groups shown"
    if has_other:
        text += " · smaller groups combined as Other"
    return text


def _check_pie_values(data: pd.DataFrame, y) -> None:
    values = pd.to_numeric(data[y], errors="coerce").dropna()
    if values.empty or (values < 0).any() or values.sum() <= 0:
        raise ValueError(
            "Pie/donut needs non-negative values with a positive total. "
            "This data has negative or zero values, so use a bar chart instead.")


_CURRENCY_BY_CODE = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£",
                     "JPY": "¥", "AED": "د.إ", "SGD": "S$", "AUD": "A$"}


def _currency_for(axis_label=None, currency=""):
    """Explicit symbol wins; else infer from an axis label like
    'Sales (INR)' so every caller that already labels the currency
    gets ₹ ticks/labels without extra plumbing."""
    if currency:
        return currency
    m = re.search(r"\(([A-Z]{3})\)", str(axis_label or ""))
    return _CURRENCY_BY_CODE.get(m.group(1), "") if m else ""


def _left_margin(tick_text, minimum=118):
    """Left margin sized from the widest tick label + axis title.

    A fixed 95px margin clipped the rotated y-axis title in narrow
    Streamlit columns ('ales (INR)', 'ntity'): tick labels such as
    '₹1.97 Cr' plus the title need more room than 95px, and
    automargin alone did not reserve title space in the column.
    """
    widest = max((len(str(t)) for t in tick_text), default=0)
    return min(180, max(minimum, widest * 9 + 62))


def _money_text(value, currency=""):
    text = format_compact(value)
    if not currency:
        return text
    return f"-{currency}{text[1:]}" if text.startswith("-") \
        else f"{currency}{text}"


def _should_zoom(values, chart_type="Line", limit_override=None):
    """Narrow-range levels (pressure ~1010, temperature ~30) are
    invisible on a zero baseline: bars look identical and forecast
    variation is compressed flat. Zoom only when every value is
    positive and the spread is small versus the level; flows/totals
    keep the honest zero baseline."""
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if len(vals) < 2 or float(vals.min()) <= 0:
        return False
    lo, hi = float(vals.min()), float(vals.max())
    if hi == lo:
        return False
    limit = limit_override if limit_override is not None else (0.08 if chart_type in ("Bar", "Horizontal bar") else 0.30)
    if chart_type in ("Bar", "Horizontal bar") and bool(
            (vals == vals.round()).all()):
        return False  # integer counts/totals keep zero baseline
    return (hi - lo) / hi < limit


def _axis_bounds(values, zoom=False):
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if vals.empty:
        return 0.0, 1.0
    lo, hi = float(vals.min()), float(vals.max())
    if zoom:
        pad = max((hi - lo) * 0.12, abs(hi) * 0.002, 0.05)
        return lo - pad, hi + pad
    lo, hi = min(0.0, lo), max(0.0, hi)
    return (lo, hi + 1) if hi == lo else (lo, hi)


def _indian_ticks(values, value_format="number", currency="",
                  zoom=False):
    """Axis ticks with Indian formatting; zoomed ticks keep the
    decimals needed to tell neighbouring values apart."""
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if vals.empty:
        return [], []
    lo, hi = _axis_bounds(vals, zoom)
    ticks = [lo + (hi - lo) * i / 4 for i in range(5)]
    if value_format == "percent":
        text = [f"{t:.1f}%" for t in ticks]
    elif zoom and hi - lo < 5:
        # Indian grouping (1,00,000.50), not western (100,000.50).
        text = [f"{currency}{format_number(t, 2)}" for t in ticks]
    elif zoom:
        text = [f"{currency}{format_number(t, 1)}" for t in ticks]
    else:
        text = [_money_text(t, currency) for t in ticks]
    return ticks, text


def _label_range(values, zoom=False):
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if vals.empty:
        return None
    if zoom:
        lo, hi = _axis_bounds(vals, zoom=True)
        return [lo, hi]
    lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
    span = hi - lo or 1.0
    return [lo - span * 0.28 if lo < 0 else 0, hi + span * 0.28]


def _value_text(values, value_format="number", currency="", context=None):
    # Narrow-range levels need decimals: pressure 1009.71 vs 1009.61
    # both rounded to "1,010" and looked identical.
    _vals = pd.to_numeric(pd.Series(list(context if context is not None else values)), errors="coerce").dropna()
    _precise = (len(_vals) >= 2 and float(_vals.min()) > 0
                and (float(_vals.max()) - float(_vals.min()))
                / max(float(_vals.max()), 1e-9) < 0.08)
    out = []
    for v in values:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            out.append("")
            continue
        if fv != fv:  # NaN gap (e.g. forecast actual/predicted)
            out.append("")
        elif value_format == "percent":
            out.append(f"{fv:.1f}%")
        elif _precise:
            out.append(f"{currency}{format_number(fv, 2)}"
                       if abs(fv) < 100
                       else f"{currency}{format_number(fv, 1)}")
        else:
            out.append(_money_text(fv, currency))
    return out


def _apply_bar_labels(fig, orientation, value_format="number",
                      currency="", all_values=None):
    """One data label per bar, from THAT trace's own values.

    px.bar(color=<category>) splits into one trace per category, each
    holding a single point. Applying the full label list to every
    trace (fig.update_traces(text=[...all values...])) made Plotly
    repeat/misalign labels (every bar showed the same/max value).
    Label each trace only with its own point values instead.
    """
    _ctx = list(all_values) if all_values is not None else None
    for trace in fig.data:
        values = trace.x if orientation == "h" else trace.y
        trace.text = _value_text(list(values), value_format, currency,
                                 context=_ctx)
        trace.textposition = "outside"
        trace.cliponaxis = False
    return fig


def apply_chart_theme(fig, template="plotly_white", background="#ffffff",
                      font_color="#1a1a1a", font_family=None,
                      text_size=16):
    """Force readable chart text on every surface.

    Setting only layout.font left axis titles/ticks, legend, bar
    labels, pie text and hover labels on template defaults, which
    vanished on Dark/Charcoal backgrounds. A font color that fails
    contrast against the chart background is replaced, not applied.
    """
    from src.ui_style import contrast_ratio, readable_foreground
    if contrast_ratio(font_color, background) < 4.5:
        font_color = readable_foreground(background)
    font = {"color": font_color, "size": text_size}
    if font_family:
        font["family"] = font_family
    fig.update_layout(template=template, paper_bgcolor=background,
                      plot_bgcolor=background, font=font,
                      title_font=font,
                      legend=dict(font=font, title_font=font),
                      hoverlabel=dict(bgcolor=background,
                                      font=font,
                                      bordercolor=font_color))
    axis_font = dict(font, size=min(text_size, 13))
    title_font = dict(font, size=min(text_size, 14))
    fig.update_xaxes(tickfont=axis_font, title_font=title_font,
                     gridcolor="rgba(128,128,128,.35)",
                     linecolor=font_color, zerolinecolor=font_color)
    fig.update_yaxes(tickfont=axis_font, title_font=title_font,
                     gridcolor="rgba(128,128,128,.35)",
                     linecolor=font_color, zerolinecolor=font_color)
    for trace in fig.data:
        if getattr(trace, "text", None) is not None:
            trace.textfont = font
        if getattr(trace, "hoverlabel", None) is not None:
            trace.hoverlabel = dict(bgcolor=background, font=font)
    return fig


def _wrap_label(value, width=18):
    text = str(value)
    if len(text) <= width:
        return text
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width and current:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "<br>".join(lines)


def build_chart(data: pd.DataFrame, x: str, y, chart_type: str,
                title: str = "", axis_label: str | None = None,
                value_format: str = "number", currency: str = ""):
    """Build a Plotly figure. Generic stakeholder rules for any data:
    value axis from zero, Indian-formatted ticks/labels, stable colors
    per category label, data order preserved, labels not clipped
    (automargin + cliponaxis off), donut shows absolute + percent,
    forecast shows interval band connected to actuals.
    """
    import plotly.express as px
    import plotly.graph_objects as go

    if chart_type == "Table":
        return None
    if data is None or data.empty:
        raise ValueError("No data to chart.")
    multi = isinstance(y, (list, tuple))
    # Multi-series (e.g. forecast actual/predicted/lower/upper): a
    # joined title is long and clips on the y-axis; legend names the
    # series, so the axis just says "Value" unless caller labels it.
    y_label = axis_label or ("Value" if multi else pretty_label(str(y)))
    if len(str(y_label)) > 28:
        y_label = _wrap_label(str(y_label), width=24)
    if y_label == "value":
        y_label = "Value"
    currency = "" if value_format == "percent" else _currency_for(
        axis_label, currency)
    order = [str(v) for v in data[x].tolist()] if x in data.columns else []
    cmap = color_map(order)

    # Forecast: actual + predicted + lower/upper interval band, with the
    # predicted line/band anchored at the last actual point.
    if multi and {"actual", "predicted"} <= set(y) and chart_type in ("Line", "Area"):
        frame = data.copy()
        # Insert bridge: first predicted row also carries last actual.
        actual_rows = frame[frame["actual"].notna()]
        pred_rows = frame[frame["predicted"].notna()]
        if len(actual_rows) and len(pred_rows):
            last = actual_rows.iloc[-1]
            bridge = {c: None for c in frame.columns}
            bridge[x] = last[x]
            bridge["predicted"] = last["actual"]
            if "lower" in frame.columns:
                bridge["lower"] = last["actual"]
            if "upper" in frame.columns:
                bridge["upper"] = last["actual"]
            frame = pd.concat([frame, pd.DataFrame([bridge])],
                              ignore_index=True)
            frame = frame.sort_values(x).reset_index(drop=True)
        fig = go.Figure()
        if {"lower", "upper"} <= set(frame.columns):
            band = frame[frame["upper"].notna()]
            fig.add_trace(go.Scatter(
                x=list(band[x]) + list(band[x])[::-1],
                y=list(band["upper"]) + list(band["lower"])[::-1],
                fill="toself", fillcolor="rgba(230,126,34,0.18)",
                line=dict(width=0), name="Prediction interval",
                hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=frame[x], y=frame["actual"], mode="lines+markers",
            name="Actual", line=dict(color=PALETTE[0], width=2.5)))
        fig.add_trace(go.Scatter(
            x=frame[x], y=frame["predicted"], mode="lines+markers",
            name="Predicted", line=dict(color="#e67e22", width=2.5,
                                        dash="dash")))
        _fc_vals = pd.concat([frame["actual"],
                              frame.get("lower", frame["predicted"]),
                              frame.get("upper", frame["predicted"])])
        _level_axis = any(h in str(axis_label or "").lower() for h in ("temperature", "°c", "°f", "pressure", "humidity", "aqi", "wind"))
        _zoom = _should_zoom(_fc_vals, "Line", limit_override=0.45 if _level_axis and not currency else 0.30)
        ticks, tick_text = _indian_ticks(_fc_vals, value_format,
                                         currency, zoom=_zoom)
        fig.update_layout(title=title or None, xaxis_title=pretty_label(str(x)),
                          yaxis_title=y_label, legend_title_text="",
                          margin=dict(t=55 if title else 35, b=60,
                                      l=_left_margin(tick_text), r=30))
        fig.update_yaxes(rangemode=None if _zoom else "tozero", range=_label_range(_fc_vals, zoom=_zoom), tickvals=ticks,
                         ticktext=tick_text, automargin=True,
                         title=dict(text=y_label, standoff=8))
        fig.update_xaxes(tickangle=-35, automargin=True,
                         title=dict(standoff=8))
        if _zoom:
            fig.add_annotation(
                text="Axis zoomed (not zero) so variation is visible",
                xref="paper", yref="paper", x=0, y=1.06,
                showarrow=False, font=dict(size=11))
        if "partial" in frame.columns and frame["partial"].fillna(False).any():
            _p = frame[frame["partial"].fillna(False)
                       & frame["actual"].notna()]
            if len(_p):
                fig.add_trace(go.Scatter(
                    x=_p[x], y=_p["actual"], mode="markers",
                    name="Partial month (scaled run-rate)",
                    marker=dict(size=13, symbol="circle-open",
                                line=dict(width=2.5, color="#c0392b"))))
        return fig

    if chart_type in ("Pie", "Donut"):
        if multi:
            raise ValueError("Pie/donut works for one value column, not multiple series.")
        _check_pie_values(data, y)
        total = float(pd.to_numeric(data[y], errors="coerce").sum())
        labels = [str(v) for v in data[x]]
        values = [float(v) for v in data[y]]
        text = [f"{_wrap_label(lab)}<br>{_money_text(v, currency)} "
                f"({v / total * 100:.1f}%)"
                if total else lab for lab, v in zip(labels, values)]
        fig = go.Figure(go.Pie(
            labels=labels, values=values, text=text, textinfo="text",
            textposition="outside", sort=False,
            hole=0.45 if chart_type == "Donut" else 0.0,
            marker=dict(colors=[cmap[lab] for lab in labels]),
            customdata=[f"{currency}{format_number(v)}" for v in values],
            hovertemplate=("%{label}: %{customdata} "
                           "(%{percent})<extra></extra>")))
        # Legend below the donut, never at the side: outside slice
        # labels (e.g. "South 4.2 Cr (26%)") collided with / hid
        # under a right-hand legend.
        fig.update_layout(title=title or None, showlegend=True,
                          legend=dict(orientation="h", x=0.5,
                                      xanchor="center", y=-0.12,
                                      yanchor="top",
                                      title_text=pretty_label(str(x))),
                          margin=dict(t=40 if title else 30, b=90,
                                      l=110, r=110))
        fig.update_traces(domain=dict(x=[0.06, 0.94], y=[0.08, 0.96]),
                          textfont=dict(size=13))
        return fig

    if chart_type == "Horizontal bar":
        if multi:
            raise ValueError("Horizontal bar works for one value column.")
        ordered = data.iloc[::-1]  # largest on top, order preserved
        labels = [str(v) for v in ordered[x]]
        fig = px.bar(ordered, x=y, y=x, orientation="h",
                     title=title or None, color=x,
                     color_discrete_map=cmap)
        _apply_bar_labels(fig, "h", value_format, currency, all_values=data[y])
        for _tr in fig.data:
            _tr.customdata = [f"{currency}{format_number(v)}"
                              for v in (list(_tr.x) if _tr.x is not None else [])]
            _tr.hovertemplate = "%{y}: %{customdata}<extra></extra>"
        _zoom = _should_zoom(data[y], chart_type)
        ticks, tick_text = _indian_ticks(data[y], value_format, currency,
                                         zoom=_zoom)
        left = min(220, max(70, max((len(v) for v in labels), default=10) * 8))
        fig.update_layout(xaxis_title=y_label, yaxis_title=None,
                          showlegend=False,
                          margin=dict(t=45 if title else 25, b=62,
                                      l=left, r=110))
        fig.update_xaxes(rangemode=None if _zoom else "tozero", range=_label_range(data[y], zoom=_zoom), tickvals=ticks,
                         ticktext=tick_text, automargin=True,
                         title=dict(text=y_label, standoff=8))
        fig.update_yaxes(automargin=True,
                         categoryorder="array",
                         categoryarray=labels)
        return fig

    if chart_type == "Bar":
        if multi:
            fig = px.bar(data, x=x, y=list(y), title=title or None,
                         barmode="group", color_discrete_sequence=PALETTE)
            all_vals = pd.concat([data[c] for c in y])
            _apply_bar_labels(fig, "v", value_format, currency,
                              all_values=all_vals)
        else:
            fig = px.bar(data, x=x, y=y, title=title or None, color=x,
                         color_discrete_map=cmap)
            all_vals = data[y]
            _apply_bar_labels(fig, "v", value_format, currency,
                              all_values=all_vals)
    elif chart_type == "Line":
        fig = px.line(data, x=x, y=list(y) if multi else y, markers=True,
                      title=title or None, color_discrete_sequence=PALETTE)
        all_vals = pd.concat([data[c] for c in y]) if multi else data[y]
    elif chart_type == "Area":
        fig = px.area(data, x=x, y=list(y) if multi else y,
                      title=title or None, color_discrete_sequence=PALETTE)
        if multi:
            # Per-entity series (close per symbol) overlay; Plotly's
            # default stacking would sum prices into a fake total.
            fig.update_traces(stackgroup=None, fill="tozeroy")
        all_vals = pd.concat([data[c] for c in y]) if multi else data[y]
    else:
        raise ValueError(f"Unknown chart type: {chart_type!r}")
    if multi:
        for trace in fig.data:
            trace.name = pretty_label(str(trace.name))
        if chart_type in ("Line", "Area") and "partial" in data.columns:
            _partial_rows = data[data["partial"].fillna(False)]
            _px, _py = [], []
            for _series in y:
                if _series in data.columns:
                    _px.extend(_partial_rows[x].tolist())
                    _py.extend(_partial_rows[_series].tolist())
            if _px:
                fig.add_trace(go.Scatter(
                    x=_px, y=_py, mode="markers", name="Partial month",
                    marker=dict(size=12, symbol="circle-open",
                                line=dict(width=2.5, color="#c0392b"))))
    if chart_type in ("Bar", "Line", "Area"):
        for _tr in fig.data:
            if getattr(_tr, "y", None) is None:
                continue
            _tr.customdata = [
                f"{currency}{format_number(v)}"
                if v is not None and v == v else ""
                for v in _tr.y]
            _tr.hovertemplate = "%{x}: %{customdata}<extra></extra>"
    _level_axis = any(h in str(axis_label or "").lower() for h in ("temperature", "°c", "°f", "pressure", "humidity", "aqi", "wind"))
    _zoom = _should_zoom(all_vals, chart_type, limit_override=0.45 if _level_axis and not currency else None)
    ticks, tick_text = _indian_ticks(all_vals, value_format, currency,
                                     zoom=_zoom)
    # X labels crowd long before Plotly notices: five medium labels
    # (Laptop/Tablet/Phone/Monitor/Headphones) already touch in a
    # half-width dashboard column when horizontal. Angle them from
    # label count + length, and reserve bottom margin for the angle.
    _labels = [str(v) for v in order]
    _max_label = max((len(v) for v in _labels), default=0)
    _total_label = sum(len(v) for v in _labels)
    _x_angle = -35 if (len(_labels) > 5 or _max_label > 12
                       or (len(_labels) >= 5 and _max_label >= 8)
                       or (len(_labels) >= 4 and _total_label >= 44)) else 0
    fig.update_layout(xaxis_title=pretty_label(str(x)), yaxis_title=y_label,
                      showlegend=multi, legend_title_text="",
                      margin=dict(t=60 if title else 40,
                                  b=105 if _x_angle else 70,
                                  l=_left_margin(tick_text), r=35))
    fig.update_yaxes(rangemode=None if _zoom else "tozero", range=_label_range(all_vals, zoom=_zoom), tickvals=ticks,
                     ticktext=tick_text, automargin=True,
                     title=dict(text=y_label, standoff=8))
    _tick_text = order
    # Monthly labels arrive as YYYY-MM; show "Nov 2026", never a
    # Plotly date tick that can render as "Nov 12026".
    if order and all(re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", v) for v in order):
        _tick_text = [pd.Timestamp(v + "-01").strftime("%b %Y") for v in order]
    # Wrap multi-word labels to two lines before angling so long
    # category names stay readable instead of one tight string.
    if _tick_text == order and _max_label > 14:
        _tick_text = [_wrap_label(v, width=14) for v in _labels]
    fig.update_xaxes(tickangle=_x_angle,
                     automargin=True, title=dict(standoff=8),
                     categoryorder="array",
                     categoryarray=order, tickvals=order,
                     ticktext=_tick_text)
    if _zoom:
        fig.add_annotation(
            text="Axis zoomed (not zero) — read the value labels",
            xref="paper", yref="paper", x=0, y=1.05,
            showarrow=False, font=dict(size=11))
    return fig
