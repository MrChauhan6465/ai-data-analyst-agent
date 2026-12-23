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
            or any(h in _y_name for h in ("margin", "percent", "pct", "rate")):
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
            text += " · most recent value in each month, not summed"
        elif agg == "mean":
            text += " · average per record, not a monthly total"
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
        text = (f"Average {m} per record in each {b} · ranking — "
                "values do not add up to a total")
        if value_format == "percent":
            text = f"{m} rate % in each {b} · ranking, not share"
    elif agg == "last":
        text = (f"Latest {m} in each {b} (most recent record) · "
                "not summed")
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


def _indian_ticks(values, value_format="number"):
    """Axis ticks from zero with Indian formatting, no false precision."""
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if vals.empty:
        return [], []
    lo = min(0.0, float(vals.min()))
    hi = max(0.0, float(vals.max()))
    if hi == lo:
        hi = lo + 1
    ticks = [lo + (hi - lo) * i / 4 for i in range(5)]
    if value_format == "percent":
        text = [f"{t:.1f}%" for t in ticks]
    else:
        text = [format_compact(t) for t in ticks]
    return ticks, text


def _label_range(values):
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna()
    if vals.empty:
        return None
    lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
    span = hi - lo or 1.0
    return [lo - span * 0.28 if lo < 0 else 0, hi + span * 0.28]


def _value_text(values, value_format="number"):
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
        else:
            out.append(format_compact(fv))
    return out


def _apply_bar_labels(fig, orientation, value_format="number"):
    """One data label per bar, from THAT trace's own values.

    px.bar(color=<category>) splits into one trace per category, each
    holding a single point. Applying the full label list to every
    trace (fig.update_traces(text=[...all values...])) made Plotly
    repeat/misalign labels (every bar showed the same/max value).
    Label each trace only with its own point values instead.
    """
    for trace in fig.data:
        values = trace.x if orientation == "h" else trace.y
        trace.text = _value_text(list(values), value_format)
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
    fig.update_xaxes(tickfont=font, title_font=font,
                     gridcolor="rgba(128,128,128,.35)",
                     linecolor=font_color, zerolinecolor=font_color)
    fig.update_yaxes(tickfont=font, title_font=font,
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
                value_format: str = "number"):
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
        ticks, tick_text = _indian_ticks(
            pd.concat([frame["actual"], frame.get("upper", frame["predicted"])]),
            value_format)
        fig.update_layout(title=title or None, xaxis_title=pretty_label(str(x)),
                          yaxis_title=y_label, legend_title_text="",
                          margin=dict(t=55 if title else 35, b=60, l=95, r=30))
        fig.update_yaxes(rangemode="tozero", range=_label_range(pd.concat([frame["actual"], frame.get("upper", frame["predicted"])])), tickvals=ticks,
                         ticktext=tick_text, automargin=True,
                         title=dict(text=y_label, standoff=14))
        fig.update_xaxes(tickangle=-35, automargin=True)
        return fig

    if chart_type in ("Pie", "Donut"):
        if multi:
            raise ValueError("Pie/donut works for one value column, not multiple series.")
        _check_pie_values(data, y)
        total = float(pd.to_numeric(data[y], errors="coerce").sum())
        labels = [str(v) for v in data[x]]
        values = [float(v) for v in data[y]]
        text = [f"{_wrap_label(lab)}<br>{format_compact(v)} "
                f"({v / total * 100:.1f}%)"
                if total else lab for lab, v in zip(labels, values)]
        fig = go.Figure(go.Pie(
            labels=labels, values=values, text=text, textinfo="text",
            textposition="outside", sort=False,
            hole=0.45 if chart_type == "Donut" else 0.0,
            marker=dict(colors=[cmap[lab] for lab in labels]),
            hovertemplate="%{label}: %{value:,.0f} (%{percent})<extra></extra>"))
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
        _apply_bar_labels(fig, "h", value_format)
        fig.update_traces(hovertemplate="%{y}: %{x:,.0f}<extra></extra>")
        ticks, tick_text = _indian_ticks(data[y], value_format)
        left = min(220, max(70, max((len(v) for v in labels), default=10) * 8))
        fig.update_layout(xaxis_title=y_label, yaxis_title=None,
                          showlegend=False,
                          margin=dict(t=45 if title else 25, b=50,
                                      l=left, r=100))
        fig.update_xaxes(rangemode="tozero", range=_label_range(data[y]), tickvals=ticks,
                         ticktext=tick_text, automargin=True)
        fig.update_yaxes(automargin=True,
                         categoryorder="array",
                         categoryarray=labels)
        return fig

    if chart_type == "Bar":
        if multi:
            fig = px.bar(data, x=x, y=list(y), title=title or None,
                         barmode="group", color_discrete_sequence=PALETTE)
            _apply_bar_labels(fig, "v", value_format)
            all_vals = pd.concat([data[c] for c in y])
        else:
            fig = px.bar(data, x=x, y=y, title=title or None, color=x,
                         color_discrete_map=cmap)
            _apply_bar_labels(fig, "v", value_format)
            all_vals = data[y]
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
    ticks, tick_text = _indian_ticks(all_vals, value_format)
    fig.update_layout(xaxis_title=pretty_label(str(x)), yaxis_title=y_label,
                      showlegend=multi, legend_title_text="",
                      margin=dict(t=60 if title else 40, b=70, l=95, r=35))
    fig.update_yaxes(rangemode="tozero", range=_label_range(all_vals), tickvals=ticks,
                     ticktext=tick_text, automargin=True,
                     title=dict(text=y_label, standoff=14))
    fig.update_xaxes(tickangle=-35 if len(data) > 5 or max((len(v) for v in order), default=0) > 12 else 0,
                     automargin=True, categoryorder="array",
                     categoryarray=order)
    return fig
