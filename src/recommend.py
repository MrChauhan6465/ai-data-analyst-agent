"""Actionable recommendations from the data (rule-based, numbers-first).

Every recommendation is tied to a computed number from the uploaded file,
so the user can verify it. Generic advice without evidence is not given.
"""
from __future__ import annotations

import pandas as pd

from src.analyzer import (JUNK_CATEGORY_VALUES, category_data,
                          currency_symbol, format_number,
                          is_binary_measure, measure_kind, period_coverage,
                          pick_measure, pretty_label, primary_category,
                          profile, trend_data, weighted_discount)
from src.forecast import forecast


def _pct(new: float, old: float) -> float:
    return (new - old) / abs(old) * 100 if old else 0.0


def recommendations(df: pd.DataFrame, horizon: int = 3) -> list[dict]:
    """Return [{title, evidence, steps:[...]}] sorted by importance."""
    prof = profile(df)
    measure = pick_measure(df, prof)
    label = pretty_label(measure)
    recs: list[dict] = []
    if not measure:
        return [{"title": "Add a numeric measure column",
                 "evidence": "No numeric column like sales/revenue/amount was found.",
                 "steps": ["Upload data with a numeric measure column so KPIs, forecast and recommendations can be computed."]}]

    _sym = currency_symbol(df) if any(
        h in str(measure or "").lower() for h in
        ("sales", "profit", "revenue", "amount", "price", "salary",
         "cost", "fees")) else ""
    _binary = is_binary_measure(df, measure)
    _kind = measure_kind(df, measure)
    _business = any(h in measure.lower() for h in
                    ("sales", "revenue", "profit", "amount", "quantity",
                     "qty", "units", "fees", "orders"))
    trend = pd.DataFrame() if _binary else trend_data(df, measure=measure)
    growth_driver = None
    _col0 = primary_category(df, prof)
    if _col0 and prof.date_cols and len(trend) >= 6 and _kind == 'flow':
        _work = df.copy()
        _work[prof.date_cols[0]] = pd.to_datetime(
            _work[prof.date_cols[0]], errors="coerce")
        _months = sorted(_work[prof.date_cols[0]].dt.to_period("M").dropna().unique())
        if len(_months) >= 6:
            _recent = _work[_work[prof.date_cols[0]].dt.to_period("M").isin(_months[-3:])]
            _prev = _work[_work[prof.date_cols[0]].dt.to_period("M").isin(_months[-6:-3])]
            _delta = (_recent.groupby(_col0)[measure].sum()
                      - _prev.groupby(_col0)[measure].sum()).sort_values(ascending=False)
            if len(_delta):
                growth_driver = (str(_delta.index[0]), float(_delta.iloc[0]),
                                 str(_delta.index[-1]), float(_delta.iloc[-1]))
    # 1) Recent drop / growth: last 3 months vs previous 3
    if len(trend) >= 6:
        _agg = "sum" if _kind == "flow" else "mean"
        recent = float(getattr(trend["value"].iloc[-3:], _agg)())
        prev = float(getattr(trend["value"].iloc[-6:-3], _agg)())
        change = _pct(recent, prev)
        _partial = period_coverage(df)["note"]
        _partial_suffix = (f" Note: {_partial}, so the latest period "
                           "is not directly comparable with full "
                           "months." if _partial else "")
        if not _business and abs(change) >= 10:
            recs.append({
                "title": f"{label} {'fell' if change < 0 else 'rose'} "
                         f"{abs(change):.1f}% — check the driver segment",
                "evidence": f"Last 3 months "
                            f"{'total' if _kind == 'flow' else 'average'} "
                            f"{_sym}{format_number(recent)} vs previous 3 months "
                            f"{_sym}{format_number(prev)} ({change:+.1f}%)." + _partial_suffix,
                "steps": [
                    "Break the change down by the main category chart — "
                    "one segment or everywhere?",
                    "Verify data completeness for the latest months "
                    "before acting; late/missing records fake a drop.",
                    "Compare with the same months last year if available "
                    "— seasonality can explain a move like this."]})
        elif change <= -10:
            recs.append({
                "title": f"{label} is dropping — act now",
                "evidence": f"Last 3 months {'total' if _kind == 'flow' else 'average'} {_sym}{format_number(recent)} vs previous 3 months {_sym}{format_number(prev)} ({change:.1f}%)." + _partial_suffix,
                "steps": [
                    "Find WHICH segment dropped: check the category chart below — is it one region/product/person or everywhere?",
                    "Call/visit the top 5 customers or accounts from the dropping segment this week and ask the reason (price, stock, competitor, service).",
                    "Check stock/availability and delivery delays for the top products in that segment.",
                    "Run one focused offer or follow-up campaign only on the dropping segment; measure result after 2 weeks, do not discount everything.",
                    "Set a weekly check: if next month is still down >10%, escalate to pricing/product review.",
                ]})
        elif change >= 10:
            recs.append({
                "title": f"{label} is growing — protect and scale it",
                "evidence": f"Last 3 months {'total' if _kind == 'flow' else 'average'} {_sym}{format_number(recent)} vs previous 3 months {_sym}{format_number(prev)} (+{change:.1f}%)." + _partial_suffix,
                "steps": [
                    (f"Growth driver: '{growth_driver[0]}' added "
                     f"{_sym}{format_number(growth_driver[1])} vs the previous "
                     f"3 months — give it stock/people/budget first."
                     if growth_driver else
                     "Identify which segment drove the growth and give it more stock, people or budget first."),
                    "Make sure operations (stock, delivery, support) can handle the higher volume so quality does not drop.",
                    "Do not change price/process suddenly in the growing segment; test changes on a small part first.",
                ]})
        else:
            recs.append({
                "title": f"{label} is broadly stable",
                "evidence": f"Last 3 months vs previous 3 months change is {change:.1f}% (within +/-10%)." + _partial_suffix,
                "steps": ["Focus on the weakest segment below instead of changing everything." if _business else "Check the main breakdown below for segments moving against the overall trend.",
                          "Keep a monthly review of this dashboard to catch a drop early."]})

    # 2) Weakest / strongest segment of the most meaningful category
    # (Category/Region/... before operational labels like Ship Mode),
    # ignoring junk values such as "unknown" / "Not Available".
    col = primary_category(df, prof)
    if col and not _binary and _kind == 'flow' and _business:
        cat = category_data(df, category=col, measure=measure, top_n=50)
        cat = cat[~cat[col].astype(str).str.strip().str.lower()
                  .isin(JUNK_CATEGORY_VALUES)]
        if len(cat) >= 3:
            total = float(cat["value"].sum())
            top_share = float(cat["value"].iloc[0]) / total * 100 if total else 0
            weakest = cat.iloc[-1]
            if top_share >= 50:
                recs.append({
                    "title": f"Risk: too much depends on one {col}",
                    "evidence": f"'{cat.iloc[0][col]}' is {top_share:.1f}% of total {label}. If it drops, everything drops.",
                    "steps": [f"Grow the second-best {col} with a targeted plan so dependence comes below 40%.",
                              "Keep a backup plan (alternate customers/regions/products) ready."]})
            # Only call a segment "weakest" when it is actually far
            # behind — not when all segments are close (e.g. 31% vs 36%).
            if float(weakest["value"]) < 0.5 * float(cat["value"].iloc[0]):
                recs.append({
                "title": f"Weakest {col}: '{weakest[col]}'",
                "evidence": f"'{weakest[col]}' contributes only {_sym}{format_number(weakest['value'])} {label} "
                            f"vs top '{cat.iloc[0][col]}' at {_sym}{format_number(cat['value'].iloc[0])}.",
                "steps": [f"Check why '{weakest[col]}' is low: fewer records, lower value per record, or recent drop?",
                          "Give it one clear owner and a 30-day target; review weekly.",
                          "If it stays weakest after 2 months with effort, consider stopping/replacing it."]})

    # 3) Data quality
    missing = int(df.isna().sum().sum())
    missing_pct = missing / max(len(df) * len(df.columns), 1) * 100
    if missing and missing_pct >= 0.1:
        recs.append({
            "title": "Fix missing data before trusting decisions",
            "evidence": f"{missing} missing cell(s) found in the uploaded file.",
            "steps": ["Fill or remove rows with missing date/measure values at the source (Excel entry form).",
                      "Add a simple check when data is entered: date and amount cannot be blank."]})

    # 3b) Margin / discount / order-value actions (stakeholder levers)
    profit = next((c for c in prof.numeric_cols if "profit" in c.lower()
                   and c != measure), None)
    if col and profit and _kind == 'flow' and df[measure].sum():
        margins = category_data(df, category=col, measure=profit,
                                agg="ratio", denominator=measure, top_n=50)
        if len(margins) >= 2:
            best, worst = margins.iloc[0], margins.iloc[-1]
            gap = float(best["value"] - worst["value"])
            # Materiality gate: a sub-1-point margin gap whose half-gap
            # prize is <2% of total profit is noise, not an action.
            _worst_sales = float(category_data(
                df, category=col, measure=measure, top_n=50)
                .set_index(col).loc[worst[col], "value"])
            _prize = _worst_sales * (gap / 2) / 100
            _total_profit = float(df[profit].sum())
            if gap >= 1.0 and _total_profit and _prize >= 0.02 * abs(_total_profit):
                recs.append({
                    "title": f"Improve {worst[col]} margin "
                             f"({worst['value']:.1f}% vs {best[col]} "
                             f"{best['value']:.1f}%)",
                    "evidence": f"{pretty_label(col)} margin gap is "
                                f"{gap:.1f} points; closing half of it on "
                                f"{worst[col]} sales ({_sym}{format_number(_worst_sales)}) "
                                f"adds about {_sym}{format_number(_prize)} profit "
                                f"({(_prize / abs(_total_profit) * 100):.1f}% of "
                                "total profit) without needing more orders.",
                    "steps": [
                        f"Check {worst[col]} pricing/cost/discount on its "
                        "top sub-groups first — margin leaks usually sit "
                        "in a few items, not the whole category.",
                        "Protect the best-margin group: do not discount it "
                        "to chase volume.",
                        "Review margin by category monthly with this "
                        "dashboard; target the gap, not only total sales."]})
    discount = next((c for c in prof.numeric_cols
                     if "discount" in c.lower()), None)
    if col and discount and _kind == 'flow':
        # Weighted discount only, and only when the excess discount
        # amount is material. A uniform ~3.5% discount is NOT evidence
        # for "discount is not the lever" — that claim is removed.
        _series, _weighted = weighted_discount(df, group_by=col)
        if len(_series) >= 2 and float(_series.max()) >= 10:
            _top = str(_series.idxmax())
            _overall, _ = weighted_discount(df)
            _group_sales = float(category_data(
                df, category=col, measure=measure, top_n=50)
                .set_index(col).loc[_top, "value"])
            _excess_pct = float(_series.max() - (_overall or 0))
            _excess_amount = _group_sales * _excess_pct / 100
            if _excess_amount >= 0.01 * abs(float(df[measure].sum())):
                recs.append({
                    "title": f"Review high discount in {_top}",
                    "evidence": f"{'Weighted average' if _weighted else 'Average'} "
                                f"discount there is {float(_series.max()):.1f}% vs "
                                f"{(_overall or 0):.1f}% overall; the excess is "
                                f"about {format_number(_excess_amount)} on "
                                f"{format_number(_group_sales)} {label}.",
                    "steps": ["Check whether the discount actually lifts "
                              "orders/profit in that group.",
                              "Cap or approve large discounts and track "
                              "margin after discount weekly."]})

    # 4) Forecast-based planning
    horizon = max(1, min(12, int(horizon or 3)))
    fc = forecast(df, horizon=horizon, measure=measure)
    if fc.get("ok"):
        nxt = fc["forecast"].head(3)
        recs.append({
            "title": f"Plan next {horizon} months using the forecast range",
            "evidence": f"Predicted {label} with {fc.get('model', 'forecast model')}: " + ", ".join(
                f"{r.month} ~{format_number(r.predicted)} (range {format_number(r.lower)}-{format_number(r.upper)})"
                for r in nxt.itertuples()) + ".",
            "steps": ["Plan stock/people/budget for the middle number, keep buffer up to the upper range." if _business else "Plan using the middle number, keep buffer up to the upper range, and check the drivers behind the forecast.",
                      "Compare actual vs predicted every month; if actual is below the lower range twice, investigate immediately."]})
    return recs
