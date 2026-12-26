"""KPI drop root-cause analysis (RCA) for percent metrics.

Example: ticket-level RCA accuracy was 97% last month, 90% this month
(a 7 percentage-point drop). This module answers *why* with numbers:

1. Compare the latest month in the data with the previous month.
2. For every categorical dimension (category / team / type / priority / ...)
   break the overall change into each segment's contribution using an exact
   shift-share decomposition:

       contribution(segment) = rate_effect + mix_effect
       rate_effect = share_prev * (kpi_cur - kpi_prev)          # segment got worse/better
       mix_effect  = (share_cur - share_prev)
                     * (kpi_cur - overall_kpi_prev)            # volume shifted toward/away
                                                                 # from a below/above-average segment
   Centering mix on last month's overall KPI matters: a good segment simply
   shrinking must not be blamed for the drop.

   The contributions of all segments in one dimension sum exactly to the
   overall KPI change, so "which segment caused the drop" is arithmetic,
   not a guess.
3. Name the biggest contributor, give reasons with numbers (segment KPI
   before/after, volume share before/after, extra failures vs the old rate),
   and concrete steps to prevent the drop next month.

Generic for any percent KPI. Supported inputs:
- Ticket/row-level binary outcome column (1/0, True/False, correct/incorrect,
  pass/fail, yes/no) — KPI = % success. Column names hinting at the KPI are
  preferred: rca, accuracy, correct, pass, success, quality, sla, kpi, score.
- Percent column (0-100 or 0-1) per row, optionally with a volume/count
  column used as weight.
No company data is needed; see data/sample_tickets.csv (synthetic).
"""
from __future__ import annotations

import pandas as pd

from src.analyzer import is_cleaning_flag, period_coverage, profile

# NOTE: bare "percent"/"pct"/"rate" are deliberately NOT hints — a
# "Discount Percent" column is not a quality KPI, and treating its tiny
# month-to-month wobble as a KPI drop produced nonsense RCA advice.
KPI_HINTS = ["rca", "accuracy", "correct", "pass", "success", "quality",
             "sla", "kpi", "score"]
WEIGHT_HINTS = ["volume", "count", "tickets", "total", "n_"]
SUCCESS_WORDS = {"1", "true", "yes", "y", "correct", "pass", "passed",
                 "success", "successful", "ok", "met", "within_sla"}
FAIL_WORDS = {"0", "false", "no", "n", "incorrect", "fail", "failed",
              "failure", "wrong", "not_ok", "breached", "missed"}
# Columns that are identifiers / labels, never useful as a breakdown dimension.
_SKIP_DIMS = {"source", "id", "ticket_id", "name", "date"}


def _binary_series(series: pd.Series) -> pd.Series | None:
    """Return 1.0/0.0 series if the column looks like a success/fail outcome."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        vals = set(series.dropna().unique())
        if vals and vals <= {0, 1}:
            return series.astype(float)
        return None
    text = series.dropna().astype(str).str.strip().str.lower()
    vals = set(text.unique())
    if vals and vals <= (SUCCESS_WORDS | FAIL_WORDS) and vals & SUCCESS_WORDS:
        return series.astype(str).str.strip().str.lower().isin(SUCCESS_WORDS).astype(float)
    return None


def find_kpi_column(df: pd.DataFrame, kpi: str | None = None) -> tuple[str | None, str | None]:
    """Return (column, kind) where kind is 'binary' or 'percent'."""
    if kpi and kpi in df.columns and not is_cleaning_flag(kpi):
        return kpi, "binary" if _binary_series(df[kpi]) is not None else "percent"
    prof = profile(df)
    # 1) Binary outcome column whose name hints at a KPI.
    for hint in KPI_HINTS:
        for col in df.columns:
            if is_cleaning_flag(col):
                continue  # cleaning flags are not business KPIs
            if hint in col.lower() and _binary_series(df[col]) is not None:
                return col, "binary"
    # 2) Percent column whose name hints at a KPI (values within 0-100).
    for hint in KPI_HINTS:
        for col in prof.numeric_cols:
            if hint in col.lower():
                vals = df[col].dropna()
                if len(vals) and vals.min() >= 0 and vals.max() <= 100:
                    return col, "percent"
    # 3) Any binary outcome column.
    for col in df.columns:
        if is_cleaning_flag(col):
            continue
        if col.lower() not in _SKIP_DIMS and _binary_series(df[col]) is not None:
            return col, "binary"
    return None, None


def _kpi_values(df: pd.DataFrame, col: str, kind: str) -> tuple[pd.Series, pd.Series]:
    """Per-row KPI in percent (0-100) and per-row weight."""
    if kind == "binary":
        return _binary_series(df[col]) * 100.0, pd.Series(1.0, index=df.index)
    vals = pd.to_numeric(df[col], errors="coerce")
    if vals.dropna().max() <= 1.0:          # stored as 0-1 fraction
        vals = vals * 100.0
    weight = pd.Series(1.0, index=df.index)
    for hint in WEIGHT_HINTS:
        for c in df.columns:
            if c != col and hint in c.lower() and pd.api.types.is_numeric_dtype(df[c]):
                weight = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)
                return vals, weight
    return vals, weight


def _segment_table(prev: pd.DataFrame, cur: pd.DataFrame, dim: str,
                   overall_prev: float) -> pd.DataFrame:
    """Shift-share contribution of every segment of one dimension."""
    rows = []
    total_prev_w, total_cur_w = prev["_w"].sum(), cur["_w"].sum()
    segments = sorted(set(prev[dim].dropna().astype(str)) | set(cur[dim].dropna().astype(str)))
    for seg in segments:
        p = prev[prev[dim].astype(str) == seg]
        c = cur[cur[dim].astype(str) == seg]
        share_prev = p["_w"].sum() / total_prev_w if total_prev_w else 0.0
        share_cur = c["_w"].sum() / total_cur_w if total_cur_w else 0.0
        kpi_prev = float((p["_kpi"] * p["_w"]).sum() / p["_w"].sum()) if p["_w"].sum() else None
        kpi_cur = float((c["_kpi"] * c["_w"]).sum() / c["_w"].sum()) if c["_w"].sum() else None
        # New/gone segment: treat missing KPI as the other period's so the
        # whole effect lands in mix, keeping the decomposition exact.
        rate_effect = share_prev * ((kpi_cur if kpi_cur is not None else kpi_prev or 0)
                                    - (kpi_prev or 0))
        mix_effect = (share_cur - share_prev) * ((kpi_cur if kpi_cur is not None else kpi_prev or 0) - overall_prev)
        extra_failures = None
        if kpi_prev is not None and kpi_cur is not None and c["_w"].sum():
            # Failures this month above what the old segment rate would give.
            extra_failures = round(float(c["_w"].sum()) * (kpi_prev - kpi_cur) / 100.0, 1)
        rows.append({
            "dimension": dim, "segment": seg,
            "rows_prev": int(len(p)), "rows_cur": int(len(c)),
            "share_prev_pct": round(share_prev * 100, 2),
            "share_cur_pct": round(share_cur * 100, 2),
            "kpi_prev": round(kpi_prev, 2) if kpi_prev is not None else None,
            "kpi_cur": round(kpi_cur, 2) if kpi_cur is not None else None,
            "kpi_change_points": (round(kpi_cur - kpi_prev, 2)
                                  if kpi_prev is not None and kpi_cur is not None else None),
            "rate_effect_points": round(rate_effect, 3),
            "mix_effect_points": round(mix_effect, 3),
            "contribution_points": round(rate_effect + mix_effect, 3),
            "extra_failures_vs_old_rate": extra_failures,
        })
    return pd.DataFrame(rows).sort_values("contribution_points").reset_index(drop=True)


def kpi_drop_rca(df: pd.DataFrame, kpi: str | None = None,
                 date_col: str | None = None) -> dict:
    """Root-cause analysis of the latest month vs previous month KPI change."""
    prof = profile(df)
    date_col = date_col or (prof.date_cols[0] if prof.date_cols else None)
    kpi_col, kind = find_kpi_column(df, kpi)
    if not date_col:
        return {"ok": False, "reason": "No date column found, so months cannot be compared. "
                                       "Upload data with a date column for KPI drop RCA."}
    if not kpi_col:
        return {"ok": False, "reason": "No percent KPI column found (e.g. rca_accuracy, "
                                       "rca_correct 1/0, pass/fail). Name the KPI column "
                                       "clearly, e.g. 'rca_accuracy' or 'correct'."}
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    work["_kpi"], work["_w"] = _kpi_values(work, kpi_col, kind)
    work = work.dropna(subset=["_kpi"])
    work["_month"] = work[date_col].dt.to_period("M")
    months = sorted(work["_month"].unique())
    if len(months) < 2:
        return {"ok": False, "reason": f"Only one month ({months[0] if months else 'none'}) in the "
                                       "data. KPI drop RCA needs at least 2 months to compare."}
    prev_month, cur_month = months[-2], months[-1]
    prev = work[work["_month"] == prev_month]
    cur = work[work["_month"] == cur_month]

    def overall(part: pd.DataFrame) -> float:
        return float((part["_kpi"] * part["_w"]).sum() / part["_w"].sum())

    prev_value, cur_value = overall(prev), overall(cur)
    change = cur_value - prev_value

    dims = [c for c in prof.categorical_cols
            if c != kpi_col and c not in prof.flag_cols
            and c not in prof.id_cols
            and c.lower() not in _SKIP_DIMS
            and 1 < work[c].nunique() <= 30]
    tables: dict[str, pd.DataFrame] = {}
    for dim in dims:
        table = _segment_table(prev, cur, dim, prev_value)
        if not table.empty:
            tables[dim] = table

    # Biggest contributor: most negative contribution across all dimensions.
    top = None
    for dim, table in tables.items():
        row = table.iloc[0]
        if top is None or row["contribution_points"] < top["contribution_points"]:
            top = row.to_dict()
    if top is not None and change < 0:
        top["share_of_drop_pct"] = round(
            float(top["contribution_points"]) / change * 100, 1) if change else None

    reasons, steps = _reasons_and_steps(kpi_col, prev_month, cur_month,
                                        prev_value, cur_value, change, top, tables)
    # Partial current month (e.g. Dec to the 20th vs full Nov) must
    # be labelled wherever the comparison is shown: the rate is per
    # record, but volumes are not full-month comparable.
    _coverage = period_coverage(df, date_col)
    _last = _coverage.get("last") or {}
    cur_partial = bool(_last.get("partial")
                       and _last.get("period") == str(cur_month))
    partial_note = ""
    if cur_partial:
        partial_note = (f" {cur_month} is a partial month in the data "
                        f"(to {_last['date']}, {_last['days_covered']} of "
                        f"{_last['days_in_month']} days) vs full "
                        f"{prev_month}: compare the rate per record, "
                        "not raw volumes.")
        reasons = [reasons[0] + partial_note] + reasons[1:] \
            if reasons else [partial_note.strip()]
    summary = (f"{kpi_col} went from {prev_value:.1f}% in {prev_month} to "
               f"{cur_value:.1f}% in {cur_month} ({change:+.1f} percentage points)."
               + partial_note)
    if top is not None and change < 0:
        summary += (f" Biggest contributor: {top['dimension']} = '{top['segment']}' "
                    f"({top['contribution_points']:+.2f} points, "
                    f"{top.get('share_of_drop_pct')}% of the drop).")
    return {
        "ok": True, "kpi": kpi_col, "kind": kind, "date_col": date_col,
        "prev_month": str(prev_month), "cur_month": str(cur_month),
        "prev_value": round(prev_value, 2), "cur_value": round(cur_value, 2),
        "change_points": round(change, 2),
        "rows_prev": int(len(prev)), "rows_cur": int(len(cur)),
        "cur_month_partial": cur_partial,
        "partial_note": partial_note.strip(),
        "dimensions": tables, "top_contributor": top,
        "reasons": reasons, "steps": steps, "summary": summary,
        "method": "Shift-share decomposition per dimension: contribution = "
                  "rate effect (segment KPI change) + mix effect (volume shifting toward/away "
                  "from a below/above-average segment). "
                  "Segment contributions sum exactly to the overall change.",
        "limits": "This shows WHERE the drop came from in the data, not the human/process "
                  "cause inside that segment. Confirm the reason with the team before acting.",
    }


def _reasons_and_steps(kpi_col, prev_month, cur_month, prev_value, cur_value,
                       change, top, tables) -> tuple[list[str], list[str]]:
    if change >= 0:
        return ([f"{kpi_col} did not drop: {prev_value:.1f}% ({prev_month}) → "
                 f"{cur_value:.1f}% ({cur_month}), {change:+.1f} points."],
                ["Keep the current process; monitor weekly so a future drop is caught early.",
                 "Check the weakest segment in the breakdown table and improve it before it drags the KPI."])
    reasons = [f"Overall: {kpi_col} {prev_value:.1f}% → {cur_value:.1f}% "
               f"({change:+.1f} points), {prev_month} vs {cur_month}."]
    steps: list[str] = []
    if top is not None:
        dim, seg = top["dimension"], top["segment"]
        reasons.append(
            f"Biggest contributor is {dim} = '{seg}': it alone explains "
            f"{top['contribution_points']:+.2f} of the {change:+.1f} points "
            f"({top.get('share_of_drop_pct')}% of the drop).")
        # New/gone segments carry NaN (not None) after the DataFrame
        # round-trip; formatting NaN/None crashed HTML export on
        # generic survey-like data where a segment appears one month.
        if pd.notna(top["kpi_prev"]) and pd.notna(top["kpi_cur"]) \
                and pd.notna(top["kpi_change_points"]):
            reasons.append(
                f"Inside '{seg}', the KPI fell {top['kpi_prev']:.1f}% → {top['kpi_cur']:.1f}% "
                f"({top['kpi_change_points']:+.1f} points) on {top['rows_cur']:,} rows this month "
                f"(was {top['rows_prev']:,}). At last month's rate that is about "
                f"{top['extra_failures_vs_old_rate']} extra failures.")
        reasons.append(
            f"Rate effect {top['rate_effect_points']:+.2f} points (the segment itself got worse) "
            f"vs mix effect {top['mix_effect_points']:+.2f} points (its share of volume changed "
            f"{top['share_prev_pct']:.1f}% → {top['share_cur_pct']:.1f}%). "
            + ("So quality inside the segment is the main problem, not volume mix."
               if abs(top["rate_effect_points"]) >= abs(top["mix_effect_points"])
               else "So volume shifting into this weaker segment is the main problem."))
        # Second dimension evidence, if another dimension also concentrates.
        others = [(d, t.iloc[0]) for d, t in tables.items() if d != dim]
        if others:
            d2, r2 = min(others, key=lambda x: x[1]["contribution_points"])
            reasons.append(
                f"Cross-check by {d2}: '{r2['segment']}' contributed "
                f"{r2['contribution_points']:+.2f} points "
                f"({r2['kpi_prev']}% → {r2['kpi_cur']}%). If the same tickets sit in both "
                f"segments, that overlap is the first place to look.")
        steps += [
            f"1) This week: pull 30-50 failed '{seg}' cases and tag the actual error reason "
            "(wrong value, missed field, process change, new joiner, tool/OCR issue). Do not guess — count the tags.",
            f"2) Fix the top error tag first: update the checklist/SOP for '{seg}' and brief everyone who touches it; "
            "add a second-person check only for this segment until it recovers.",
            f"3) Daily sample audit of '{seg}' (e.g. 20 cases/day) with same-day feedback, instead of waiting for month-end.",
            f"4) Set a weekly alert: if '{seg}' KPI is below {(top['kpi_prev'] if pd.notna(top['kpi_prev']) else prev_value):.0f}% (last month's level) "
            "for 2 weeks in a row, escalate to the team lead with this breakdown table.",
            "5) Re-run this RCA next month: success = overall KPI back near "
            f"{prev_value:.1f}% and '{seg}' contribution near 0 points.",
            "6) If volume share of the weak segment keeps rising, balance allocation/training so "
            "new or complex cases do not all land on one team/category.",
        ]
    else:
        steps += ["Add a category/team/type column to the data so the drop can be broken down by segment.",
                  "Until then, sample failed cases manually and tag error reasons."]
    return reasons, steps
