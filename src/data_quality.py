"""Data-quality checks: missing, duplicates, constants, outliers, dates.

Returns a 0-100 score plus an issue list where every issue carries the
computed number behind it. The score is a simple, explainable penalty
system (documented below), not a black box:

  start 100
  - missing cells:      up to -30 (missing % of all cells, capped)
  - duplicate rows:     up to -20 (duplicate % of rows, capped)
  - constant columns:   -2 each, up to -5 (labels, not errors)
  - outlier rows (IQR): up to -5 (skewed sales naturally have big
    orders; outliers are a review prompt, not proof of bad data)
  - unparseable dates:  up to -10
"""
from __future__ import annotations

import pandas as pd

from src.analyzer import (JUNK_CATEGORY_VALUES, call_center_metrics,
                          is_duration_column, is_id_like,
                          is_percent_measure, percent_scale, profile)


def data_quality(df: pd.DataFrame) -> dict:
    """Score data quality and list the evidence behind every penalty."""
    prof = profile(df)
    rows, cols = len(df), len(df.columns)
    issues: list[dict] = []
    score = 100.0

    total_cells = max(rows * cols, 1)
    # Sentinel labels ("Not Available", "unknown", "N/A") are missing
    # even if clean() was not called first — generic across domains.
    sentinel = df.apply(lambda col: col.astype(str).str.strip().str.lower()
                        .isin(JUNK_CATEGORY_VALUES) & col.notna())
    missing_cells = int(df.isna().sum().sum() + sentinel.sum().sum())
    missing_pct = missing_cells / total_cells * 100
    if missing_cells:
        _missing_by_col = {c: int(df[c].isna().sum() + sentinel[c].sum())
                           for c in df.columns}
        worst = max(_missing_by_col.items(), key=lambda kv: kv[1])
        issues.append({"check": "missing_values", "severity": "high" if missing_pct > 5 else "medium" if missing_pct >= 0.1 else "low",
                       "detail": f"{missing_cells} missing cell(s) ({missing_pct:.1f}% of all cells); "
                                 f"worst column '{worst[0]}' has {worst[1]} missing."})
        score -= min(30.0, missing_pct * 3)

    _dup_cols = [c for c in df.columns if c not in prof.flag_cols]
    dup_rows = int(df.duplicated(subset=_dup_cols).sum()) if _dup_cols else 0
    dup_pct = dup_rows / max(rows, 1) * 100
    if dup_rows:
        if prof.id_cols:
            detail = (f"{dup_rows} exact duplicate row(s) ({dup_pct:.1f}% "
                      "of rows), including ID columns. Verify and remove "
                      "only confirmed copies; totals include them now.")
            score -= min(20.0, dup_pct * 2)
        else:
            # Ticket/event rows can legitimately repeat every field.
            detail = (f"{dup_rows} repeated identical row(s) "
                      f"({dup_pct:.1f}% of rows) with no ID column to "
                      "prove they are copies — they may be real repeated "
                      "events/tickets. Do not delete blindly; confirm "
                      "with a source ID first. Totals include them.")
            score -= min(5.0, dup_pct * 0.5)
        issues.append({"check": "duplicate_rows", "severity": "medium",
                       "detail": detail})

    constant = [c for c in df.columns if c not in prof.flag_cols
                and df[c].nunique(dropna=True) <= 1]
    for col in constant:
        issues.append({"check": "constant_column", "severity": "low",
                       "detail": f"Column '{col}' has only one value — it adds no information "
                                 "to analysis (keep it only as a label, e.g. source)."})
    score -= min(5.0, 2.0 * len(constant))

    outlier_rows: set = set()
    outlier_detail = []
    for col in prof.numeric_cols:
        # Derived columns duplicate their inputs; percents are bounded.
        # Counting them inflates outlier rows and scares stakeholders.
        if "(derived)" in col.lower() or "percent" in col.lower() \
                or "pct" in col.lower():
            continue
        s = pd.to_numeric(df[col], errors="coerce").astype(float).dropna()
        if len(s) < 8:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce").astype(float)
        mask = (numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)
        n = int(mask.sum())
        if n:
            outlier_rows.update(df.index[mask].tolist())
            outlier_detail.append(f"{col}: {n}")
    outlier_pct = len(outlier_rows) / max(rows, 1) * 100
    if outlier_rows:
        issues.append({"check": "outliers_iqr", "severity": "medium" if outlier_pct > 5 else "low",
                       "detail": f"{len(outlier_rows):,} row(s) ({outlier_pct:.1f}%) have IQR outliers "
                                 f"({'; '.join(outlier_detail)}). Check if real big orders or entry errors "
                                 "before removing — see anomaly tool."})
        score -= min(5.0, outlier_pct * 0.5)

    bad_dates = 0
    for col in prof.date_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        bad_dates += int((parsed.isna() & df[col].notna()).sum())
    if bad_dates:
        issues.append({"check": "unparseable_dates", "severity": "high",
                       "detail": f"{bad_dates} date value(s) could not be parsed; those rows are "
                                 "excluded from trend/forecast."})
        score -= min(10.0, bad_dates / max(rows, 1) * 100)

    # Call-center / ops impossibilities: percent KPIs outside 0-100,
    # negative durations/counts, handled > offered, duplicate row
    # numbers. These silently corrupt weighted KPIs if unflagged.
    _rate_words = ("csat", "sla", "fcr", "abandon", "occupancy",
                   "accuracy", "attendance", "conversion", "percent",
                   "pct", "answer rate", "service level")
    for col in prof.numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        name = col.lower()
        if "%" in col or any(w in name for w in _rate_words):
            bad = int(((vals < 0) | (vals > 100)).sum())
            if bad:
                issues.append({
                    "check": "invalid_percent", "severity": "high",
                    "detail": f"Column '{col}' has {bad} value(s) "
                              "outside 0-100% — check whether some rows "
                              "store fractions (0.85) and others percent "
                              "points (85) before trusting its average."})
                score -= min(10.0, bad / max(rows, 1) * 100)
        if is_duration_column(df, col) or any(
                w in name for w in ("duration", "handle", "talk time",
                                    "wait", "calls", "count", "quantity")):
            bad = int((vals < 0).sum())
            if bad:
                issues.append({
                    "check": "negative_value", "severity": "high",
                    "detail": f"Column '{col}' has {bad} negative "
                              "value(s); durations/counts cannot be "
                              "negative — fix or exclude those rows "
                              "before averaging."})
                score -= min(10.0, bad / max(rows, 1) * 100)
    _offered = next((c for c in prof.numeric_cols
                     if "offered" in c.lower()
                     or "incoming" in c.lower()), None)
    if _offered:
        for col in prof.numeric_cols:
            if col != _offered and any(
                    w in col.lower() for w in
                    ("handled", "answered", "abandoned")):
                bad = int((pd.to_numeric(df[col], errors="coerce")
                           > pd.to_numeric(df[_offered],
                                           errors="coerce")).sum())
                if bad:
                    issues.append({
                        "check": "impossible_count", "severity": "high",
                        "detail": f"'{col}' exceeds '{_offered}' on "
                                  f"{bad} row(s) — handled/answered/"
                                  "abandoned cannot exceed offered "
                                  "calls; rates from these rows are "
                                  "not trustworthy."})
                    score -= min(10.0, bad / max(rows, 1) * 100)
    _ops = call_center_metrics(df)
    if _ops.get("ok") and _ops.get("reconciliation_rows"):
        issues.append({
            "check": "call_reconciliation", "severity": "high",
            "detail": (f"Incoming calls do not reconcile with "
                       f"Answered + Abandoned on "
                       f"{_ops['reconciliation_rows']} row(s) "
                       f"(total difference "
                       f"{_ops['reconciliation_diff']:.0f}) — answer/"
                       "abandonment rates need the source checked.")})
        score -= min(15.0, 5 + _ops["reconciliation_rows"] / max(rows, 1) * 100)
    for col in prof.id_cols:
        if is_id_like(col) and col.lower().strip() in (
                "index", "sr no", "s no", "serial number", "row number"):
            dup = int(df[col].duplicated().sum())
            if dup:
                issues.append({
                    "check": "duplicate_row_index", "severity": "medium",
                    "detail": f"Row-number column '{col}' repeats "
                              f"{dup} value(s) — rows may be duplicated "
                              "or merged from two exports."})
                score -= min(5.0, dup / max(rows, 1) * 50)

    if not prof.numeric_cols:
        issues.append({"check": "no_numeric_measure", "severity": "high",
                       "detail": "No numeric column found, so KPIs/forecast cannot be computed."})
        score -= 20
    if not prof.date_cols:
        issues.append({"check": "no_date_column", "severity": "medium",
                       "detail": "No date column found, so trend, forecast and month comparison "
                                 "are not possible."})
        score -= 10

    score = round(max(0.0, min(100.0, score)), 1)
    _blocking = any(i["severity"] in ("medium", "high") for i in issues)
    grade = ("Excellent" if score >= 90 and not _blocking else
             "Good" if score >= 75 else
             "Fair — fix issues before big decisions" if score >= 50 else
             "Poor — do not trust decisions on this data yet")
    table = pd.DataFrame(issues) if issues else pd.DataFrame(
        [{"check": "all_checks", "severity": "ok", "detail": "No issues found."}])
    return {
        "score": score, "grade": grade, "issues": issues, "table": table,
        "missing_cells": missing_cells, "missing_pct": round(missing_pct, 2),
        "duplicate_rows": dup_rows, "constant_columns": constant,
        "outlier_rows": len(outlier_rows), "bad_dates": bad_dates,
        "summary": f"Data quality score {score}/100 ({grade}). "
                   f"{len(issues)} issue(s): {missing_cells} missing cells, "
                   f"{dup_rows} duplicate rows, {len(outlier_rows)} outlier rows.",
    }
