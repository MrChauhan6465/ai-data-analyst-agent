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

from src.analyzer import JUNK_CATEGORY_VALUES, profile


def data_quality(df: pd.DataFrame) -> dict:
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
    grade = ("Excellent" if score >= 90 else "Good" if score >= 75 else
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
