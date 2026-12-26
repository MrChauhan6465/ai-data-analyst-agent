"""Best-practice data cleaning: no random deletes, fully reversible.

Principles:
  * NOTHING is deleted by default. Rows/columns are dropped only
    when the user explicitly chooses drop for duplicates, outliers,
    or a column's missing strategy. Defaults are keep everywhere.
  * validate_data(df) first: per-column type inference, date-format
    detection (incl. ambiguous day/month), missing %, duplicates,
    outliers, invalid values, and a recommended missing strategy
    per column with the reason.
  * clean_data(df, choices) applies ONLY the user's choices:
    per-column missing strategy (keep / median / mean / mode /
    unknown / ffill / bfill / interpolate / flag / drop rows /
    drop column), duplicates (keep / flag / drop exact / keep last),
    outliers (keep / flag / cap-winsorise / drop; IQR, z-score or
    MAD), date parsing (auto-detected or explicit format, Excel
    serials, epoch seconds/ms, timezones), optional date parts
    (year/month/day/weekday/quarter), and safe type fixes (boolean
    text, numeric/currency/percent text, integer floats, whitespace,
    label-case merges, sentinel -> missing).
  * Reversible: the result carries the untouched original frame,
    dropped row ids, added/removed columns, a cell-level change log
    (capped) and an audit log; restore_original(result) returns the
    exact original. The app keeps an undo stack.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.analyzer import (JUNK_CATEGORY_VALUES, is_duration_column,
                          is_id_like, parse_duration_minutes, profile)
from src.data_quality import data_quality

SENTINELS = JUNK_CATEGORY_VALUES | {"not applicable", "missing", "unknown value",
                                    "tbd", "?", "--", "nil", "n.a."}
MISSING_CHOICES = ("keep", "impute_median", "impute_mean", "impute_mode",
                   "impute_unknown", "ffill", "bfill", "interpolate",
                   "flag", "drop_rows", "drop_column")
DUPLICATE_CHOICES = ("keep", "flag", "drop", "drop_exact", "drop_keep_last")
OUTLIER_CHOICES = ("keep", "flag", "cap", "drop")
OUTLIER_METHODS = ("iqr", "zscore", "mad")
# Explicit date formats offered in the UI (label -> strptime format).
DATE_FORMATS = {
    "auto": None,
    "YYYY-MM-DD": "%Y-%m-%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "DD-MM-YYYY": "%d-%m-%Y",
    "YYYY/MM/DD": "%Y/%m/%d",
    "DD Mon YYYY": "%d %b %Y",
    "Mon DD, YYYY": "%b %d, %Y",
    "YYYY-MM-DD HH:MM:SS": "%Y-%m-%d %H:%M:%S",
    "DD/MM/YYYY HH:MM": "%d/%m/%Y %H:%M",
}
_BOOL_MAP = {"yes": True, "y": True, "true": True, "t": True, "1": True,
             "no": False, "n": False, "false": False, "f": False,
             "0": False}


def _is_sentinel(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().str.lower().isin(SENTINELS)


def _numeric_coerce(series: pd.Series) -> pd.Series:
    cleaned = (series.astype(str).str.strip()
               .str.replace(r"[₹$€£,%\s]", "", regex=True)
               .str.replace(r"^\((.*)\)$", r"-\1", regex=True))
    return pd.to_numeric(cleaned, errors="coerce")


def detect_date_format(series: pd.Series) -> dict:
    """Detect how dates are stored: dtype, Excel serial, epoch, or a
    text format — including ambiguous DD/MM vs MM/DD."""
    s = series.dropna()
    if pd.api.types.is_datetime64_any_dtype(series):
        tz = getattr(series.dtype, "tz", None)
        return {"format": "datetime64", "label": "already datetime"
                + (f" ({tz})" if tz else ""), "parse_rate": 1.0,
                "ambiguous": False, "mixed": False}
    if pd.api.types.is_numeric_dtype(series) and len(s):
        med = float(pd.to_numeric(s, errors="coerce").median())
        if 20000 <= med <= 80000:
            return {"format": "excel_serial", "label": "Excel serial number",
                    "parse_rate": 1.0, "ambiguous": False, "mixed": False}
        if med > 1e12:
            return {"format": "epoch_ms", "label": "epoch milliseconds",
                    "parse_rate": 1.0, "ambiguous": False, "mixed": False}
        if med > 1e9:
            return {"format": "epoch_s", "label": "epoch seconds",
                    "parse_rate": 1.0, "ambiguous": False, "mixed": False}
        return {"format": None, "label": "numeric, not dates",
                "parse_rate": 0.0, "ambiguous": False, "mixed": False}
    sample = s[~_is_sentinel(s)].astype(str).str.strip().head(500)
    if sample.empty:
        return {"format": None, "label": "no values", "parse_rate": 0.0,
                "ambiguous": False, "mixed": False}
    scores = {}
    for label, fmt in DATE_FORMATS.items():
        if fmt is None:
            continue
        scores[label] = float(pd.to_datetime(
            sample, errors="coerce", format=fmt).notna().mean())
    # Datetime-with-time variants of the date-only formats.
    for label, fmt in list(DATE_FORMATS.items()):
        if fmt and "%H" not in fmt:
            scores[label + " + time"] = float(pd.to_datetime(
                sample, errors="coerce",
                format=fmt + " %H:%M:%S").notna().mean())
    best_label = max(scores, key=scores.get) if scores else None
    best = scores.get(best_label, 0.0)
    mixed_rate = float(pd.to_datetime(
        sample, errors="coerce", format="mixed",
        dayfirst=True).notna().mean())
    ambiguous = (scores.get("DD/MM/YYYY", 0) >= 0.8
                 and scores.get("MM/DD/YYYY", 0) >= 0.8)
    if best >= 0.8:
        fmt = DATE_FORMATS.get(best_label.replace(" + time", ""))
        if best_label.endswith(" + time") and fmt:
            fmt = fmt + " %H:%M:%S"
        return {"format": fmt, "label": best_label,
                "parse_rate": round(best, 3), "ambiguous": ambiguous,
                "mixed": mixed_rate > best + 0.05}
    if mixed_rate >= 0.8:
        return {"format": "mixed", "label": "mixed text formats",
                "parse_rate": round(mixed_rate, 3),
                "ambiguous": ambiguous, "mixed": True}
    return {"format": None, "label": "not dates",
            "parse_rate": round(mixed_rate, 3), "ambiguous": ambiguous,
            "mixed": False}


def parse_date_series(series: pd.Series, date_format: str = "auto",
                      dayfirst: bool | None = None):
    """Parse dates with an explicit or auto-detected format.

    Returns (parsed Series, info dict). Timezone-aware values are
    converted to UTC then made naive so downstream code is uniform.
    Ambiguous DD/MM vs MM/DD defaults to day-first (Indian files)
    unless dayfirst=False, and is always reported in info.
    """
    info = detect_date_format(series)
    fmt = DATE_FORMATS.get(date_format, date_format) \
        if date_format != "auto" else info["format"]
    if date_format == "auto" and info.get("ambiguous") \
            and dayfirst is not None:
        fmt = "%d/%m/%Y" if dayfirst else "%m/%d/%Y"
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
    elif fmt == "excel_serial":
        parsed = pd.to_datetime(pd.to_numeric(series, errors="coerce"),
                                unit="D", origin="1899-12-30",
                                errors="coerce")
    elif fmt in ("epoch_ms", "epoch_s"):
        parsed = pd.to_datetime(pd.to_numeric(series, errors="coerce"),
                                unit="ms" if fmt == "epoch_ms" else "s",
                                errors="coerce", utc=True)
    elif fmt and fmt != "mixed":
        parsed = pd.to_datetime(series, errors="coerce", format=fmt)
        # Fall back per-row for values with/without a time part.
        bad = parsed.isna() & series.notna() & ~_is_sentinel(series)
        if bad.any():
            parsed.loc[bad] = pd.to_datetime(
                series[bad], errors="coerce", format="mixed",
                dayfirst=True if dayfirst is None else dayfirst)
    else:
        parsed = pd.to_datetime(
            series, errors="coerce", format="mixed",
            dayfirst=True if dayfirst is None else dayfirst)
    if getattr(parsed.dtype, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    info = {**info, "used_format": fmt or "mixed",
            "dayfirst": True if dayfirst is None else dayfirst,
            "parsed": int(parsed.notna().sum()),
            "unparseable": int((parsed.isna() & series.notna()
                                & ~_is_sentinel(series)).sum())}
    return parsed, info


def add_date_parts(df: pd.DataFrame, date_cols: list[str]) -> list[str]:
    """Add year/month/day/weekday/quarter columns for date columns."""
    added = []
    for col in date_cols:
        if col not in df.columns:
            continue
        s = pd.to_datetime(df[col], errors="coerce")
        base = re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")
        parts = {"year": s.dt.year, "month": s.dt.month,
                 "day": s.dt.day, "weekday": s.dt.day_name(),
                 "quarter": s.dt.quarter}
        for suffix, values in parts.items():
            name = f"{base}_{suffix}"
            if name not in df.columns:
                df[name] = values
                added.append(name)
    return added


def infer_column_type(series: pd.Series, col: str = "") -> str:
    """Best-practice inferred type: id/email/date/boolean/integer/
    numeric/category/text."""
    name = str(col).lower()
    s = series[~_is_sentinel(series)].dropna()
    if is_id_like(col) or "email" in name or "phone" in name \
            or "mobile" in name:
        return "id"
    if col and is_duration_column(series.to_frame(col), col):
        return "duration"
    if detect_date_format(series)["parse_rate"] >= 0.8 and (
            any(h in name for h in ("date", "time", "day", "month",
                                    "created", "updated"))
            or pd.api.types.is_datetime64_any_dtype(series)):
        return "date"
    if len(s):
        lowered = s.astype(str).str.strip().str.lower()
        if set(lowered.unique()) <= set(_BOOL_MAP) \
                and lowered.nunique() <= 2 \
                and not pd.api.types.is_numeric_dtype(series):
            return "boolean"
        coerced = _numeric_coerce(s)
        if coerced.notna().mean() >= 0.95:
            vals = coerced.dropna()
            return "integer" if len(vals) and bool(
                (vals % 1 == 0).all()) else "numeric"
    uniq = s.nunique()
    if uniq <= 50 or (len(s) and uniq / len(s) < 0.5):
        return "category"
    return "text"


def recommend_missing_strategy(df: pd.DataFrame) -> dict:
    """Per-column recommended missing strategy + reason.

    Never recommends deleting rows: ids/dates keep, skewed numeric
    median, near-normal numeric mean, binary/category mode,
    high-missing flag (drop column only by explicit user choice).
    """
    out = {}
    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum() + _is_sentinel(s).sum())
        pct = missing / max(len(df), 1) * 100
        kind = infer_column_type(s, col)
        if missing == 0:
            strategy, reason = "keep", "no missing values"
        elif kind == "id":
            strategy, reason = "keep", \
                "identifier/contact column — never invent values"
        elif kind == "date":
            strategy, reason = "keep", \
                "event dates should not be invented; filter at analysis time"
        elif pct > 40:
            strategy, reason = "flag", \
                f"{pct:.0f}% missing — flag it; drop the column only if you choose"
        elif kind in ("numeric", "integer"):
            vals = pd.to_numeric(s, errors="coerce").dropna()
            skew = float(vals.skew()) if len(vals) > 2 else 0.0
            if vals.nunique() <= 2:
                strategy, reason = "impute_mode", "binary/flag column"
            elif abs(skew) > 1:
                strategy, reason = "impute_median", \
                    f"skewed distribution (skew {skew:.1f}) — median is robust"
            else:
                strategy, reason = "impute_mean", \
                    "roughly symmetric numeric — mean is efficient"
        elif kind == "boolean":
            strategy, reason = "impute_mode", "boolean column"
        elif kind == "category":
            top_share = float(s.value_counts(normalize=True).iloc[0]) \
                if s.notna().any() else 0.0
            if top_share >= 0.5:
                strategy, reason = "impute_mode", \
                    f"dominant category ({top_share:.0%})"
            else:
                strategy, reason = "impute_unknown", \
                    "no dominant category — explicit Unknown beats guessing"
        else:
            strategy, reason = "impute_unknown", "free text"
        out[col] = {"strategy": strategy, "reason": reason,
                    "missing": missing, "missing_pct": round(pct, 1),
                    "inferred_type": kind}
    return out


def winsorise_bounds(col: str, series: pd.Series,
                     method: str = "iqr") -> tuple[float, float]:
    """Outlier fences (IQR / z-score / MAD), domain-clamped.

    Raw fences can be impossible values — e.g. quantity/discount
    fences of [-50, 150]. Counts, ages, money and percents cannot go
    below 0, percents cannot exceed 100, and 0-1 rates cannot exceed
    1, so the clamp bounds respect that (invalid negatives in a
    count column are clamped up to 0, never left negative).
    """
    if method not in OUTLIER_METHODS:
        raise ValueError(f"outlier method must be one of {OUTLIER_METHODS}")
    s = pd.to_numeric(series, errors="coerce").astype(float)
    if method == "zscore":
        centre, spread = float(s.mean()), float(s.std(ddof=0))
        lo, hi = centre - 3 * spread, centre + 3 * spread
    elif method == "mad":
        centre = float(s.median())
        mad = float((s - centre).abs().median())
        spread = 1.4826 * mad
        lo, hi = centre - 3.5 * spread, centre + 3.5 * spread
    else:
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        lo, hi = float(q1 - 1.5 * (q3 - q1)), float(q3 + 1.5 * (q3 - q1))
    name = str(col).lower()
    non_negative = any(h in name for h in (
        "quantity", "qty", "count", "age", "percent", "pct", "sales",
        "revenue", "amount", "price", "cost", "fee", "salary", "units",
        "hours", "days", "marks", "score")) or bool((s.dropna() >= 0).all())
    if non_negative:
        lo = max(lo, 0.0)
    if "percent" in name or "pct" in name:
        hi = min(hi, 100.0)
    elif any(h in name for h in ("rate", "ratio")) \
            and float(s.max()) <= 1.0:
        hi = min(hi, 1.0)
    return lo, max(hi, lo)


def _outlier_mask(series: pd.Series, method: str = "iqr",
                  col: str = "") -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    valid = s.dropna()
    if len(valid) < 8:
        return pd.Series(False, index=series.index)
    if method == "iqr":
        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
        if q3 - q1 == 0:
            return pd.Series(False, index=series.index)
    lo, hi = winsorise_bounds(col, s, method=method)
    if hi <= lo:
        return pd.Series(False, index=series.index)
    # Use unclamped detection for the low side of signed measures:
    # domain clamp only raises lo to 0, which is exactly the invalid
    # region for non-negative columns, so lo/hi here are correct.
    return (s < lo) | (s > hi)


def validate_data(df: pd.DataFrame) -> dict:
    """Per-column validation report before any cleaning decision."""
    prof = profile(df)
    recommendations = recommend_missing_strategy(df)
    rows = []
    for col in df.columns:
        s = df[col]
        sentinel = int(_is_sentinel(s).sum())
        missing = int(s.isna().sum()) + sentinel
        kind = ("date" if col in prof.date_cols else
                "numeric" if col in prof.numeric_cols else "category")
        type_issues = 0
        issue_detail = []
        if kind == "category":
            coerced = _numeric_coerce(s[~_is_sentinel(s)].dropna())
            if len(coerced) and coerced.notna().mean() >= 0.8 \
                    and coerced.notna().mean() < 1.0:
                type_issues = int(coerced.isna().sum())
                issue_detail.append(
                    f"{type_issues} non-numeric value(s) in a mostly-"
                    "numeric column")
            elif len(coerced) and coerced.notna().mean() >= 0.95:
                issue_detail.append("numeric values stored as text "
                                    "(symbols/commas) — safe to convert")
            # Case/whitespace variants of the same label.
            labels = s.dropna().astype(str)
            normalised = labels.str.strip().str.lower()
            variants = int(labels.nunique() - normalised.nunique())
            if variants > 0:
                type_issues += variants
                issue_detail.append(
                    f"{variants} label variant(s) differ only by "
                    "case/whitespace")
        date_info = detect_date_format(s) if kind == "date" else {}
        if kind == "date":
            parsed, info = parse_date_series(s)
            bad = info["unparseable"]
            if bad:
                type_issues += bad
                issue_detail.append(f"{bad} unparseable date(s)")
            if info["ambiguous"]:
                issue_detail.append(
                    "ambiguous DD/MM vs MM/DD — day-first assumed, "
                    "confirm in cleaning choices")
            if info["mixed"]:
                issue_detail.append("mixed date formats in one column")
        if s.nunique(dropna=True) <= 1 and len(df) > 1:
            issue_detail.append("constant column (no variation)")
        outliers = int(_outlier_mask(s, col=col).sum()) \
            if kind == "numeric" else 0
        invalid = 0
        if kind == "numeric":
            name = col.lower()
            vals = pd.to_numeric(s, errors="coerce")
            if any(h in name for h in ("quantity", "qty", "age", "count",
                                       "duration", "handle", "calls",
                                       "answer speed", "waiting",
                                       "talk")):
                invalid = int((vals < 0).sum())
                if invalid:
                    issue_detail.append(f"{invalid} negative value(s) in a "
                                        "count/duration column")
            if "percent" in name or "pct" in name or "%" in col or any(
                    h in name for h in ("csat", "sla", "fcr", "abandon",
                                        "occupancy", "answer rate",
                                        "service level")):
                over = int(((vals < 0) | (vals > 100)).sum())
                if over:
                    invalid += over
                    issue_detail.append(f"{over} percent value(s) outside 0-100")
        rec = recommendations[col]
        rows.append({
            "column": col, "type": kind,
            "inferred_type": rec["inferred_type"],
            "current_dtype": str(s.dtype),
            "date_format": date_info.get("label", "—"),
            "missing": missing,
            "missing_pct": round(missing / max(len(df), 1) * 100, 1),
            "sentinel_labels": sentinel,
            "unique_values": int(s.nunique(dropna=True)),
            "type_issues": type_issues, "outliers_iqr": outliers,
            "invalid_values": invalid,
            "issues": "; ".join(issue_detail) or "—",
            "recommended_missing": rec["strategy"],
            "recommendation_reason": rec["reason"],
            "suggested_action":
                f"Missing: {rec['strategy']} ({rec['reason']})"
                if missing else
                "Outliers: keep/flag/cap — your choice, never auto-delete"
                if outliers else
                "Type fix will be applied + logged" if type_issues else
                "No action needed"})
    table = pd.DataFrame(rows, columns=[
        "column", "type", "inferred_type", "current_dtype",
        "date_format", "missing", "missing_pct", "sentinel_labels",
        "unique_values", "type_issues", "outliers_iqr",
        "invalid_values", "issues", "recommended_missing",
        "recommendation_reason", "suggested_action"])
    dq = data_quality(df)
    duplicates = int(df.duplicated().sum())
    summary = (
        f"Validation: {len(df):,} rows x {len(df.columns)} columns, "
        f"quality {dq['score']}/100 ({dq['grade']}), "
        f"{int(table['missing'].sum())} missing/sentinel cells, "
        f"{duplicates} exact duplicate rows, "
        f"{int(table['outliers_iqr'].sum())} IQR outlier cells, "
        f"{int(table['type_issues'].sum())} type issue(s). "
        "Nothing is deleted by default — choose per column below; "
        "every change is audited and reversible (undo).")
    dup_groups = int(df[df.duplicated(keep=False)]
                     .drop_duplicates().shape[0]) if duplicates else 0
    return {"ok": True, "table": table, "duplicates": duplicates,
            "duplicate_groups": dup_groups,
            "recommendations": recommendations,
            "quality": dq, "summary": summary}


def _snapshot(df: pd.DataFrame) -> dict:
    dq = data_quality(df)
    return {"rows": len(df), "columns": len(df.columns),
            "missing_cells": dq["missing_cells"],
            "duplicate_rows": dq["duplicate_rows"],
            "outlier_rows": dq["outlier_rows"],
            "quality_score": dq["score"]}


def restore_original(result: dict) -> pd.DataFrame:
    """Undo cleaning exactly: return a copy of the pre-clean frame."""
    if not isinstance(result, dict) or "original_df" not in result:
        raise ValueError("This cleaning result has no original snapshot.")
    return result["original_df"].copy(deep=True)


def _change_log(original: pd.DataFrame, cleaned: pd.DataFrame,
                cap: int = 5000) -> tuple[pd.DataFrame, int]:
    """Cell-level before/after for common rows+columns (capped)."""
    rows, total = [], 0
    common_cols = [c for c in original.columns if c in cleaned.columns]
    common_idx = original.index.intersection(cleaned.index)
    for col in common_cols:
        before = original.loc[common_idx, col]
        after = cleaned.loc[common_idx, col]
        both_na = before.isna() & after.isna()
        changed = ~(both_na | (before.astype(str) == after.astype(str)))
        total += int(changed.sum())
        for idx in common_idx[changed][:max(cap - len(rows), 0)]:
            rows.append({"row_id": idx, "column": col,
                         "before": str(before.loc[idx])[:80],
                         "after": str(after.loc[idx])[:80]})
        if len(rows) >= cap:
            break
    return pd.DataFrame(rows, columns=["row_id", "column", "before",
                                       "after"]), total


def clean_data(df: pd.DataFrame, missing: str = "keep",
               duplicates: str = "keep", outliers: str = "keep",
               fix_types: bool = True,
               per_column_missing: dict | None = None,
               per_column_fill: dict | None = None,
               duplicate_subset: list | None = None,
               outlier_method: str = "iqr",
               date_format: str = "auto",
               dayfirst: bool | None = None,
               add_date_parts_flag: bool = False) -> dict:
    """Apply ONLY explicit choices; defaults delete nothing.

    Returns cleaned copy + before/after + audit + change log +
    original snapshot (restore_original(result) undoes everything).
    """
    if missing not in MISSING_CHOICES:
        raise ValueError(f"missing must be one of {MISSING_CHOICES}")
    if duplicates not in DUPLICATE_CHOICES:
        raise ValueError(f"duplicates must be one of {DUPLICATE_CHOICES}")
    if outliers not in OUTLIER_CHOICES:
        raise ValueError(f"outliers must be one of {OUTLIER_CHOICES}")
    if outlier_method not in OUTLIER_METHODS:
        raise ValueError(f"outlier_method must be one of {OUTLIER_METHODS}")
    for col, choice in (per_column_missing or {}).items():
        if col not in df.columns:
            raise ValueError(f"Unknown column in per-column missing: {col}")
        if choice not in MISSING_CHOICES:
            raise ValueError(
                f"Missing choice for {col} must be one of {MISSING_CHOICES}")
    if duplicate_subset:
        unknown = [c for c in duplicate_subset if c not in df.columns]
        if unknown:
            raise ValueError(f"Unknown duplicate subset columns: {unknown}")
    before = _snapshot(df)
    original = df.copy(deep=True)
    out = df.copy(deep=True)
    audit: list[dict] = []

    def log(step, column, affected, detail):
        if affected:
            audit.append({"step_order": len(audit) + 1, "step": step,
                          "column": column, "affected": int(affected),
                          "detail": detail, "reversible": True})

    # 1. Sentinel labels -> true missing (always, logged).
    for col in out.columns:
        mask = _is_sentinel(out[col])
        if mask.any():
            out.loc[mask, col] = np.nan
            log("sentinel_to_missing", col, mask.sum(),
                "Labels like 'unknown'/'N/A' treated as missing")
    # 2. Type fixes: dates (detected/explicit format), boolean text,
    # numeric/currency/percent text, integer floats, whitespace,
    # email lower-casing, label case variants. All logged, reversible.
    date_cols_clean = []
    if fix_types:
        prof = profile(out)
        for col in list(out.columns):
            inferred = infer_column_type(out[col], col)
            if inferred == "duration" and not \
                    pd.api.types.is_numeric_dtype(out[col]):
                minutes = parse_duration_minutes(out[col])
                _name = col.lower()
                if "second" in _name or _name.endswith((" sec", " secs")):
                    out[col] = (minutes * 60).round(2)
                    _unit = "seconds"
                elif "hour" in _name:
                    out[col] = (minutes / 60).round(4)
                    _unit = "hours"
                else:
                    out[col] = minutes.round(2)
                    _unit = "minutes"
                log("duration_parse", col, int(out[col].notna().sum()),
                    f"Clock/timedelta duration converted to numeric "
                    f"{_unit}; not treated as a calendar date")
                continue
            if col in prof.date_cols or inferred == "date":
                parsed, info = parse_date_series(
                    out[col], date_format=date_format, dayfirst=dayfirst)
                converted = int(parsed.notna().sum())
                out[col] = parsed
                date_cols_clean.append(col)
                log("date_parse", col, converted,
                    f"Parsed as dates ({info['label']}, used "
                    f"{info['used_format']}, dayfirst={info['dayfirst']}"
                    + (", AMBIGUOUS day/month" if info["ambiguous"] else "")
                    + f"); {info['unparseable']} unparseable -> missing "
                      "(rows kept, never deleted)")
                continue
            if pd.api.types.is_numeric_dtype(out[col]):
                # Integer-valued floats -> integer type (nullable if
                # missing), except identifier columns.
                vals = pd.to_numeric(out[col], errors="coerce")
                if inferred == "integer" and not is_id_like(col):
                    new_dtype = "Int64" if vals.isna().any() else "int64"
                    if str(out[col].dtype) != new_dtype:
                        out[col] = vals.astype(new_dtype)
                        log("float_to_integer", col,
                            int(vals.notna().sum()),
                            "Integer-valued floats converted to integer type")
                continue
            s = out[col]
            text = s.astype(str).str.strip().str.replace(
                r"\s+", " ", regex=True)
            changed_ws = int((s.notna() & (s.astype(str) != text)).sum())
            out[col] = text.where(s.notna(), np.nan)
            log("trim_whitespace", col, changed_ws,
                "Leading/trailing/repeated spaces normalised")
            if inferred == "boolean":
                mapped = out[col].astype(str).str.strip().str.lower().map(
                    _BOOL_MAP)
                out[col] = mapped.where(out[col].notna(), np.nan) \
                    .astype("boolean")
                log("text_to_boolean", col, int(mapped.notna().sum()),
                    "Yes/No/True/False text converted to boolean")
                continue
            coerced = _numeric_coerce(out[col].dropna())
            if len(coerced) and coerced.notna().mean() >= 0.95:
                full = _numeric_coerce(out[col])
                converted = int(full.notna().sum())
                if infer_column_type(full, col) == "integer" \
                        and not is_id_like(col):
                    full = full.astype(
                        "Int64" if full.isna().any() else "int64")
                out[col] = full
                log("text_to_numeric", col, converted,
                    "Currency/percent/comma text converted to numbers")
                continue
            if "email" in str(col).lower():
                lowered = out[col].astype(str).str.lower()
                changed = int((out[col].notna()
                               & (out[col].astype(str) != lowered)).sum())
                out[col] = lowered.where(out[col].notna(), np.nan)
                log("email_lowercase", col, changed,
                    "Emails lower-cased for matching/dedup")
                continue
            # Merge case variants to the most common spelling.
            labels = out[col].dropna().astype(str)
            if len(labels):
                canonical = (labels.groupby(labels.str.lower())
                             .agg(lambda x: x.value_counts().idxmax()))
                mapped = out[col].astype(str).str.lower().map(canonical)
                changed = int((out[col].notna()
                               & (out[col].astype(str) != mapped)).sum())
                out[col] = mapped.where(out[col].notna(), np.nan)
                log("label_case_merge", col, changed,
                    "Case variants merged to most common spelling")
    else:
        date_cols_clean = profile(out).date_cols

    # 3. Duplicates: keep by default; flag or drop only if chosen.
    # Original index is preserved so dropped row ids are auditable.
    if duplicates != "keep":
        subset = duplicate_subset or None
        dup_mask = out.duplicated(subset=subset, keep=False)
        if duplicates == "flag":
            out["is_exact_duplicate"] = dup_mask
            log("flag_duplicates", ", ".join(subset or ["(all columns)"]),
                dup_mask.sum(),
                "Added is_exact_duplicate flag; no rows deleted")
        else:
            keep = "last" if duplicates == "drop_keep_last" else "first"
            drop_mask = out.duplicated(subset=subset, keep=keep)
            dropped_ids = list(out.index[drop_mask])
            out = out[~drop_mask]
            log("drop_duplicates",
                ", ".join(subset or ["(all columns)"]), drop_mask.sum(),
                f"Exact duplicates removed (kept {keep}); dropped row "
                f"ids: {dropped_ids[:20]}"
                + ("..." if len(dropped_ids) > 20 else "")
                + "; reversible via undo")

    # 4. Outliers: keep by default; flag / cap / drop only if chosen.
    if outliers != "keep":
        prof = profile(out)
        drop_mask = pd.Series(False, index=out.index)
        any_flag = pd.Series(False, index=out.index)
        for col in prof.numeric_cols:
            if "(derived)" in col.lower() \
                    or pd.api.types.is_bool_dtype(out[col]):
                continue
            s = pd.to_numeric(out[col], errors="coerce").astype(float)
            lo, hi = winsorise_bounds(col, s, method=outlier_method)
            mask = _outlier_mask(out[col], method=outlier_method,
                                 col=col) | (s < lo) | (s > hi)
            mask = mask.fillna(False)
            if not mask.any():
                continue
            if outliers == "flag":
                flag_col = f"is_outlier_{col}"
                out[flag_col] = mask
                any_flag |= mask
                log("flag_outliers", col, mask.sum(),
                    f"Added {flag_col} ({outlier_method} fences "
                    f"[{lo:.2f}, {hi:.2f}]); no values changed/deleted")
            elif outliers == "cap":
                out[col] = s.clip(lower=lo, upper=hi)
                log("cap_outliers", col, mask.sum(),
                    f"Winsorised ({outlier_method}) to [{lo:.2f}, {hi:.2f}] "
                    "(bounds clamped to the valid domain, e.g. "
                    "counts/percents never below 0, percent max 100)")
            else:
                drop_mask |= mask
                log("drop_outlier_rows", col, mask.sum(),
                    f"Rows with {outlier_method} outliers in this "
                    "column removed (explicit choice; reversible)")
        if outliers == "flag" and any_flag.any():
            out["is_outlier_any"] = any_flag
        if outliers == "drop" and drop_mask.any():
            out = out[~drop_mask]

    # 5. Missing values: per-column strategy (global default = keep).
    choices = {c: (per_column_missing or {}).get(c, missing)
               for c in out.columns}
    drop_row_cols = [c for c, ch in choices.items() if ch == "drop_rows"]
    for col, choice in list(choices.items()):
        if choice in ("keep", "drop_rows"):
            continue
        if choice == "drop_column":
            n = int(out[col].isna().sum())
            out = out.drop(columns=[col])
            log("drop_column", col, max(n, 1),
                "Column dropped by explicit per-column choice; "
                "reversible via undo")
            continue
        n = int(out[col].isna().sum())
        if not n:
            continue
        if choice == "flag":
            out[f"{col}_was_missing"] = out[col].isna()
            log("flag_missing", col, n,
                f"Added {col}_was_missing indicator; values kept missing")
            continue
        if choice in ("ffill", "bfill"):
            out[col] = out[col].ffill() if choice == "ffill" \
                else out[col].bfill()
            filled = n - int(out[col].isna().sum())
            log(choice, col, filled,
                f"{'Forward' if choice == 'ffill' else 'Backward'}-filled "
                "from neighbouring rows (order preserved)")
            continue
        if choice == "interpolate":
            if pd.api.types.is_datetime64_any_dtype(out[col]):
                stamps = out[col].astype("int64").where(out[col].notna())
                filled_stamps = stamps.interpolate(
                    method="linear", limit_direction="both")
                out[col] = pd.to_datetime(filled_stamps)
            else:
                numeric = pd.to_numeric(out[col], errors="coerce")
                out[col] = numeric.interpolate(
                    method="linear", limit_direction="both")
            filled = n - int(out[col].isna().sum())
            log("interpolate", col, filled,
                "Linear interpolation between neighbouring values")
            continue
        fill = (per_column_fill or {}).get(col)
        if fill is not None:
            out[col] = out[col].fillna(fill)
            log("impute_constant", col, n, f"Filled with {fill!r}")
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            if choice == "impute_mode":
                mode = out[col].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else pd.NaT
            else:
                fill = out[col].median()
            out[col] = out[col].fillna(fill)
            log(choice, col, n, f"Filled with median/mode date {fill}")
        elif pd.api.types.is_numeric_dtype(out[col]) \
                or pd.api.types.is_bool_dtype(out[col]):
            numeric = pd.to_numeric(out[col], errors="coerce")
            if choice == "impute_mean":
                fill = float(numeric.mean())
            elif choice in ("impute_mode", "impute_unknown"):
                mode = numeric.mode(dropna=True)
                fill = float(mode.iloc[0]) if len(mode) else 0.0
            else:
                fill = float(numeric.median())
            out[col] = numeric.fillna(fill)
            log(choice, col, n, f"Filled with {fill:.4g}")
        else:
            if choice == "impute_unknown":
                fill = "Unknown"
            else:
                mode = out[col].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else "Unknown"
            out[col] = out[col].fillna(fill)
            log(choice, col, n, f"Filled with {fill!r}")
    if drop_row_cols:
        present = [c for c in drop_row_cols if c in out.columns]
        mask = out[present].isna().any(axis=1)
        dropped_ids = list(out.index[mask])
        out = out[~mask]
        log("drop_rows_missing", ", ".join(present), mask.sum(),
            "Rows with missing values in explicitly chosen columns "
            f"removed; dropped row ids: {dropped_ids[:20]}"
            + ("..." if len(dropped_ids) > 20 else "")
            + "; reversible via undo")

    # 6. Optional date parts (year/month/day/weekday/quarter).
    if add_date_parts_flag:
        present_dates = [c for c in date_cols_clean if c in out.columns]
        added = add_date_parts(out, present_dates)
        if added:
            log("add_date_parts", ", ".join(present_dates), len(out),
                "Added date-part columns: " + ", ".join(added))

    after = _snapshot(out)
    comparison = pd.DataFrame([
        {"metric": k, "before": before[k], "after": after[k],
         "change": after[k] - before[k]} for k in before])
    audit_table = pd.DataFrame(audit) if audit else pd.DataFrame(
        [{"step_order": 0, "step": "none", "column": "—", "affected": 0,
          "detail": "No changes were needed/applied",
          "reversible": True}])
    dropped_row_ids = list(original.index.difference(out.index))
    added_columns = [c for c in out.columns if c not in original.columns]
    removed_columns = [c for c in original.columns if c not in out.columns]
    change_log, changed_cells = _change_log(original, out)
    summary = (
        f"Cleaning complete: rows {before['rows']:,} -> {after['rows']:,}, "
        f"missing cells {before['missing_cells']} -> {after['missing_cells']}, "
        f"duplicates {before['duplicate_rows']} -> {after['duplicate_rows']}, "
        f"quality {before['quality_score']} -> {after['quality_score']}/100. "
        f"{len(audit)} audit step(s), {changed_cells} changed cell(s), "
        f"{len(dropped_row_ids)} row(s) dropped (explicit choices only). "
        "Fully reversible — undo restores the exact original.")
    return {"ok": True, "df": out, "original_df": original,
            "reversible": True,
            "dropped_row_ids": dropped_row_ids,
            "added_columns": added_columns,
            "removed_columns": removed_columns,
            "change_log": change_log,
            "changed_cells": changed_cells,
            "change_log_truncated": changed_cells > len(change_log),
            "before": before, "after": after,
            "comparison": comparison, "audit": audit_table,
            "summary": summary,
            "choices": {"missing": missing, "duplicates": duplicates,
                        "outliers": outliers,
                        "outlier_method": outlier_method,
                        "fix_types": fix_types,
                        "per_column_missing": dict(per_column_missing or {}),
                        "date_format": date_format, "dayfirst": dayfirst,
                        "add_date_parts": add_date_parts_flag}}
