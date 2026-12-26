"""Excel sheet selection and safe multi-table joins.

Real business data rarely arrives as one perfect table. This module
lists workbook sheets, loads a chosen sheet (header row selectable),
and joins two tables on a user-picked key with reconciliation numbers
(rows before/after, matched/unmatched) so a bad join is visible
instead of silently multiplying rows.
"""
from __future__ import annotations

import io

import pandas as pd

MAX_JOIN_ROWS = 1_000_000


def excel_sheet_names(raw: bytes) -> list[str]:
    try:
        with pd.ExcelFile(io.BytesIO(raw)) as book:
            return list(book.sheet_names)
    except Exception as exc:
        raise ValueError(f"Could not read that Excel file: {exc}")


def load_excel_sheet(raw: bytes, sheet: str,
                     header_row: int = 0) -> pd.DataFrame:
    if isinstance(header_row, bool) or not isinstance(header_row, int) \
            or header_row < 0 or header_row > 20:
        raise ValueError("Header row must be between 1 and 21.")
    if not sheet or not isinstance(sheet, str):
        raise ValueError("Choose a sheet first.")
    try:
        df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet,
                           header=header_row)
    except Exception as exc:
        raise ValueError(f"Could not read that sheet: {exc}")
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Choose one sheet to load.")
    return df.dropna(how="all")


def _join_key(series: pd.Series) -> pd.Series:
    """Canonical join key: 1, 1.0, '1', '001', True all match;
    dates match their ISO text; missing keys never match anything
    (SQL semantics — pandas merge would match NaN to NaN)."""
    def canon(value):
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(value, bool):
            return "num:1" if value else "num:0"
        if isinstance(value, pd.Timestamp):
            return "date:" + value.strftime("%Y-%m-%d %H:%M:%S")
        text = str(value).strip()
        if text.lower() in ("", "nan", "none", "nat", "<na>"):
            return None
        try:
            number = float(text.replace(",", ""))
            if number == int(number):
                return f"num:{int(number)}"
            return f"num:{number:g}"
        except ValueError:
            pass
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.notna(parsed) and any(ch in text for ch in "-/"):
            return "date:" + parsed.strftime("%Y-%m-%d %H:%M:%S")
        return "str:" + text.casefold()
    return series.apply(canon)


def join_tables(left: pd.DataFrame, right: pd.DataFrame, left_key: str,
                right_key: str | None = None,
                how: str = "left") -> tuple[pd.DataFrame, dict]:
    """Join with reconciliation; refuses silent row explosion."""
    right_key = right_key or left_key
    if how not in ("left", "inner"):
        raise ValueError("Join type must be 'left' or 'inner'.")
    if left.columns.duplicated().any() or right.columns.duplicated().any():
        raise ValueError("A table has duplicate column names; rename "
                         "them before joining.")
    if left_key not in left.columns or right_key not in right.columns:
        raise ValueError("Join key column not found in one of the tables.")
    lk, rk = _join_key(left[left_key]), _join_key(right[right_key])
    right_set = set(rk.dropna())
    matched_left = int(lk.isin(right_set).sum())
    dup_right = int(rk[rk.notna()].duplicated().sum())
    # Estimate result size from key frequencies BEFORE materialising:
    # a many-to-many join must refuse, not allocate millions of rows.
    right_counts = rk.value_counts()
    per_left = lk.map(right_counts).fillna(0)
    estimated = int((per_left.where(per_left > 0, 1 if how == "left" else 0)).sum())
    if estimated > MAX_JOIN_ROWS:
        raise ValueError(
            f"Join would create about {estimated:,} rows (limit "
            f"{MAX_JOIN_ROWS:,}). Check for duplicate keys first — "
            f"right table has {dup_right:,} duplicate key rows.")
    left_w = left.copy(); right_w = right.copy()
    # Unique sentinel per missing key so NaNs never match each other.
    left_w["_join_key"] = [v if pd.notna(v) else f"\x00L{i}"
                           for i, v in enumerate(lk)]
    right_w["_join_key"] = [v if pd.notna(v) else f"\x00R{i}"
                            for i, v in enumerate(rk)]
    merged = left_w.merge(right_w, on="_join_key", how=how,
                          suffixes=("", "_joined")).drop(
                              columns=["_join_key"])
    report = {"left_rows": len(left), "right_rows": len(right),
              "result_rows": len(merged),
              "matched_left_rows": matched_left,
              "unmatched_left_rows": len(left) - matched_left,
              "duplicate_right_keys": dup_right,
              "how": how, "left_key": left_key, "right_key": right_key}
    if dup_right:
        report["warning"] = (
            f"Right table has {dup_right:,} duplicate key rows, so "
            f"matched left rows can repeat ({len(left):,} → "
            f"{len(merged):,} rows). Totals may double-count; "
            "verify this is intended.")
    return merged, report
