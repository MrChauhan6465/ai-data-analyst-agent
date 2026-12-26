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
    if header_row < 0 or header_row > 20:
        raise ValueError("Header row must be between 1 and 21.")
    df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet,
                       header=header_row)
    return df.dropna(how="all")


def join_tables(left: pd.DataFrame, right: pd.DataFrame, left_key: str,
                right_key: str | None = None,
                how: str = "left") -> tuple[pd.DataFrame, dict]:
    """Join with reconciliation; refuses silent row explosion."""
    right_key = right_key or left_key
    if how not in ("left", "inner"):
        raise ValueError("Join type must be 'left' or 'inner'.")
    if left_key not in left.columns or right_key not in right.columns:
        raise ValueError("Join key column not found in one of the tables.")
    left_keys = left[left_key].astype(str)
    right_keys = right[right_key].astype(str)
    matched_left = int(left_keys.isin(set(right_keys)).sum())
    dup_right = int(right_keys.duplicated().sum())
    merged = left.merge(right, left_on=left_key, right_on=right_key,
                        how=how, suffixes=("", "_joined"))
    report = {"left_rows": len(left), "right_rows": len(right),
              "result_rows": len(merged),
              "matched_left_rows": matched_left,
              "unmatched_left_rows": len(left) - matched_left,
              "duplicate_right_keys": dup_right,
              "how": how, "left_key": left_key, "right_key": right_key}
    if len(merged) > MAX_JOIN_ROWS:
        raise ValueError(
            f"Join would create {len(merged):,} rows (limit "
            f"{MAX_JOIN_ROWS:,}). Check for duplicate keys first — "
            f"right table has {dup_right:,} duplicate key rows.")
    if dup_right and len(merged) > len(left):
        report["warning"] = (
            f"Right table has {dup_right:,} duplicate key rows, so the "
            f"join grew {len(left):,} → {len(merged):,} rows. Totals "
            "may double-count; verify this is intended.")
    return merged, report
