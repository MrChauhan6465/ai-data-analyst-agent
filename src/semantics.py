"""User semantic confirmation/correction.

The agent detects what each column means (flow sum / rate average /
latest balance / category / date / identifier). Detection is heuristic,
so the user can confirm or correct it. Corrections are stored as a
small config dict (column -> role/aggregation) in session state or a
saved template — never with raw data — and applied by renaming the
working frame's measure semantics through explicit override columns
the analyzer already understands, plus a role map the dashboard reads.
"""
from __future__ import annotations

import pandas as pd

ROLES = ("auto", "measure_sum", "measure_average", "measure_latest",
         "category", "date", "identifier", "ignore")
ROLE_LABELS = {
    "auto": "Auto (agent decides)",
    "measure_sum": "Measure — total (sum)",
    "measure_average": "Measure — average (rate/level)",
    "measure_latest": "Measure — latest value (balance/cumulative)",
    "category": "Category (group by)",
    "date": "Date",
    "identifier": "Identifier (never summed)",
    "ignore": "Ignore this column",
}


def detected_roles(df: pd.DataFrame, prof) -> dict:
    """What the agent currently believes each column is."""
    from src.analyzer import measure_kind
    roles = {}
    for col in df.columns:
        if col in prof.date_cols:
            roles[col] = "date"
        elif col in prof.id_cols:
            roles[col] = "identifier"
        elif col in prof.numeric_cols:
            kind = measure_kind(df, col)
            roles[col] = {"flow": "measure_sum",
                          "cumulative": "measure_latest"}.get(
                              kind, "measure_average")
        elif col in prof.categorical_cols or col in prof.text_cols:
            roles[col] = "category"
        else:
            roles[col] = "auto"
    return roles


def clean_overrides(overrides: dict | None, columns) -> dict:
    """Keep only valid, non-auto overrides for existing columns."""
    out = {}
    for col, role in (overrides or {}).items():
        if col in columns and role in ROLES and role != "auto":
            out[str(col)] = role
    return out


def apply_overrides(df: pd.DataFrame, overrides: dict | None):
    """Return (working_df, overrides) honouring user corrections.

    - ignore: column dropped from the working copy only.
    - identifier/category: coerced to string labels so they can never
      be summed as measures.
    - date: parsed to datetime.
    - measure_*: coerced numeric; aggregation choice is carried in the
      returned overrides map for KPI/chart code that asks.
    The original frame is never mutated.
    """
    overrides = clean_overrides(overrides, list(df.columns))
    if not overrides:
        return df, {}
    out = df.copy()
    for col, role in overrides.items():
        if role == "ignore":
            out = out.drop(columns=[col])
        elif role in ("identifier", "category"):
            out[col] = out[col].astype(str)
        elif role == "date":
            # Reuse the main parser: ISO stays ISO (dayfirst swapped
            # 2024-01-05 to May), slash dates are day-first.
            from src.analyzer import parse_dates
            out[col] = parse_dates(out[col])
        elif role.startswith("measure_"):
            # Reuse the main parser: (1,200) is -1200, 1e5 is 100000,
            # 1.5 lakh is 150000 — regex stripping corrupted all three.
            from src.analyzer import parse_numeric_value
            out[col] = out[col].apply(parse_numeric_value).astype(float)
    return out, overrides


def aggregation_for(column: str, overrides: dict | None,
                    default: str) -> str:
    role = (overrides or {}).get(column)
    return {"measure_sum": "sum", "measure_average": "mean",
            "measure_latest": "latest"}.get(role, default)
