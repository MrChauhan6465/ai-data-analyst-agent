"""Core data profiling, KPI and chart-data logic.

No Streamlit / no LLM dependency here so everything is unit-testable.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pandas as pd


def is_id_like(column: str) -> bool:
    """Identifier columns (Order Id, Product Id, Postal Code, Year).

    These are labels, not measures: never sum/average them, never use
    them as ML drivers/anomaly features, and never headline them.
    """
    # Duplicate join columns arrive as film_id:1 / customer_id:2;
    # the suffix is a join artifact, the base is still an identifier.
    base = re.sub(r"[:#]\d+$", "", str(column).strip())
    name = re.sub(r"[^a-z0-9]+", " ", base.lower()).strip()
    return (name in {"id", "postal code", "zip code", "zip", "pin code",
                     "sku", "barcode", "isbn", "month", "day", "hour",
                     "quarter", "week",
                     "pincode", "year", "phone", "mobile", "email",
                     "email address", "url", "website",
                     # Row-number columns exported by Excel/pandas are
                     # labels, never measures: an "Index" KPI averaging
                     # 1..N was the call-center failure. Exact names
                     # only, so "Price Index" stays a real measure.
                     "index", "unnamed 0", "unnamed", "sr no", "s no",
                     "sr number", "serial number", "serial no",
                     "row number", "row no", "row id"}
            or name.endswith(" email")
            or name.endswith(" id") or name.endswith(" year")
            or name.endswith((" number", " code"))
            or name in {"phone number", "account number"})


def is_year_column(column: str | None) -> bool:
    """release_year / birth_year: a year label, not an event date."""
    name = re.sub(r"[^a-z0-9]+", " ", str(column or "").lower()).strip()
    return name == "year" or name.endswith(" year")


def is_money_rate_column(column: str | None) -> bool:
    """rental_rate / hire_rate: money charged, not a percentage.

    Bare "rate" is ambiguous: answer/conversion/interest rates are
    percentages, while a rental/hire/room rate is a price level.
    """
    name = re.sub(r"[^a-z0-9]+", " ", str(column or "").lower()).strip()
    tokens = set(name.split())
    return "rate" in tokens and bool(tokens & {
        "rental", "hire", "room", "daily", "hourly", "weekly",
        "monthly", "nightly", "lease", "freight", "shipping"})


def is_row_index_column(df: pd.DataFrame, column: str) -> bool:
    """Sequential 0/1..N row-number column, whatever it is called.

    Only when the name also looks like a row label (index/sr/serial/
    row/unnamed/#): a genuine sequential measure (day number, call
    count climbing by 1) must not be swallowed by shape alone.
    """
    if column not in df.columns:
        return False
    if is_id_like(column):
        return True
    name = re.sub(r"[^a-z0-9#]+", " ", str(column).lower()).strip()
    if not any(w in name for w in ("index", "serial", "row", "#")):
        return False
    vals = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(vals) < 3 or len(vals) != len(df):
        return False
    diffs = vals.diff().dropna()
    return bool((diffs == 1).all() and vals.iloc[0] in (0, 1))


def is_cleaning_flag(column: str) -> bool:
    """Columns created by cleaning choices, not business measures.

    Flagging duplicates/outliers/missing must never create a KPI,
    chart, filter, forecast measure or Q&A breakdown.
    """
    name = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
    return (name in {"is_exact_duplicate", "is_outlier_any"}
            or name.startswith(("is_outlier_", "is_missing_",
                                "was_missing_"))
            or name.endswith(("_was_missing", "_missing_flag",
                              "_outlier_flag", "_duplicate_flag")))


def is_binary_measure(df: pd.DataFrame, column: str | None) -> bool:
    if not column or column not in df.columns:
        return False
    vals = set(pd.to_numeric(df[column], errors="coerce").dropna().unique())
    return bool(vals) and vals <= {0, 1, 0.0, 1.0}


def _norm_name(column) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(column).lower()).strip()


def _tokens(column) -> set:
    return set(_norm_name(column).split())


def is_geo_column(column: str, series: pd.Series | None = None) -> bool:
    """Latitude/longitude are coordinates, never summed measures."""
    name = _norm_name(column)
    if name in {"lat", "latitude", "lng", "lon", "long", "longitude"}:
        return True
    if name.endswith((" latitude", " longitude")):
        return True
    return False


# ------------------------------------------------------------- durations
# Call-center / ops files store durations as clock strings
# ("00:05:32"), Excel time cells (datetime on 1899-12-30/1900-01-01)
# or timedeltas. pd.to_datetime happily parses "00:05:32" as TODAY
# at 00:05, so duration columns became fake date columns: trend by
# duration-date, no duration KPI, Q&A refused "no duration measure".
_DURATION_PHRASES = (
    "duration", "handle time", "handling time", "talk time",
    "wait time", "waiting time", "hold time", "response time",
    "resolution time", "time taken", "elapsed", "turnaround",
    "average handle", "avg handle", "aht", "tat",
    # Average speed of answer is elapsed queue time, not a clock
    # time-of-day: "Answer Speed (AVG)" 00:01:32 must never become
    # a calendar date or vanish as a category.
    "answer speed", "speed of answer", "average speed of answer",
    "avg speed of answer", "queue time", "waiting duration",
    "talk duration", "call duration")
_TIME_ONLY_RE = re.compile(
    r"^\d{1,3}:\d{2}(:\d{2})?(\.\d+)?\s*(am|pm)?$", re.I)


def _duration_name(column) -> bool:
    name = f" {_norm_name(column)} "
    if any(h in name for h in (" start", " end", " timestamp",
                               " date", "created", "updated")):
        return False
    return any(p in name for p in _DURATION_PHRASES)


def _sample_values(series: pd.Series, cap: int = 2000) -> pd.Series:
    """Evenly spaced sample for detection shares on huge columns.

    Detection thresholds (>=0.8) do not need a regex over 1M rows;
    small data is returned untouched so behaviour is identical there.
    """
    values = series.dropna()
    if len(values) > cap:
        step = max(1, len(values) // cap)
        values = values.iloc[::step].head(cap)
    return values


def _time_only_share(series: pd.Series) -> float:
    values = _sample_values(series)
    if not len(values):
        return 0.0
    if pd.api.types.is_timedelta64_dtype(series):
        return 1.0
    text = values.astype(str).str.strip()
    return float(text.str.match(_TIME_ONLY_RE).mean())


def is_duration_column(df: pd.DataFrame, column: str) -> bool:
    """Duration measure (minutes after clean()), never a date.

    Strong name (Call Duration / Avg Handle Time / Response Time)
    plus time-like, timedelta, Excel-epoch-datetime or numeric
    values. A bare time-of-day column ("Call Time" 09:15) is NOT
    claimed: that is a start time, not a duration.
    """
    if column not in df.columns or not _duration_name(column):
        return False
    series = df[column]
    if pd.api.types.is_numeric_dtype(series):
        return True
    if pd.api.types.is_timedelta64_dtype(series):
        return True
    if pd.api.types.is_datetime64_any_dtype(series):
        dates = pd.to_datetime(series, errors="coerce").dropna()
        if not len(dates):
            return False
        # Excel time cells land on the 1899/1900 epoch (or one single
        # day); real timestamps spread over the file's actual dates.
        return bool(dates.dt.year.max() <= 1901
                    or dates.dt.normalize().nunique() == 1)
    return _time_only_share(series) >= 0.8


def _duration_value_minutes(value) -> float:
    if value is None:
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() / 60.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)  # already numeric: unit is the column's own
    text = str(value).strip().lower()
    if not text or text in JUNK_CATEGORY_VALUES:
        return float("nan")
    m = re.match(r"^(-)?(\d{1,3}):(\d{2})(?::(\d{2}(?:\.\d+)?))?$", text)
    if m:  # HH:MM:SS, or MM:SS when only two parts (duration context)
        sign = -1 if m.group(1) else 1
        a, b, c = int(m.group(2)), int(m.group(3)), m.group(4)
        if c is not None:
            return sign * (a * 60 + b + float(c) / 60.0)
        return sign * (a + b / 60.0)
    total, matched = 0.0, False
    for amount, unit in re.findall(
            r"([\d.]+)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes|"
            r"s|sec|secs|second|seconds)\b", text):
        matched = True
        factor = (60.0 if unit.startswith("h") else
                  1.0 if unit.startswith("m") else 1 / 60.0)
        total += float(amount) * factor
    if matched:
        return total
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return float("nan")


def parse_duration_minutes(series: pd.Series) -> pd.Series:
    """Duration column -> float minutes (NaN where unparseable)."""
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds() / 60.0
    if pd.api.types.is_datetime64_any_dtype(series):
        dates = pd.to_datetime(series, errors="coerce")
        base = dates.dt.normalize().min()
        return (dates - base).dt.total_seconds() / 60.0
    return series.apply(_duration_value_minutes).astype(float)


_TEXT_HINTS = {"review", "comment", "comments", "feedback", "description",
               "notes", "note", "text", "message", "remark", "remarks",
               "address", "summary", "caption", "tweet", "post"}


def is_text_column(df: pd.DataFrame, column: str) -> bool:
    """Free-text columns: analyse keywords/sentiment, never chart raw.

    A review/comment column charted as a category gives one bar per
    sentence. Detection: text-y name, or long multi-word values.
    Short labels (product names, cities) stay categories.
    """
    if column not in df.columns or pd.api.types.is_numeric_dtype(df[column]):
        return False
    values = _sample_values(df[column], cap=5000).astype(str)
    values = values[values.str.strip() != ""]
    if values.empty:
        return False
    sample = values.head(500)
    avg_words = float(sample.str.split().str.len().mean())
    avg_len = float(sample.str.len().mean())
    name_tokens = _tokens(column)
    if name_tokens & _TEXT_HINTS and (avg_words >= 1.5 or avg_len >= 12
                                      or values.nunique() > 20):
        return True
    return avg_words >= 4 and avg_len >= 25


_CUMULATIVE_TOKENS = {"cumulative", "running", "balance", "inventory"}
_LEVEL_TOKENS_ALL = {
    "price", "open", "high", "low", "close", "temperature", "temp",
    "humidity", "pressure", "aqi", "wind", "reading", "battery",
    "rating", "satisfaction", "score", "age", "index", "marks",
    "experience", "duration", "stay", "weight", "height", "salary", "wage",
    "attendance", "rainfall", "precipitation", "ease", "nps",
    "latitude", "longitude", "lat", "lng", "lon",
    # Call-center / ops levels: averaged (weighted by call volume
    # when aggregated), never summed across agent-days.
    "aht", "handle", "handling", "talk", "wait", "waiting", "hold",
    "elapsed", "turnaround", "csat", "fcr", "occupancy", "abandon",
    "response", "resolution", "speed",
    "gpa", "cgpa", "tenure", "demand", "load", "voltage", "frequency",
    "dew", "visibility", "cloud", "beta", "apr", "yield", "distance",
    "delay", "reorder", "population",
}
_RATE_TOKENS = {"percent", "percentage", "pct", "rate", "ratio", "margin", "discount",
                "positivity", "share", "proportion", "utilization",
                "efficiency", "retention", "conversion", "attrition"}


def measure_kind(df: pd.DataFrame, column: str | None) -> str:
    """How a numeric column may honestly be aggregated.

    flow       new_cases, sales, volume     -> sum
    level      temperature, close, rating   -> average (close: latest)
    cumulative total_cases, balance         -> latest value, never sum
    rate       percent / ratio / margin     -> average
    binary     0/1 flag                     -> average = rate %
    geo        latitude/longitude           -> never a measure
    Summing cumulative COVID cases or stock prices was the classic
    failure on non-sales datasets; this is the guard against it.
    """
    if not column or column not in df.columns:
        return "flow"
    if is_id_like(column) or is_row_index_column(df, column):
        return "id"
    if is_geo_column(column):
        return "geo"
    name = _norm_name(column)
    tokens = set(name.split())
    # Snapshot/stock measures: value AT a date per entity. Summing
    # across dates double-counts the same people/beds/users in every
    # domain (headcount, occupied beds, backlog, enrolled students).
    if tokens & {"headcount", "subscribers", "followers", "backlog",
                 "outstanding", "enrolled"} or name in {
            "active users", "total users", "patient count", "bed count",
            "available beds", "occupied beds", "pending cases",
            "open cases", "student count", "stock level",
            "closing stock", "opening stock", "current stock",
            "inventory level", "market cap", "market capitalization",
            "employee count", "population"}:
        return "cumulative"
    # Per-unit / average-named measures are levels, never summed.
    if tokens & {"avg", "average"} or " per " in f" {name} " or \
            name.startswith(("unit price", "unit cost")) or \
            "reorder point" in name:
        return "level"
    if tokens & _CUMULATIVE_TOKENS:
        return "cumulative"
    if name.startswith("total ") and tokens & {
            "cases", "deaths", "recovered", "tests", "infections",
            "patients", "population"}:
        return "cumulative"
    if name in {"close", "adj close", "closing price", "last price"}:
        return "level"
    if is_money_rate_column(column):
        return "level"  # rental_rate is a price, averaged not %
    # Count columns are flows even when the outcome word is also an
    # ops level ("Abandoned Calls" is a count to total, while
    # "Abandonment Rate" below is a rate to average).
    if tokens & {"calls", "tickets", "orders", "requests", "leads",
                 "sessions", "visits"} and not tokens & {
            "avg", "average", "rate", "percent", "pct", "duration",
            "time", "speed", "level", "score"}:
        return "flow"
    if ("service level" in name or tokens & {
            "sla", "fcr", "occupancy", "abandonment"}
            or tokens & _RATE_TOKENS or "%" in str(column)):
        return "rate"
    if tokens & _LEVEL_TOKENS_ALL:
        return "level"
    # Binary shape alone does not make a flow count a flag:
    # sales/quantity/admissions of 0/1 are counts to total. Only
    # flag-like names (is_*, *_flag, passed/converted/churned) or
    # rate-like names become binary rates.
    if is_binary_measure(df, column):
        if tokens & {"sales", "quantity", "qty", "units", "admissions",
                     "tickets", "orders", "calls", "generated",
                     "revenue", "amount", "count", "visits", "sessions"}:
            return "flow"
        return "binary"
    # Likert-style small integer scales (satisfaction 1-5, NPS 0-10)
    vals = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(vals) and tokens & {"satisfaction", "ease", "rating", "nps",
                               "likert", "sentiment"}:
        return "level"
    return "flow"


def default_aggregation(df: pd.DataFrame, column: str | None) -> str:
    """sum | mean | last | max | min for this column."""
    kind = measure_kind(df, column)
    name = _norm_name(column or "")
    if kind == "id":
        return "count"
    if kind == "cumulative":
        return "last"
    if kind in ("rate", "binary"):
        return "mean"
    if kind == "level":
        if name in {"close", "adj close", "closing price", "last price",
                    "balance"}:
            return "last"
        if name == "high":
            return "max"
        if name == "low":
            return "min"
        return "mean"
    return "sum"


def latest_value(df: pd.DataFrame, column: str,
                 entity: str | None = None) -> float | None:
    """Latest cumulative/balance value; summed across entities.

    COVID total_cases is cumulative PER STATE: the honest headline is
    each state's latest value added together, not every daily row
    summed (which counted the same cases hundreds of times).
    """
    if column not in df.columns:
        return None
    work = df.copy()
    prof_dates = [c for c in work.columns if _looks_like_date(work[c], c)]
    if prof_dates:
        work[prof_dates[0]] = pd.to_datetime(work[prof_dates[0]],
                                             errors="coerce")
        work = work.sort_values(prof_dates[0])
    vals = pd.to_numeric(work[column], errors="coerce")
    if entity is None:
        entity = _entity_col(work, profile(work))
    if entity and entity in work.columns and work[entity].nunique() > 1:
        latest = vals.groupby(work[entity]).last().dropna()
        if not len(latest):
            return None
        # Cumulative/balance add across entities; prices/levels average.
        if measure_kind(df, column) == "cumulative" or \
                "balance" in _norm_name(column):
            return float(latest.sum())
        return float(latest.mean())
    vals = vals.dropna()
    return float(vals.iloc[-1]) if len(vals) else None


# ------------------------------------------------------- weighted means
# Aggregated ops rows (one row per agent-day) carry an average/rate
# plus the volume behind it. A simple mean of Avg Handle Time over
# agent-days lets a 10-call day outweigh a 100-call day: AHT 5 min on
# 100 calls + 10 min on 10 calls is 5.45 min, not 7.5. Same for
# CSAT %/SLA %/FCR %/abandon %. Weight by the matching denominator.
_OFFERED_HINTS = ("incoming calls", "calls incoming", "offered calls",
                  "calls offered", "total calls", "call volume",
                  "calls received", "received calls")
_ANSWERED_HINTS = ("answered calls", "calls answered", "handled calls",
                   "calls handled", "total calls", "call volume")
_WEIGHT_HINTS = (
    # Denominator semantics matter: answer/abandonment/service-level
    # rates are shares of offered/incoming calls, while talk/handle
    # averages only exist for answered/handled calls. Weighting
    # Answer Rate by Answered Calls overstates it.
    (("answer rate", "abandonment", "abandon rate", "service level",
      "sla"), _OFFERED_HINTS + _ANSWERED_HINTS),
    (("waiting", "wait time", "queue"), _OFFERED_HINTS + _ANSWERED_HINTS),
    (("answer speed", "speed of answer", "talk", "handle", "aht",
      "fcr"), _ANSWERED_HINTS + _OFFERED_HINTS),
    (("csat", "satisfaction"), ("survey responses", "responses",
     "respondents") + _ANSWERED_HINTS),
    (("abandon",), _OFFERED_HINTS + _ANSWERED_HINTS),
    ((), _ANSWERED_HINTS + _OFFERED_HINTS + (
        "calls", "tickets handled", "tickets", "responses",
        "respondents", "volume", "quantity", "qty", "units",
        "orders", "count")),
)


def weight_column_for(df: pd.DataFrame,
                      measure: str | None) -> str | None:
    """Denominator column to weight an average/rate by, or None.

    Only level/rate/binary measures are weighted (flows are summed),
    the weight must be a real count column, and the rows must look
    aggregated (weights above 1) — row-level call data with no
    volume column keeps the honest simple mean.
    """
    if not measure or measure not in df.columns:
        return None
    if measure_kind(df, measure) not in ("level", "rate", "binary"):
        return None
    if "discount" in _norm_name(measure):
        return None  # weighted_discount() owns that denominator
    # Only ops/rate averages have a volume denominator. A temperature
    # must not become "weighted by units generated" just because a
    # units column exists; salary/marks/age/price stay plain means.
    _mtokens = set(_norm_name(measure).split())
    if not (_mtokens & {"aht", "handle", "handling", "talk", "wait",
                        "waiting", "queue", "response", "resolution",
                        "duration", "csat", "satisfaction", "sla",
                        "fcr", "occupancy", "abandonment", "abandon",
                        "conversion", "accuracy", "attendance",
                        "attrition", "churn", "rating"}
            or "service level" in _norm_name(measure)
            or "answer speed" in _norm_name(measure)
            or "answer rate" in _norm_name(measure)):
        return None
    prof = profile(df)
    mname = _norm_name(measure)
    hints: tuple = _WEIGHT_HINTS[-1][1]
    for keys, options in _WEIGHT_HINTS:
        if keys and any(key in mname for key in keys):
            hints = options
            break
    for hint in hints:
        for col in prof.numeric_cols:
            if col == measure or measure_kind(df, col) != "flow":
                continue
            if hint in _norm_name(col):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(vals) and float(vals.sum()) > len(df) \
                        and float(vals.max()) > 1:
                    return col
    return None


def weighted_mean(df: pd.DataFrame, measure: str | None,
                  group_by: str | None = None):
    """(value_or_series, weight_column_or_None) for an average.

    Weighted by call/ticket/response volume when the file carries
    it; otherwise the plain mean and weight None, so callers label
    honestly which one they are showing.
    """
    if not measure or measure not in df.columns:
        return (pd.Series(dtype=float), None) if group_by else (None, None)
    values = pd.to_numeric(df[measure], errors="coerce")
    weight = weight_column_for(df, measure)
    if weight:
        weights = pd.to_numeric(df[weight], errors="coerce")
        work = pd.DataFrame({"v": values, "w": weights})
        if group_by:
            work["g"] = df[group_by]
            work = work.dropna(subset=["g", "v", "w"])
            work = work[work["w"] > 0]
            grouped = work.groupby("g").apply(
                lambda x: float((x["v"] * x["w"]).sum() / x["w"].sum()),
                include_groups=False).dropna()
            grouped.index.name = group_by
            return grouped, weight
        work = work.dropna()
        work = work[work["w"] > 0]
        if len(work) and float(work["w"].sum()):
            return (float((work["v"] * work["w"]).sum()
                          / work["w"].sum()), weight)
    if group_by:
        series = (pd.DataFrame({"g": df[group_by], "v": values})
                  .dropna(subset=["g"]).groupby("g")["v"].mean()
                  .dropna())
        series.index.name = group_by
        return series, None
    vals = values.dropna()
    return (float(vals.mean()) if len(vals) else None), None


def is_percent_measure(df: pd.DataFrame, column: str | None) -> bool:
    """Rate/service-level/CSAT-% style measure shown with a % sign."""
    if not column or column not in df.columns:
        return False
    name = _norm_name(column)
    if is_money_rate_column(column):
        return False
    return ("%" in str(column) or measure_kind(df, column) == "rate"
            or "service level" in name
            or bool(set(name.split()) & {"sla", "fcr", "occupancy",
                                         "abandonment"}))


def percent_scale(df: pd.DataFrame, column: str | None) -> float:
    """100 for a 0-1 stored rate, 1 for percent points / non-rates."""
    if not is_percent_measure(df, column):
        return 1.0
    vals = pd.to_numeric(df[column], errors="coerce").dropna()
    return 100.0 if len(vals) and float(vals.abs().max()) <= 1 else 1.0


def _find_ops_col(df, phrases, exclude=()):
    prof = profile(df)
    for phrase in phrases:
        for col in prof.numeric_cols:
            if col in exclude:
                continue
            if phrase in _norm_name(col):
                return col
    return None


def call_center_metrics(df: pd.DataFrame) -> dict:
    """Structural call-center aggregate metrics, or {} if not that shape.

    Detected from count columns (incoming/offered, answered/handled,
    abandoned), not one exact file. Rates are derived from counts so
    they reconcile; service level is weighted by incoming/offered
    calls, answer-speed/talk by answered calls, waiting by incoming
    calls (abandoned callers waited too). Denominators are returned
    so every surface can state them instead of hiding the choice.
    """
    incoming = _find_ops_col(df, ("incoming calls", "calls incoming",
                                  "offered calls", "calls offered",
                                  "calls received", "received calls",
                                  "total calls"))
    answered = _find_ops_col(df, ("answered calls", "calls answered",
                                  "handled calls", "calls handled"),
                             exclude=(incoming,))
    abandoned = _find_ops_col(df, ("abandoned calls", "calls abandoned",
                                   "abandon calls"),
                              exclude=(incoming, answered))
    if sum(c is not None for c in (incoming, answered, abandoned)) < 2:
        return {}
    def total(col):
        return (float(pd.to_numeric(df[col], errors="coerce").sum())
                if col else None)
    inc, ans, ab = total(incoming), total(answered), total(abandoned)
    if inc is None and ans is not None and ab is not None:
        inc = ans + ab
    if ans is None and inc is not None and ab is not None:
        ans = inc - ab
    if ab is None and inc is not None and ans is not None:
        ab = inc - ans
    out = {"ok": True, "incoming_col": incoming,
           "answered_col": answered, "abandoned_col": abandoned,
           "incoming": inc, "answered": ans, "abandoned": ab,
           "answer_rate_pct": (ans / inc * 100 if inc and ans is not None
                               else None),
           "abandonment_rate_pct": (ab / inc * 100
                                    if inc and ab is not None else None),
           "reconciliation_diff": (inc - ans - ab
                                   if None not in (inc, ans, ab) else None)}
    if incoming and answered and abandoned:
        lhs = pd.to_numeric(df[incoming], errors="coerce")
        rhs = (pd.to_numeric(df[answered], errors="coerce")
               + pd.to_numeric(df[abandoned], errors="coerce"))
        out["reconciliation_rows"] = int(
            ((lhs - rhs).abs() > 0.5).sum())
    else:
        out["reconciliation_rows"] = 0
    service = _find_ops_col(df, ("service level", "sla"))
    if service:
        value, weight = weighted_mean(df, service)
        out.update({"service_level_col": service,
                    "service_level_pct": (value * percent_scale(df, service)
                                          if value is not None else None),
                    "service_level_weight": weight})
    for key, phrases in (
            ("answer_speed", ("answer speed", "speed of answer")),
            ("talk_duration", ("talk duration", "talk time")),
            ("waiting_time", ("waiting time", "wait time", "queue time")),
            ("handle_time", ("handle time", "handling time", "aht"))):
        col = _find_ops_col(df, phrases)
        if col:
            value, weight = weighted_mean(df, col)
            out[key + "_col"] = col
            out[key] = value
            out[key + "_weight"] = weight
    return out


_CURRENCY_CODES = {"inr": "INR", "rs": "INR", "rupee": "INR",
                   "rupees": "INR", "usd": "USD", "dollar": "USD",
                   "dollars": "USD", "eur": "EUR", "euro": "EUR",
                   "gbp": "GBP", "aed": "AED", "sgd": "SGD"}
_CURRENCY_SYMBOLS = {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP"}


def currency_info(df: pd.DataFrame) -> dict:
    """Detect stated currency; never infer it from Indian formatting."""
    found = []
    for col in df.columns:
        for symbol, code in _CURRENCY_SYMBOLS.items():
            if symbol in str(col):
                found.append(code)
        tokens = re.split(r"[^a-z]+", str(col).lower())
        for token in tokens:
            if token in _CURRENCY_CODES:
                found.append(_CURRENCY_CODES[token])
        if "currency" in str(col).lower():
            for value in df[col].dropna().astype(str).unique()[:20]:
                code = _CURRENCY_CODES.get(
                    value.strip().lower().strip("."))
                if code:
                    found.append(code)
                for symbol, code in _CURRENCY_SYMBOLS.items():
                    if symbol in value:
                        found.append(code)
    # Symbols in a small sample of text cells (e.g. "₹1,200").
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        for value in df[col].dropna().astype(str).head(50):
            for symbol, code in _CURRENCY_SYMBOLS.items():
                if value.strip().startswith(symbol):
                    found.append(code)
    codes = sorted(set(found))
    return {"codes": codes, "code": codes[0] if len(codes) == 1 else None,
            "label": codes[0] if len(codes) == 1 else
            ("mixed currencies: " + ", ".join(codes) if codes
             else "source units (currency not stated)")}


def currency_symbol(df: pd.DataFrame) -> str:
    """₹/$/€/£ only when the file states that single currency.

    Stated means a currency column/value, a symbol/code in a header,
    or symbols on the amount cells themselves. Never assumed from
    Indian number formatting, region names or sample-like values;
    mixed currencies get no single symbol.
    """
    code = currency_info(df).get("code") or ""
    return {v: k for k, v in _CURRENCY_SYMBOLS.items()}.get(code, "")


def period_coverage(df: pd.DataFrame,
                    date_col: str | None = None) -> dict:
    """Are the first/last calendar months only partly covered?

    A latest month ending on the 20th compared with a full previous
    month fakes a volume drop, so every period comparison must label
    it. Monthly-stamped data (every date is a month start/end) is a
    period series, not partial daily coverage, and is not flagged.
    """
    prof = profile(df)
    date_col = date_col or (prof.date_cols[0] if prof.date_cols else None)
    empty = {"date_col": date_col, "first": None, "last": None,
             "partial_periods": [], "note": ""}
    if not date_col or date_col not in df.columns:
        return empty
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if dates.empty:
        return empty
    dates = dates.dt.normalize()
    if (dates.dt.day == 1).all() or \
            (dates.dt.day == dates.dt.days_in_month).all():
        return empty
    lo, hi = dates.min(), dates.max()

    def _info(ts, is_first):
        period = pd.Period(ts, freq="M")
        days = period.days_in_month
        # Materiality: missing 1 day of 31 (first order on the 2nd)
        # is not a partial-period problem; missing >5% of the month
        # is. Dec to the 23rd (74%) labels, Jan from the 2nd does not.
        if is_first:
            covered = days - ts.day + 1
            partial = covered / days < 0.95
            note = (f"{period} is a partial month in the data "
                    f"(from {ts:%d %b %Y}, {covered} of {days} days)"
                    if partial else "")
        else:
            covered = ts.day
            partial = covered / days < 0.95
            note = (f"{period} is a partial month in the data "
                    f"(to {ts:%d %b %Y}, {covered} of {days} days)"
                    if partial else "")
        return {"period": str(period), "partial": bool(partial),
                "days_covered": int(covered), "days_in_month": int(days),
                "date": str(ts.date()), "note": note}

    first, last = _info(lo, True), _info(hi, False)
    if first["period"] == last["period"]:
        # One month only: coverage is the actual span inside it.
        covered = int((hi - lo).days) + 1
        partial = covered / first["days_in_month"] < 0.95
        note = (f"{first['period']} is a partial month in the data "
                f"({lo:%d %b %Y} to {hi:%d %b %Y}, {covered} of "
                f"{first['days_in_month']} days)" if partial else "")
        first = last = {**last, "partial": bool(partial),
                        "days_covered": covered, "note": note}
    partials = [p["period"] for p in (first, last) if p["partial"]]
    notes = [p["note"] for p in (first, last) if p["note"]]
    return {"date_col": date_col, "first": first, "last": last,
            "partial_periods": list(dict.fromkeys(partials)),
            "note": "; ".join(dict.fromkeys(notes))}


_UNIT_SUFFIXES = (
    (("temperature c", "temp c", "celsius"), "°C"),
    (("temperature f", "temp f", "fahrenheit"), "°F"),
    (("wind speed kmh", "speed kmh", "kmh"), "km/h"),
    (("wind speed mph", "speed mph", "mph"), "mph"),
    (("pressure hpa", "hpa"), "hPa"),
    (("rainfall mm", "precipitation mm", "mm"), "mm"),
    (("consumption kwh", "energy kwh", "kwh"), "kWh"),
    (("humidity pct", "humidity percent"), "%"),
)


def measure_unit(column: str | None) -> str:
    """Unit stated in the column name itself, or '' — never invented.

    temperature_c -> °C, rainfall_mm -> mm, wind_speed_kmh -> km/h,
    humidity_pct -> %. A bare `temperature` column states no unit, so
    none is claimed (it could be °F).
    """
    if not column:
        return ""
    name = _norm_name(column)
    for suffixes, unit in _UNIT_SUFFIXES:
        if any(name == s or name.endswith(" " + s) for s in suffixes):
            return unit
    if " pct " in f" {name} " or " percent " in f" {name} " \
            or "%" in str(column):
        return "%"
    return ""


def pretty_label(column: str | None) -> str:
    """Stakeholder-facing label: 'Sales (derived)' -> 'Sales*'.

    The asterisk is explained once on the dashboard/report; repeating
    '(derived)' in every KPI, chart title and answer is clutter.
    Units stated in the column name are shown properly:
    temperature_c -> 'Temperature (°C)', rainfall_mm -> 'Rainfall (mm)',
    nps_score -> 'NPS Score (0–10)'.
    """
    if not column:
        return "Rows"
    raw = str(column)
    unit = measure_unit(raw)
    label = raw.replace("_", " ").strip()
    derived = "(derived)" in label.lower()
    label = re.sub(r"\s*\(derived\)\s*", "", label, flags=re.I).strip()
    if unit:
        # Drop the raw unit token(s) the pretty unit replaces.
        label = re.sub(
            r"\s+(?:c|f|celsius|fahrenheit|kmh|mph|hpa|mm|kwh|pct|"
            r"percent|%)\s*$", "", label, flags=re.I).strip()
        label = re.sub(r"\s+(?:pct|percent)\s+", " ", label,
                       flags=re.I).strip()
    if label.islower():
        label = label.title()
    for _acro in ("NPS", "AQI", "RCA", "SLA", "CSAT", "KPI", "CRM", "FCR", "AHT", "OHLCV"):
        label = re.sub(rf"\b{_acro.title()}\b", _acro, label)
    label = re.sub(r"\bIot\b", "IoT", label)
    if _norm_name(raw) in ("nps score", "nps"):
        label = "NPS Score (0–10)" if "score" in _norm_name(raw) else "NPS"
    elif unit and f"({unit})" not in label:
        label = f"{label} ({unit})"
    return label + ("*" if derived else "")


def plural_label(column: str | None) -> str:
    """'City' -> 'Cities', 'Symbol' -> 'Symbols' (subtitle grammar)."""
    label = pretty_label(column)
    if label.endswith("y") and len(label) > 1 \
            and label[-2].lower() not in "aeiou":
        return label[:-1] + "ies"
    if label.endswith(("s", "x", "ch", "sh")):
        return label + "es"
    return label + "s"


def format_number(value, decimals: int | None = None) -> str:
    """Indian digit grouping (1,10,79,328) used consistently everywhere."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "—"
    if number in (float("inf"), float("-inf")):
        return "∞" if number > 0 else "-∞"
    if decimals is None:
        decimals = 0 if abs(number) >= 100 or number == int(number) else 2
    text = f"{number:,.{decimals}f}"
    # Convert western grouping to Indian grouping.
    sign = "-" if text.startswith("-") else ""
    body = text.lstrip("-")
    if "." in body:
        whole, frac = body.split(".", 1)
    else:
        whole, frac = body, ""
    whole = whole.replace(",", "")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return sign + whole + ("." + frac if frac else "")


def format_percent(value, decimals: int = 1) -> str:
    return f"{float(value):,.{decimals}f}%"


def format_compact(value) -> str:
    """Short Indian KPI value (1.11 Cr / 10.40 L) to avoid truncation.

    Exact Indian-grouped values remain available in definitions/help;
    compact cards are a display choice, not a different number.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    sign = "-" if number < 0 else ""
    a = abs(number)
    if a >= 1e7:
        return f"{sign}{a / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{sign}{a / 1e5:.2f} L"
    return format_number(number)


def load_table(source, filename: str = "") -> pd.DataFrame:
    """Load CSV or Excel from a path, bytes, or file-like object."""
    name = (filename or (str(source) if isinstance(source, str) else "")).lower()
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(source)
    elif name.endswith(".csv") or name == "":
        try:
            df = pd.read_csv(source, sep=None, engine="python",
                             encoding="utf-8-sig")
        except UnicodeDecodeError:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, sep=None, engine="python",
                             encoding="latin-1")
    else:
        raise ValueError(f"Unsupported file type: {filename}. Use .csv or .xlsx")
    # Clean, de-duplicate column names; drop fully empty columns/rows.
    columns, seen = [], {}
    for col in df.columns:
        label = str(col).strip() or "Unnamed column"
        seen[label] = seen.get(label, 0) + 1
        columns.append(label if seen[label] == 1
                       else f"{label} ({seen[label]})")
    df.columns = columns
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if df.empty or len(df.columns) == 0:
        raise ValueError("That file has no data rows/columns to analyze.")
    return df.reset_index(drop=True)


def _looks_like_date(series: pd.Series, column: str | None = None) -> bool:
    # Durations are not dates: "00:05:32" parses as today 00:05 and
    # Excel time cells as 1899-12-30, which invented a fake date axis.
    if column is not None and _duration_name(column):
        return False
    if column is not None and is_year_column(column):
        return False  # 2006 is a release-year label, not 2006-01-01
    if _time_only_share(series) >= 0.8:
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
        return False
    sample = series.dropna().astype(str).str.strip().head(20)
    if sample.empty:
        return False
    if sample.str.fullmatch(r"(?:19|20)\d{2}").mean() >= 0.8:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.8


@dataclass
class Profile:
    rows: int
    columns: list
    numeric_cols: list          # real measures only (no IDs/postal/year)
    categorical_cols: list      # includes ID labels (groupable, not summed)
    date_cols: list
    missing: dict
    dtypes: dict = field(default_factory=dict)
    id_cols: list = field(default_factory=list)
    flag_cols: list = field(default_factory=list)
    text_cols: list = field(default_factory=list)
    geo_cols: list = field(default_factory=list)
    duration_cols: list = field(default_factory=list)


_PROFILE_CACHE: dict = {}


def dataset_fingerprint(df: pd.DataFrame):
    try:
        numeric = df.select_dtypes(include="number")
        fingerprint = tuple(round(float(numeric[c].sum()), 3)
                            for c in numeric.columns)
        # astype(str).values.tobytes() hashes object POINTERS, so the
        # cache never hit. Hash the actual text content instead.
        sample = "\x1f".join(df.head(50).astype(str).values.ravel()).encode()
        tail = "\x1f".join(df.tail(50).astype(str).values.ravel()).encode()
    except Exception:
        return None
    import hashlib
    digest = hashlib.sha256(sample + tail).hexdigest()[:16]
    return (len(df), tuple(map(str, df.columns)),
            tuple(str(d) for d in df.dtypes), fingerprint, digest)


def profile(df: pd.DataFrame) -> Profile:
    """Classify every column once so later steps share one truth.

    IDs, flags, dates, durations, geo and text are separated from
    real measures before KPIs/charts/Q&A choose anything. Cached per
    dataset fingerprint: dashboard/insights/Q&A/export all ask within
    one rerun, and re-profiling 1M rows each time was the main
    large-data bottleneck.
    """
    key = dataset_fingerprint(df)
    if key is not None and key in _PROFILE_CACHE:
        return _PROFILE_CACHE[key]
    result = _profile_uncached(df)
    if key is not None:
        if len(_PROFILE_CACHE) > 8:
            _PROFILE_CACHE.clear()
        _PROFILE_CACHE[key] = result
    return result


def _profile_uncached(df: pd.DataFrame) -> Profile:
    numeric, categorical, dates, ids, flags = [], [], [], [], []
    text, geo, durations = [], [], []
    for col in df.columns:
        if is_cleaning_flag(col):
            flags.append(col)
        elif is_geo_column(col):
            geo.append(col)
        elif is_id_like(col) or is_row_index_column(df, col):
            ids.append(col)
            categorical.append(col)
        elif is_duration_column(df, col):
            durations.append(col)
            numeric.append(col)
        elif _looks_like_date(df[col], col):
            dates.append(col)
        elif pd.api.types.is_bool_dtype(df[col]):
            categorical.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric.append(col)
        elif is_text_column(df, col):
            text.append(col)
        else:
            categorical.append(col)
    # Event dates drive trends/forecasts; audit timestamps
    # (last_update) must not win merely by column order.
    def _date_rank(col):
        name = _norm_name(col)
        if any(h in name for h in ("last update", "updated", "modified",
                                   "resolved", "closed", "completed")):
            return 2
        if any(h in name for h in ("join", "birth", "signup", "sign up")):
            return 1
        return 0
    dates.sort(key=_date_rank)
    return Profile(
        rows=len(df),
        columns=list(df.columns),
        numeric_cols=numeric,
        categorical_cols=categorical,
        date_cols=dates,
        missing={c: int(df[c].isna().sum()) for c in df.columns},
        dtypes={c: str(df[c].dtype) for c in df.columns},
        id_cols=ids,
        flag_cols=flags,
        text_cols=text,
        geo_cols=geo,
        duration_cols=durations,
    )


def _find_col(columns, hints, exclude=()):
    for hint in hints:
        for col in columns:
            name = col.lower()
            if hint in name and not any(x in name for x in exclude):
                return col
    return None


def derive_sales_profit(out: pd.DataFrame) -> pd.DataFrame:
    """Derive Sales/Profit when the file has price+quantity but no sales.

    Real order files (e.g. Superstore-style orders.csv) often carry only
    List Price, cost price, Quantity and Discount Percent. Without this,
    the agent picked Quantity as the main measure and answered every
    "sales" question with unit counts. Formula (per-unit prices):
        Sales (derived)  = List Price x Quantity x (1 - Discount %/100)
        Profit (derived) = Sales (derived) - cost price x Quantity
    Column names say "(derived)" so nobody mistakes them for raw data.
    """
    prof = profile(out)
    numeric = prof.numeric_cols
    has_sales = _find_col(numeric, ["sales", "revenue", "amount"])
    price = _find_col(numeric, ["list price", "selling price", "sale price",
                                "unit price", "price"], exclude=["cost"])
    qty = _find_col(numeric, ["quantity", "qty", "units"])
    if has_sales or not price or not qty:
        return out
    sales = pd.to_numeric(out[price], errors="coerce") * \
        pd.to_numeric(out[qty], errors="coerce")
    discount = _find_col(numeric, ["discount percent", "discount pct",
                                   "discount %", "discount"])
    if discount:
        disc = pd.to_numeric(out[discount], errors="coerce").fillna(0)
        # Percent stored as 2-5 means 2-5%; stored as 0.02-0.05 is a fraction.
        frac = disc / 100.0 if disc.abs().max() > 1 else disc
        sales = sales * (1 - frac.clip(lower=0, upper=1))
    out["Sales (derived)"] = sales.round(2)
    has_profit = _find_col(numeric, ["profit", "margin"])
    cost = _find_col(numeric, ["cost price", "cost"])
    if not has_profit and cost:
        out["Profit (derived)"] = (
            out["Sales (derived)"]
            - pd.to_numeric(out[cost], errors="coerce")
            * pd.to_numeric(out[qty], errors="coerce")).round(2)
    return out


_WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12, "dozen": 12}
_UNIT_MULTIPLIERS = [
    (r"(?:crore|cr)\b", 1e7), (r"(?:lakh|lac)\b", 1e5),
    (r"(?:billion|bn)\b", 1e9), (r"(?:million|mn)\b", 1e6),
    (r"(?:thousand|k)\b", 1e3),
]
_UNIT_SUFFIX = re.compile(
    r"\s*(?:pcs|pieces|units|unit|qty|kg|g|mg|km|m|cm|mm|litres|liters|"
    r"litre|liter|l|ml|hrs|hours|hour|hr|mins|minutes|minute|min|secs|"
    r"seconds|second|sec|days|day|%|rs\.?|inr|usd|eur|gbp)\s*$", re.I)


def parse_numeric_value(value):
    """Messy real-world number -> float or NaN.

    Handles ₹1,200.50 / $2,500 / (500) accounting negative / 10% /
    3 pcs / 1.2k / 5 lakh / 2 crore / 'two'. Never guesses ranges.
    """
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().replace("−", "-").replace("–", "-")
    if not text or text.lower() in JUNK_CATEGORY_VALUES:
        return float("nan")
    if text.lower() in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[text.lower()])
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    # ₹(500) / $(500): currency outside accounting parentheses.
    m_neg = re.match(r"^(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)\s*\((.+)\)$",
                     text, flags=re.I)
    if m_neg:
        negative, text = True, m_neg.group(1).strip()
    multiplier = 1.0
    lowered = text.lower()
    for pattern, mult in _UNIT_MULTIPLIERS:
        m = re.search(r"([\d.,]+)\s*" + pattern + r"\s*$", lowered)
        if m:
            multiplier = mult
            text = text[:m.start()] + m.group(1)
            break
    text = _UNIT_SUFFIX.sub("", text)
    text = re.sub(r"^(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)\s*", "",
                  text, flags=re.I)
    # European decimal comma: 1200,50 / 1.200,50 (comma decimal with
    # 1-2 trailing digits and no other comma group) vs 1,200 thousands.
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})*,\d{1,2}", text) or \
            re.fullmatch(r"-?\d+,\d{1,2}", text):
        text = text.replace(".", "").replace(",", ".")
    else:
        text = text.replace(",", "")
    text = text.replace(" ", "")
    try:
        number = float(text) * multiplier
    except ValueError:
        return float("nan")
    return -number if negative else number


def _canonical_categories(series: pd.Series) -> pd.Series:
    """Merge 'north' / 'North' / 'NORTH ' into one label.

    Display form = most frequent variant, preferring Title Case on
    ties. Values differing only by case/spacing are the same group
    in every real file; charting them separately splits the truth.
    """
    cleaned = series.apply(
        lambda v: re.sub(r"\s+", " ", v.strip()) if isinstance(v, str)
        else v)
    groups: dict[str, dict[str, int]] = {}
    for v in cleaned.dropna():
        if isinstance(v, str):
            groups.setdefault(v.casefold(), {})
            groups[v.casefold()][v] = groups[v.casefold()].get(v, 0) + 1
    mapping = {}
    for key, variants in groups.items():
        if len(variants) == 1:
            mapping[key] = next(iter(variants))
            continue
        def score(item):
            label, count = item
            title = 1 if label == label.title() else 0
            return (count, title)
        mapping[key] = max(variants.items(), key=score)[0]
    return cleaned.apply(
        lambda v: mapping.get(v.casefold(), v) if isinstance(v, str) else v)


def parse_dates(series: pd.Series) -> pd.Series:
    """ISO dates stay ISO; ambiguous slash dates are day-first.

    pd.to_datetime(dayfirst=True, format="mixed") swaps 2024-01-05 to
    2024-05-01 — a silent month corruption. Parse ISO-looking values
    strictly first, the rest day-first (Indian files)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")
    text = series.astype(str).str.strip()
    iso = text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso.any():
        out.loc[iso] = pd.to_datetime(
            text[iso].str.replace("/", "-", regex=False),
            errors="coerce", format="mixed")
    rest = ~iso & series.notna()
    if rest.any():
        out.loc[rest] = pd.to_datetime(text[rest], errors="coerce",
                                       format="mixed", dayfirst=True)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, coerce numeric strings, derive Sales/Profit, drop empty rows.

    Messy-file handling: trimmed/deduped headers, day-first ambiguous
    dates (31/12/2024 proves the file is DD/MM), currency/comma/unit
    numbers, case-variant categories merged, emails lower-cased,
    sentinel missing labels -> missing, mixed percent scales fixed
    (10% and 0.15 in one column both become percent points).
    """
    out = df.dropna(how="all").copy()
    columns, seen = [], {}
    for col in out.columns:
        label = re.sub(r"\s+", " ", str(col).strip()) or "Unnamed column"
        seen[label] = seen.get(label, 0) + 1
        columns.append(label if seen[label] == 1
                       else f"{label} ({seen[label]})")
    out.columns = columns
    # Durations first: clock strings / Excel time cells / timedeltas
    # become numeric minutes (or the unit the header states) before
    # profiling, so they can never be parsed as calendar dates.
    _renames = {}
    for col in list(out.columns):
        if not is_duration_column(out, col) or \
                pd.api.types.is_numeric_dtype(out[col]):
            continue
        minutes = parse_duration_minutes(out[col])
        name = _norm_name(col)
        if any(w in name for w in ("second", "seconds", " sec", " secs")) \
                or name.endswith((" sec", " secs")):
            out[col] = (minutes * 60).round(2)
        elif any(w in name for w in ("hour", "hours", " hr", " hrs")):
            out[col] = (minutes / 60).round(4)
        elif any(w in name for w in ("minute", "minutes", " min", " mins")):
            out[col] = minutes.round(2)
        elif (any(w in name for w in ("response", "wait", "waiting"))
              and minutes.dropna().median() < 1) or \
                (any(w in name for w in ("answer speed",
                                         "speed of answer"))
                 and minutes.dropna().median() < 2):
            # Sub-minute response/wait reads better in seconds.
            out[col] = (minutes * 60).round(1)
            _renames[col] = f"{col} (seconds)"
        else:
            out[col] = minutes.round(2)
            _renames[col] = f"{col} (minutes)"
    if _renames:
        out = out.rename(columns=_renames)
    # Currency stated on the amount cells ("₹1,200") must survive the
    # numeric conversion below, or KPIs lose the ₹ the file stated.
    _stated_currency = currency_info(out).get("code")
    prof = profile(out)
    for col in prof.date_cols:
        out[col] = parse_dates(out[col])
    def _map_uniques(series, fn):
        """Apply fn once per distinct value, then map (huge-data fast
        path: categories repeat, so 1M rows cost ~#categories calls).
        Unhashable values fall back to the plain per-cell apply."""
        try:
            mapping = {v: fn(v) for v in series.dropna().unique()}
        except TypeError:
            return series.apply(fn)
        return series.map(mapping).where(series.notna(), series)

    for col in prof.categorical_cols + prof.text_cols:
        if "email" in col.lower():
            out[col] = _map_uniques(
                out[col],
                lambda v: v.strip().lower() if isinstance(v, str) else v)
            continue
        if col in prof.id_cols:
            continue
        out[col] = _map_uniques(
            out[col],
            lambda v: None if isinstance(v, str) and
            v.strip().lower() in JUNK_CATEGORY_VALUES else
            v.strip() if isinstance(v, str) else v)
        if col in prof.text_cols:
            continue
        coerced = _map_uniques(out[col], parse_numeric_value)
        non_empty = out[col].notna() & (out[col].astype(str).str.strip() != "")
        # Only convert when almost every non-empty value is numeric;
        # category labels that merely contain digits stay labels.
        if non_empty.any() and coerced[non_empty].notna().mean() >= 0.9:
            vals = coerced.astype(float)
            if ("%" in col or "percent" in col.lower()
                    or "pct" in col.lower()):
                present = vals.dropna()
                if len(present) and present.abs().max() > 1 \
                        and (present.abs() <= 1).any():
                    # "0.5%" is genuinely 0.5 percent points; only a
                    # bare 0.15 (no % sign) is a fraction to rescale.
                    signed = out[col].astype(str).str.contains("%")
                    vals = vals.where(
                        (vals.abs() > 1) | signed, vals * 100)
            out[col] = vals
        else:
            out[col] = _canonical_categories(out[col])
    out = derive_sales_profit(out)
    if _stated_currency and not currency_info(out).get("code"):
        out["currency"] = _stated_currency
    return out


# Category columns a manager cares about first; operational labels like
# Ship Mode / Country should not headline insights or recommendations.
_CATEGORY_PRIORITY = ["category", "region", "segment", "product",
                      "symbol", "ticker", "sensor type", "state",
                      "salesperson", "seller", "department", "course", "plant",
                      "doctor", "channel",
                      "sub category", "subcategory", "state", "city",
                      "team", "type", "status"]


def category_priority(column: str) -> int:
    """Exact-ish priority: 'Category' before 'Sub Category' before Region
    is wrong for a second breakdown, so exact matches score best and
    'sub category' is its own later slot."""
    name = str(column).lower().replace("_", " ").strip()
    for i, hint in enumerate(_CATEGORY_PRIORITY):
        if name == hint:
            return i * 2
    for i, hint in enumerate(_CATEGORY_PRIORITY):
        if hint in name and not (hint == "category" and "sub" in name):
            return i * 2 + 1
    return len(_CATEGORY_PRIORITY) * 2
JUNK_CATEGORY_VALUES = {"unknown", "not available", "n/a", "na", "none",
                        "null", "-", ""}


def primary_category(df: pd.DataFrame, prof: Profile | None = None,
                     max_groups: int = 50) -> str | None:
    """Most meaningful low-cardinality categorical column, or None."""
    prof = prof or profile(df)
    candidates = [c for c in prof.categorical_cols
                  if not (c.lower() == "id" or c.lower().endswith(("_id", " id")))
                  and 1 < df[c].nunique() <= max_groups]
    if not candidates:
        return None
    return sorted(candidates, key=category_priority)[0]


# Preferred KPI measures, in priority order, across domains:
# epidemic daily flow before cumulative, money, stock close,
# weather temperature, survey satisfaction, review rating.
_MEASURE_HINTS = ["new cases", "daily cases", "cases", "sales",
                  "revenue", "turnover", "amount", "profit", "fees",
                  "fee", "close", "generated", "consumption",
                  "temperature",
                  # Money before satisfaction/rating: a hospital file
                  # headlines treatment cost / billing and an HR file
                  # headlines salary, not the 1-5 score beside them.
                  "salary", "payroll", "billing", "cost", "charge",
                  "spend", "expense", "income",
                  "satisfaction", "rating",
                  "footfall", "reading", "aqi",
                  "rainfall", "incoming calls", "offered calls",
                  "calls handled", "calls answered",
                  "total calls", "call volume", "duration",
                  "handle time", "csat", "sla", "quantity", "qty",
                  "units", "volume", "value", "price", "total"]
# Never headline these when anything else exists: cumulative totals
# (summed = double-count), balance, OHLC open/high/low, discount/rate.
_DEPRIORITISE = {"open", "high", "low", "discount", "percent", "pct",
                 "rate", "ratio", "age", "experience"}


def pick_measure(df: pd.DataFrame, prof: Profile | None = None) -> str | None:
    """Choose the headline measure a stakeholder would ask for first.

    Flow measures win over levels/rates; cumulative and geo columns
    are excluded because headlining them invites false totals.
    """
    prof = prof or profile(df)
    if not prof.numeric_cols:
        return None
    candidates = [c for c in prof.numeric_cols
                  if measure_kind(df, c) not in ("cumulative", "geo")]
    pool = candidates or prof.numeric_cols
    for hint in _MEASURE_HINTS:
        for col in pool:
            name = _norm_name(col)
            if hint == "close" and name not in (
                    "close", "adj close", "closing price"):
                continue
            if hint in name and not (
                    _tokens(col) & _DEPRIORITISE
                    and hint not in ("close",)):
                # 'total_cases' must not win via 'cases'/'total'
                if measure_kind(df, col) == "cumulative":
                    continue
                return col
    def _poor(col):
        return (measure_kind(df, col) in ("binary", "rate")
                or bool(_tokens(col) & _DEPRIORITISE))
    good = [c for c in pool if not _poor(c)]
    return (good or pool)[0]


def _discount_fraction(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    return vals / 100.0 if vals.abs().max() > 1 else vals


def weighted_discount(df: pd.DataFrame, group_by: str | None = None):
    """Gross-value-weighted discount %, overall or by group.

    Weighted by List Price x Quantity when available, because a 5%
    discount on a large order matters more than 5% on a small one.
    Falls back to the simple row average only when gross value cannot
    be computed; callers must label that fallback as a simple average.
    Returns (value_or_series, is_weighted).
    """
    prof = profile(df)
    discount = _find_col(prof.numeric_cols, ["discount"])
    if not discount:
        return (pd.Series(dtype=float), False) if group_by else (None, False)
    frac = _discount_fraction(df[discount])
    price = _find_col(prof.numeric_cols,
                      ["list price", "selling price", "sale price",
                       "unit price", "price"], exclude=["cost"])
    qty = _find_col(prof.numeric_cols, ["quantity", "qty", "units"])
    if price and qty:
        gross = (pd.to_numeric(df[price], errors="coerce") *
                 pd.to_numeric(df[qty], errors="coerce"))
        amount = gross * frac
        if group_by:
            work = pd.DataFrame({"g": df[group_by], "amount": amount,
                                 "gross": gross}).dropna(subset=["g"])
            grouped = work.groupby("g").sum(numeric_only=True)
            return (grouped["amount"] / grouped["gross"].replace(0, pd.NA)
                    * 100).dropna(), True
        if gross.sum():
            return float(amount.sum() / gross.sum() * 100), True
    if group_by:
        return (pd.DataFrame({"g": df[group_by], "f": frac})
                .dropna(subset=["g"]).groupby("g")["f"].mean() * 100), False
    return float(frac.mean() * 100), False


def data_definitions(df: pd.DataFrame) -> list[str]:
    """Definitions a stakeholder needs before trusting the dashboard."""
    prof = profile(df)
    measure = pick_measure(df, prof)
    order_id = next((c for c in prof.id_cols if "order" in c.lower()), None)
    lines = []
    if order_id:
        distinct = int(df[order_id].nunique(dropna=True))
        if distinct == len(df):
            lines.append(
                f"Row grain: one row per {order_id} in the supplied file "
                f"({format_number(len(df))} rows = {format_number(distinct)} "
                "distinct IDs); if an order can have multiple lines, "
                "that detail is not present in this file.")
        else:
            lines.append(
                f"Row grain: {format_number(len(df))} rows for "
                f"{format_number(distinct)} distinct {order_id} values "
                "(multiple rows per order); order counts use distinct IDs.")
    else:
        lines.append(f"Row grain: one row per supplied record "
                     f"({format_number(len(df))} records).")
    if any("(derived)" in c for c in df.columns):
        price = _find_col(prof.numeric_cols, ["list price", "price"],
                          exclude=["cost"]) or "price"
        qty = _find_col(prof.numeric_cols, ["quantity", "qty", "units"]) or "quantity"
        cost = _find_col(prof.numeric_cols, ["cost price", "cost"]) or "cost"
        lines.append(
            f"Sales* formula: {price} x {qty} x (1 - discount). "
            f"Profit* formula: Sales* - {cost} x {qty}. "
            "These are derived because the file had no sales/profit column.")
    if measure and any(h in measure.lower() for h in
                       ("sales", "profit", "price", "salary", "amount",
                        "revenue", "cost")):
        currency = currency_info(df)
        if currency["code"]:
            lines.append(f"Currency: {currency['code']} as stated in "
                         "the file; no conversion is applied.")
        elif currency["codes"]:
            lines.append("Currency: mixed currencies in the file ("
                         + ", ".join(currency["codes"])
                         + "); totals combine source units, so split by "
                         "currency before financial decisions.")
        else:
            lines.append(
                "Currency: not stated in the file, so amounts are shown "
                "in source units; Cr/L is only Indian number scale, "
                "not a rupee claim, and no conversion is assumed.")
    else:
        lines.append("Units: not stated in the file; values are shown "
                     "in the source units of each column.")
    value, weighted = weighted_discount(df)
    if value is not None:
        lines.append(
            ("Weighted average discount: total discount amount / total "
             "gross value (List Price x Quantity), so large orders count "
             f"more. Current value {value:.1f}%."
             if weighted else
             "Average discount: simple row average because gross value "
             f"cannot be computed from this file. Current value {value:.1f}%."))
    if measure:
        _kind = measure_kind(df, measure)
        if _kind == "cumulative":
            lines.append("Cumulative measure: latest value per entity, "
                         "summed across entities — daily rows are never "
                         "added together.")
        elif _kind in ("level", "rate"):
            lines.append("Level/rate measure: averages are shown, not "
                         "totals — summing temperatures, prices or "
                         "ratings would be meaningless.")
        if prof.text_cols:
            lines.append("Free-text column(s) "
                         + ", ".join(pretty_label(c) for c in prof.text_cols)
                         + " are analysed for keywords/sentiment, not "
                         "charted as categories.")
        if prof.geo_cols:
            lines.append("Coordinate column(s) "
                         + ", ".join(pretty_label(c) for c in prof.geo_cols)
                         + " locate records; they are never summed.")
        if prof.duration_cols:
            lines.append("Duration column(s) "
                         + ", ".join(pretty_label(c)
                                     for c in prof.duration_cols)
                         + " are elapsed time, not calendar dates; "
                         "clock values were converted to the unit in "
                         "the column name and averaged, never summed "
                         "as dates.")
        _weights = {weight_column_for(df, c) for c in prof.numeric_cols}
        _weights.discard(None)
        if _weights:
            lines.append("Weighted averages: average/rate KPIs (handle "
                         "time, CSAT, SLA, FCR) are weighted by "
                         + ", ".join(pretty_label(w) for w in _weights)
                         + ", so a high-volume agent-day counts more "
                         "than a low-volume one; a simple row average "
                         "would misstate them.")
        if prof.id_cols:
            lines.append("Identifier/row-number column(s) "
                         + ", ".join(pretty_label(c) for c in prof.id_cols)
                         + " are labels only — never averaged or "
                         "headline KPIs.")
        _ops = call_center_metrics(df)
        if _ops.get("ok"):
            lines.append(
                "Call-center formulas: Answer rate = Answered / "
                "Incoming calls; Abandonment rate = Abandoned / "
                "Incoming calls; Service level is weighted by "
                "Incoming calls; Answer Speed and Talk Duration are "
                "weighted by Answered calls; Waiting Time is "
                "weighted by Incoming calls (abandoned callers "
                "waited too). Reconciliation: Incoming "
                f"{format_number(_ops['incoming'])} = Answered "
                f"{format_number(_ops['answered'])} + Abandoned "
                f"{format_number(_ops['abandoned'])}"
                + (f" (difference {format_number(_ops['reconciliation_diff'])}; "
                   f"{_ops['reconciliation_rows']} row(s) do not reconcile)."
                   if _ops.get("reconciliation_diff") else
                   " — reconciles exactly."))
            if not prof.date_cols:
                lines.append(
                    "No real date column in this call-center file, so "
                    "trend/forecast/month comparison are disabled; "
                    "row order/Index is not treated as time.")
        lines.append(f"Main measure: {pretty_label(measure)}"
                     + (" (* = derived, see formula above)."
                        if "(derived)" in measure else "."))
    return lines


def growth_summary(df: pd.DataFrame, measure: str | None = None) -> dict:
    """YoY growth with category offsets (latest 12m vs prior 12m)."""
    prof = profile(df)
    measure = measure or pick_measure(df, prof)
    trend = trend_data(df, measure=measure)
    if not measure or len(trend) < 24:
        return {"ok": False}
    _agg = "sum" if default_aggregation(df, measure) == "sum" else "mean"
    latest = float(getattr(trend["value"].iloc[-12:], _agg)())
    prior = float(getattr(trend["value"].iloc[-24:-12], _agg)())
    if not prior:
        return {"ok": False}
    result = {"ok": True, "latest_12m": latest, "prior_12m": prior,
              "change": latest - prior,
              "change_pct": (latest - prior) / abs(prior) * 100,
              "partial_note": period_coverage(df)["note"],
              "latest_label": pd.to_datetime(trend.iloc[-1, 0]).strftime("%Y-%m"),
              "prior_label": pd.to_datetime(trend.iloc[-13, 0]).strftime("%Y-%m"),
              "category_offsets": []}
    col = primary_category(df, prof)
    if col and prof.date_cols and _agg == "sum":
        work = df.copy()
        work[prof.date_cols[0]] = pd.to_datetime(
            work[prof.date_cols[0]], errors="coerce")
        months = sorted(work[prof.date_cols[0]].dt.to_period("M")
                        .dropna().unique())
        if len(months) >= 24:
            cur = work[work[prof.date_cols[0]].dt.to_period("M")
                       .isin(months[-12:])].groupby(col)[measure].sum()
            old = work[work[prof.date_cols[0]].dt.to_period("M")
                       .isin(months[-24:-12])].groupby(col)[measure].sum()
            delta = (cur - old).fillna(cur).sort_values(ascending=False)
            result["category"] = col
            result["category_offsets"] = [
                {"category": str(k), "change": float(v)}
                for k, v in delta.items()]
    return result


def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers a stakeholder reads first (raw values)."""
    prof = profile(df)
    result: dict = {"rows": len(df), "columns": len(df.columns)}
    _order_id = next((c for c in prof.id_cols if "order" in c.lower()), None)
    # "orders"/AOV only when the file really is orders; an HR file's
    # rows are not orders and headcount has no order value.
    if _order_id:
        result["orders"] = int(df[_order_id].nunique(dropna=True))
    measure = pick_measure(df, prof)
    if measure:
        kind = measure_kind(df, measure)
        result["measure"] = measure
        result["measure_kind"] = kind
        result[f"average_{measure}"] = round(float(df[measure].mean()), 2)
        result[f"max_{measure}"] = round(float(df[measure].max()), 2)
        result[f"min_{measure}"] = round(float(df[measure].min()), 2)
        if kind == "flow":
            total = float(df[measure].sum())
            result[f"total_{measure}"] = round(total, 2)
            if _order_id:
                result["average_order_value"] = round(
                    total / max(result["orders"], 1), 2)
        else:
            entity = _entity_col(df, prof)
            latest = latest_value(df, measure, entity=entity)
            if latest is not None:
                result[f"latest_{measure}"] = round(latest, 2)
    profit = next((c for c in prof.numeric_cols if "profit" in c.lower()), None)
    if profit:
        result[f"total_{profit}"] = round(float(df[profit].sum()), 2)
        if measure and measure_kind(df, measure) == "flow" and df[measure].sum():
            result["profit_margin_pct"] = round(
                float(df[profit].sum() / df[measure].sum() * 100), 2)
    quantity = next((c for c in prof.numeric_cols
                     if any(h in c.lower() for h in ("quantity", "qty", "units"))), None)
    if quantity:
        result[f"total_{quantity}"] = round(float(df[quantity].sum()), 2)
    _wd, _weighted = weighted_discount(df)
    if _wd is not None:
        result["average_discount_pct"] = round(_wd, 1)
        result["discount_is_weighted"] = _weighted
    if prof.date_cols:
        d = pd.to_datetime(df[prof.date_cols[0]], errors="coerce")
        result["date_from"] = str(d.min().date()) if d.notna().any() else None
        result["date_to"] = str(d.max().date()) if d.notna().any() else None
    col = primary_category(df, prof)
    if col and measure:
        # Top by the measure (money), never by row count: Office Supplies
        # has most orders, Technology has most sales — different answers.
        grouped = category_data(df, category=col, measure=measure, top_n=1)
        if not grouped.empty:
            result[f"top_{col}"] = str(grouped.iloc[0][col])
            result[f"top_{col}_value"] = round(float(grouped.iloc[0]["value"]), 2)
    result["missing_cells"] = int(df.isna().sum().sum())
    return result


_COHORT_DATE_TOKENS = {"open", "opened", "opening", "joining", "joined",
                       "birth", "dob", "registration", "registered",
                       "hire", "hired"}


def is_audit_date(column: str) -> bool:
    """last_update/modified stamps are audit metadata, not events."""
    name = _norm_name(column)
    return any(h in name for h in ("last update", "updated", "modified"))


def is_cohort_date(column: str) -> bool:
    """Open/joining/birth dates mark cohorts, not event flow.

    Summing store revenue by open_date month or forecasting salary
    by joining_date invents a time series that does not exist.
    """
    return bool(_tokens(column) & _COHORT_DATE_TOKENS)


def _entity_col(df: pd.DataFrame, prof: Profile) -> str | None:
    """Entity a cumulative/price series repeats over (state/symbol/...)."""
    hints = ["symbol", "ticker", "state", "country", "account",
             "device", "city", "store", "region", "customer", "patient",
             "employee", "sensor"]
    cats = [c for c in prof.categorical_cols + prof.id_cols
            if 1 < df[c].nunique() <= 200]
    for hint in hints:
        for col in cats:
            if hint in _norm_name(col):
                return col
    return primary_category(df, prof, max_groups=200)


def monthly_measure_series(df: pd.DataFrame, measure: str | None,
                           freq: str = "ME",
                           aggregation: str | None = None) -> pd.Series:
    """One honest value per period for any measure kind.

    Flow summed, level/rate averaged, cumulative = latest per entity
    summed across entities (COVID states), close = latest per symbol
    averaged (prices of different stocks cannot be added), balance =
    latest per account summed. Missing periods: 0 for flows,
    interpolated for levels, forward-filled for cumulative.
    """
    prof = profile(df)
    if not prof.date_cols or not measure or measure not in df.columns:
        return pd.Series(dtype=float)
    aggregation = aggregation or default_aggregation(df, measure)
    date_col = prof.date_cols[0]
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if work.empty:
        return pd.Series(dtype=float)
    period = pd.Grouper(key=date_col, freq=freq)
    if aggregation == "last":
        entity = _entity_col(work, prof)
        if entity and work[entity].nunique() > 1:
            per_entity = (work.groupby([period, entity])[measure]
                          .last().unstack())
            if measure_kind(df, measure) == "cumulative" or \
                    "balance" in _norm_name(measure):
                series = per_entity.ffill().sum(axis=1, min_count=1)
            else:
                series = per_entity.mean(axis=1)
        else:
            series = work.groupby(period)[measure].last()
    elif aggregation in ("mean", "max", "min"):
        if aggregation == "mean" and weight_column_for(work, measure):
            _w = weight_column_for(work, measure)
            work["_period"] = work[date_col].dt.to_period(
                "M").dt.end_time.dt.normalize()
            series, _ = weighted_mean(work, measure, group_by="_period")
            series.index.name = date_col
        else:
            series = work.groupby(period)[measure].agg(aggregation)
    else:
        series = work.groupby(period)[measure].sum()
    if series.empty:
        return series
    full = pd.date_range(series.index.min(), series.index.max(), freq=freq)
    series = series.reindex(full)
    if aggregation == "sum":
        series = series.fillna(0)
    elif aggregation == "last":
        series = series.ffill().bfill()
    else:
        series = series.interpolate(limit_direction="both")
    series.index.name = date_col
    series.name = "value"
    return series


def trend_data(df: pd.DataFrame, measure: str | None = None, freq: str = "ME") -> pd.DataFrame:
    """Monthly measure with kind-correct aggregation (see above)."""
    prof = profile(df)
    if not prof.date_cols:
        return pd.DataFrame()
    measure = measure or pick_measure(df, prof)
    if is_audit_date(prof.date_cols[0]):
        return pd.DataFrame()
    if measure and is_cohort_date(prof.date_cols[0]):
        return pd.DataFrame()
    if not measure:
        if any(h in prof.date_cols[0].lower()
               for h in ("last_update", "last update", "updated",
                         "modified")):
            return pd.DataFrame()  # audit stamp is not event volume
        work = df.copy()
        work[prof.date_cols[0]] = pd.to_datetime(
            work[prof.date_cols[0]], errors="coerce")
        work = work.dropna(subset=[prof.date_cols[0]])
        if work.empty:
            return pd.DataFrame()
        series = work.groupby(
            pd.Grouper(key=prof.date_cols[0], freq=freq)).size()
        full = pd.date_range(series.index.min(), series.index.max(),
                             freq=freq)
        series = series.reindex(full, fill_value=0)
        series.index.name = prof.date_cols[0]
        return series.reset_index().rename(columns={0: "value"})
    series = monthly_measure_series(df, measure, freq=freq)
    if series.empty:
        return pd.DataFrame()
    return series.reset_index().rename(columns={"value": "value"})


def entity_trend_data(df: pd.DataFrame, measure: str | None,
                      aggregation: str | None = None,
                      max_entities: int = 6) -> dict | None:
    """Monthly measure as ONE SERIES PER ENTITY, or None.

    A single 'latest Close' line over 3 symbols silently averages
    three different prices — the line belongs to no symbol. Same for
    temperature averaged over cities or a cumulative total collapsed
    over states. When the measure is a level/rate/cumulative (or the
    caller chose mean/last/max/min) and a repeating entity column
    with 2-6 values exists, return wide data: month + one column per
    entity. Flow totals (sales, new cases) stay single-series: summed
    across entities they are a real total, labelled as such by callers.
    """
    prof = profile(df)
    if not prof.date_cols or not measure or measure not in df.columns:
        return None
    if is_cohort_date(prof.date_cols[0]):
        return None
    aggregation = aggregation or default_aggregation(df, measure)
    if aggregation not in ("mean", "last", "max", "min", "median"):
        return None
    entity = _entity_col(df, prof)
    if not entity or entity in prof.id_cols:
        return None
    values = df[entity].dropna().astype(str)
    entities = sorted(values.unique())
    if not 2 <= len(entities) <= max_entities:
        return None
    date_col = prof.date_cols[0]
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if work.empty:
        return None
    grouped = work.groupby(
        [pd.Grouper(key=date_col, freq="ME"), work[entity].astype(str)])
    if aggregation == "mean" and weight_column_for(work, measure):
        _w = weight_column_for(work, measure)
        _num = grouped.apply(
            lambda x: float((x[measure] * x[_w]).sum()),
            include_groups=False)
        _den = grouped[_w].sum().replace(0, pd.NA)
        series = (_num / _den).dropna()
    else:
        series = getattr(grouped[measure],
                         "last" if aggregation == "last" else aggregation)()
    wide = series.unstack()
    if wide.empty or wide.shape[1] < 2:
        return None
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="ME")
    wide = wide.reindex(full)
    if aggregation == "last":
        wide = wide.ffill()
    else:
        wide = wide.interpolate(limit_direction="both")
    wide.index.name = date_col
    data = wide.reset_index()
    data[date_col] = pd.to_datetime(data[date_col]).dt.strftime("%Y-%m")
    data = data.rename(columns={date_col: "month"})
    _partials = set(period_coverage(df, date_col)["partial_periods"])
    data["partial"] = data["month"].isin(_partials)
    return {"data": data, "entity": entity,
            "entities": [str(c) for c in wide.columns],
            "aggregation": aggregation, "measure": measure}


def category_data(df: pd.DataFrame, category: str | None = None,
                  measure: str | None = None, top_n: int = 10,
                  agg: str | None = None, denominator: str | None = None,
                  include_other: bool = False,
                  order: list | None = None) -> pd.DataFrame:
    """Aggregated breakdown, junk labels excluded, sorted descending.

    agg: sum | mean | last | max | min | count | ratio. Default is
    kind-correct: flows summed, levels/rates averaged, cumulative
    latest per group — never a summed stock price or case total.
    include_other folds the tail into 'Other' for share charts.
    """
    prof = profile(df)
    if category is None:
        category = primary_category(df, prof, max_groups=100)
        if not category:
            return pd.DataFrame()
    measure = measure or pick_measure(df, prof)
    if agg is None:
        agg = default_aggregation(df, measure) if measure else "count"
    _uniques = df[category].dropna().unique()
    _junk = [v for v in _uniques
             if str(v).strip().lower() in JUNK_CATEGORY_VALUES]
    _cols = list(dict.fromkeys(
        [category] + ([measure] if measure else [])
        + ([denominator] if denominator else [])
        + (prof.date_cols[:1] if agg == "last" else [])))
    work = df.loc[df[category].notna()
                  & ~df[category].isin(_junk), _cols]
    if agg == "last":
        work = work.copy()
    if work.empty:
        return pd.DataFrame()
    if agg == "count" or not measure:
        series = work.groupby(category).size()
    elif agg in ("mean", "max", "min"):
        if agg == "mean":
            # Aggregated agent-days: weight by call volume, not rows.
            series, _w = weighted_mean(work, measure, group_by=category)
            if not _w:
                series = work.groupby(category)[measure].mean()
        else:
            series = work.groupby(category)[measure].agg(agg)
    elif agg == "last":
        if prof.date_cols:
            work[prof.date_cols[0]] = pd.to_datetime(
                work[prof.date_cols[0]], errors="coerce")
            work = work.sort_values(prof.date_cols[0])
        # Undated rows sort last in pandas and would win "latest";
        # a NaT row has no known recency, so it cannot be latest.
        if prof.date_cols:
            work = work[work[prof.date_cols[0]].notna()]
        series = work.groupby(category)[measure].last()
    elif agg == "ratio" and denominator:
        num = work.groupby(category)[measure].sum()
        den = work.groupby(category)[denominator].sum()
        series = (num / den.replace(0, pd.NA) * 100).dropna()
    else:
        # All-NaN group is unknown, not a genuine zero.
        series = work.groupby(category)[measure].sum(min_count=1)
    series = series.sort_values(ascending=False)
    if order:
        # Consistent category order across related charts (e.g. Category
        # ordered by Sales in sales/profit/margin/discount charts).
        rank = {str(v): i for i, v in enumerate(order)}
        series = series.reindex(sorted(
            series.index, key=lambda v: rank.get(str(v), len(rank))))
    if include_other and len(series) > top_n and agg in ("sum", "count"):
        head, tail = series.head(top_n), series.iloc[top_n:]
        other = float(tail.sum())
        # A real category literally named "Other" must merge with the
        # folded tail, not appear as two identical slices/bars.
        if "Other" in head.index:
            head = head.copy()
            head.loc["Other"] = float(head.loc["Other"]) + other
            series = head
        elif "Other" in tail.index:
            series = pd.concat([head, pd.Series({"Other": other})])
        else:
            series = pd.concat([head, pd.Series({"Other": other})])
        series.index.name = category
    else:
        series = series.head(top_n)
    return series.reset_index().rename(columns={series.name or 0: "value"})


def insights(df: pd.DataFrame) -> list[str]:
    """Stakeholder insights only: money, margin, leaders, trend, risk.

    No row/column counts or trivial missing-cell lines — those are in
    the header/data-quality section, not insights.
    """
    prof = profile(df)
    out: list[str] = []
    measure = pick_measure(df, prof)
    if not measure:
        return ["No numeric measure found — add a sales/amount/profit "
                "column to get business insights."]
    label = pretty_label(measure)
    total = float(df[measure].sum())
    kind = measure_kind(df, measure)
    _sym = currency_symbol(df) if any(
        h in measure.lower() for h in
        ("sales", "profit", "price", "salary", "amount", "revenue",
         "cost", "fees")) else ""
    _partial = period_coverage(df)["note"]
    _partial_suffix = (f" Note: {_partial}, so period totals are not "
                       "directly comparable with full months."
                       if _partial else "")
    if kind == "cumulative":
        latest = latest_value(df, measure, entity=_entity_col(df, prof))
        out.append(f"Latest {label} is {_sym}{format_number(latest)} "
                   "(cumulative — latest value, never summed across days).")
    elif kind in ("level", "rate"):
        _avg, _weight = weighted_mean(df, measure)
        out.append(f"{'Weighted average' if _weight else 'Average'} "
                   f"{label} is {_sym}{format_number(_avg)}"
                   + (f" (weighted by {pretty_label(_weight)})"
                      if _weight else "")
                   + f" across {format_number(len(df))} records "
                   f"(range {_sym}{format_number(df[measure].min())}–"
                   f"{_sym}{format_number(df[measure].max())}).")
    elif is_binary_measure(df, measure):
        out.append(f"{label} rate is {df[measure].mean() * 100:.1f}% "
                   f"({format_number(total)} of {format_number(len(df))} "
                   "records); the count alone is not the KPI.")
    else:
        out.append(f"Total {label} is {_sym}{format_number(total)} across "
                   f"{format_number(len(df))} records "
                   f"(average {_sym}{format_number(total / max(len(df), 1))} per record).")
    profit_col = next((c for c in prof.numeric_cols
                       if "profit" in c.lower() and c != measure), None)
    if profit_col and total and kind == "flow":
        margin = float(df[profit_col].sum() / total * 100)
        out.append(f"Total {pretty_label(profit_col)} is "
                   f"{_sym}{format_number(df[profit_col].sum())} — "
                   f"{margin:.1f}% margin on {label}.")
    _wd, _weighted = weighted_discount(df)
    if _wd is not None:
        out.append(f"{'Weighted average' if _weighted else 'Average'} "
                   f"discount is {_wd:.1f}%"
                   + (" (by gross value)." if _weighted else "."))
    if any("(derived)" in c for c in df.columns):
        out.append("* Sales/Profit were calculated from price × quantity "
                   "(minus discount/cost) because the file had no sales "
                   "column — treat them as estimates from those fields.")
    cat = (pd.DataFrame() if is_binary_measure(df, measure)
           else category_data(df, measure=measure))
    if not cat.empty:
        first_col = cat.columns[0]
        if kind == "flow" and total:
            share = cat.iloc[0]["value"] / total * 100
            out.append(f"Top {pretty_label(first_col)} is "
                       f"'{cat.iloc[0][first_col]}' with "
                       f"{_sym}{format_number(cat.iloc[0]['value'])} "
                       f"({share:.1f}% of {label}).")
        else:
            _agg_word = {"mean": "average", "last": "latest",
                         "max": "highest", "min": "lowest"}.get(
                             default_aggregation(df, measure), "value")
            out.append(f"Highest {_agg_word} {label} by "
                       f"{pretty_label(first_col)}: "
                       f"'{cat.iloc[0][first_col]}' at "
                       f"{_sym}{format_number(cat.iloc[0]['value'])}.")
        if profit_col and kind == "flow":
            margins = category_data(df, category=first_col, measure=profit_col,
                                    agg="ratio", denominator=measure, top_n=50)
            if len(margins) >= 2:
                best, worst = margins.iloc[0], margins.iloc[-1]
                _gap = float(best["value"] - worst["value"])
                _material = ""
                if _gap < 1.0:
                    _material = (" The gap is under 1 point, so treat it "
                                 "as a small difference, not a headline "
                                 "problem by itself.")
                out.append(f"Best {pretty_label(first_col)} margin: "
                           f"'{best[first_col]}' at {best['value']:.1f}%; "
                           f"lowest: '{worst[first_col]}' at "
                           f"{worst['value']:.1f}%." + _material)
        others = [c for c in prof.categorical_cols
                  if c != first_col and c not in prof.id_cols
                  and 1 < df[c].nunique() <= 50]
        others.sort(key=category_priority)
        if others:
            second = category_data(df, category=others[0], measure=measure)
            if not second.empty:
                out.append(f"Top {pretty_label(others[0])} is "
                           f"'{second.iloc[0][others[0]]}' with "
                           f"{_sym}{format_number(second.iloc[0]['value'])}.")
    yoy = growth_summary(df, measure=measure)
    if yoy.get("ok"):
        line = (f"Year-on-year: latest 12 months {label} "
                f"{_sym}{format_number(yoy['latest_12m'])} vs prior 12 months "
                f"{_sym}{format_number(yoy['prior_12m'])} "
                f"({yoy['change_pct']:+.1f}%, "
                f"{_sym}{format_number(yoy['change'])}).")
        offsets = yoy.get("category_offsets") or []
        if offsets:
            pos = [o for o in offsets if o["change"] > 0]
            neg = [o for o in offsets if o["change"] < 0]
            parts = []
            if pos:
                parts.append("growth from " + ", ".join(
                    f"{o['category']} +{_sym}{format_number(o['change'])}"
                    for o in pos))
            if neg:
                parts.append("offset by " + ", ".join(
                    f"{o['category']} {_sym}{format_number(o['change'])}"
                    for o in neg))
            if parts:
                line += " Category offset: " + "; ".join(parts) + "."
        out.append(line + _partial_suffix)
    trend = (pd.DataFrame() if is_binary_measure(df, measure)
             else trend_data(df, measure=measure))
    if len(trend) >= 6:
        _agg = "sum" if kind == "flow" else "mean"
        recent = float(getattr(trend["value"].iloc[-3:], _agg)())
        prev = float(getattr(trend["value"].iloc[-6:-3], _agg)())
        if prev:
            change = (recent - prev) / abs(prev) * 100
            out.append(f"Last 3 months {label} is {change:+.1f}% vs the "
                       f"previous 3 months "
                       f"({_sym}{format_number(recent)} vs "
                       f"{_sym}{format_number(prev)})."
                       + _partial_suffix)
    elif len(trend) >= 2:
        first, last = trend["value"].iloc[0], trend["value"].iloc[-1]
        if first:
            out.append(f"Monthly {label} moved "
                       f"{(last - first) / abs(first) * 100:+.1f}% from the "
                       "first to the last month (short history — treat "
                       "with caution)." + _partial_suffix)
    return out
