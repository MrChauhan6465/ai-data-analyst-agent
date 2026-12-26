"""Rule-based Q&A agent over an uploaded table.

No external LLM key required. The parser maps a natural-language question to
a structured intent (aggregation + filters + time window + group-by), then
executes it with Pandas and returns an answer + table + chart spec.

Upgrade path: an LLM can later fill the same `Intent` structure via
tool-calling (see README) without changing the execution layer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from src.analyzer import (JUNK_CATEGORY_VALUES, category_data, currency_symbol,
                          default_aggregation, format_number,
                          is_id_like as _is_id_like, latest_value,
                          measure_kind, monthly_measure_series,
                          pick_measure, growth_summary, pretty_label,
                          primary_category, profile, trend_data,
                          weighted_discount, weighted_mean, weight_column_for,
                          call_center_metrics, is_money_rate_column,
                          _entity_col)
from src.forecast import (forecast as _forecast, is_forecast_question,
                          parse_forecast_horizon,
                          requested_forecast_months)
from src.rca import kpi_drop_rca as _kpi_drop_rca
from src.recommend import recommendations as _recommendations

AGG_WORDS = {
    "total": "sum", "sum": "sum", "how much": "sum",
    "average": "mean", "avg": "mean", "mean": "mean", "median": "median",
    "count": "count", "how many": "count", "number of": "count",
    "maximum": "max", "max": "max", "highest": "max",
    "minimum": "min", "min": "min", "lowest": "min",
    "latest": "last", "current": "last", "as of": "last",
}

# Hindi / Hinglish -> English keyword normalization, so goals and
# questions work in either language ("sabse zyada bikne wala product
# kaun sa hai aur kyun" == "which product sold most and why").
# Longest phrases first; applied on word boundaries.
_HINDI_MAP = [
    ("pichhle saal ke mukable", "compared to last year"),
    ("pichle saal ke mukable", "compared to last year"),
    ("ke mukable", "compared to"), ("ke muqable", "compared to"),
    ("mukable", "compared to"), ("muqable", "compared to"),
    ("pichhle saal", "last year"), ("pichle saal", "last year"),
    ("badhi", "grew"), ("badha", "grew"), ("badhe", "grew"),
    ("ghata", "dropped"), ("ghati", "dropped"),
    ("kitni", "how much"), ("mein", "in"),
    ("sabse zyada", "most"), ("sabse kam", "least"),
    ("सबसे ज़्यादा", "most"), ("सबसे ज्यादा", "most"), ("सबसे कम", "least"),
    ("bikne wala", "sold"), ("bika hai", "sold"), ("bika", "sold"),
    ("bikri", "sales"), ("बिक्री", "sales"), ("बिका", "sold"),
    ("kaun sa", "which"), ("kaun si", "which"), ("kaun", "which"),
    ("कौन सा", "which"), ("कौन", "which"),
    ("kyun", "why"), ("kyu", "why"), ("क्यों", "why"),
    ("kya karna chahiye", "what should we do"), ("kya karein", "what should we do"),
    ("kya kar", "what should"), ("क्या करना चाहिए", "what should we do"),
    ("gir raha hai", "dropping"), ("gir raha", "dropping"),
    ("gir gayi", "dropped"), ("gir gaya", "dropped"),
    ("गिर रहा है", "dropping"), ("गिर गया", "dropped"),
    ("pichhle", "past"), ("pichle", "past"), ("पिछले", "past"),
    ("agle", "next"), ("agla", "next"), ("अगले", "next"),
    ("saal", "year"), ("varsh", "year"), ("साल", "year"), ("वर्ष", "year"),
    ("mahine", "months"), ("mahina", "month"), ("महीने", "months"),
    ("महीना", "month"),
    ("batao", ""), ("dikhao", "show"), ("बताओ", ""), ("दिखाओ", "show"),
    ("kul", "total"), ("कुल", "total"),
    ("ausat", "average"), ("औसत", "average"),
    ("kitna", "how much"), ("kitne", "how many"), ("कितना", "how much"),
    ("कितने", "how many"),
    ("munafa", "profit"), ("मुनाफा", "profit"), ("लाभ", "profit"),
    ("matra", "quantity"), ("मात्रा", "quantity"),
    ("kshetra", "region"), ("क्षेत्र", "region"),
    ("utpad", "product"), ("उत्पाद", "product"),
    ("shreni", "category"), ("श्रेणी", "category"),
    ("bhavishya", "future"), ("भविष्य", "future"),
    ("anumaan", "forecast"), ("अनुमान", "forecast"),
    ("hai", ""), ("hain", ""), ("है", ""), ("हैं", ""),
]


def normalize_question(text: str) -> str:
    """Lowercase + map Hindi/Hinglish keywords to English equivalents."""
    q = f" {text.lower().strip()} "
    for phrase, replacement in sorted(_HINDI_MAP, key=lambda kv: -len(kv[0])):
        q = re.sub(rf"(?<![\w]){re.escape(phrase)}(?![\w])",
                   f" {replacement} " if replacement else " ", q)
    return re.sub(r"\s+", " ", q).strip()


# Entity words a user might say -> substrings to look for in column names.
# "top 3 salesperson" must group by the salesperson column, never by
# whichever categorical column happens to come first in the file.
ENTITY_ALIASES = {
    "salesperson": ["salesperson", "sales_person", "sales person", "seller",
                    "salesman", "sales rep", "representative", "sales agent"],
    "product": ["product", "item", "sku"],
    "region": ["region", "zone", "territory"],
    "category": ["category", "categories"],
    "payment": ["payment"],
    "customer": ["customer", "client"],
    "city": ["city", "cities"],
    "state": ["state", "states"],
    "segment": ["segment", "segments"],
    "sub category": ["sub category", "subcategory", "sub-category"],
    "ship mode": ["ship mode", "shipping mode", "delivery mode"],
    "team": ["team"],
    "priority": ["priority"],
    "channel": ["channel"],
    "store": ["store", "branch", "outlet"],
    "employee": ["employee", "staff"],
    "department": ["department", "dept"],
    "country": ["country", "countries"],
    "brand": ["brand"],
    "supplier": ["supplier", "vendor"],
    "campaign": ["campaign"],
    "device": ["device"],
    "platform": ["platform"],
    "gender": ["gender"],
    "warehouse": ["warehouse"],
    "agent": ["agent"],
    "ticket type": ["ticket type", "issue type"],
    "doctor": ["doctor", "physician"],
    "patient": ["patient"],
    "student": ["student"],
    "course": ["course", "subject", "program"],
    "plant": ["plant", "station"],
    "hospital": ["hospital"],
    "symbol": ["symbol", "ticker"],
}

# Measure words a user may ask for -> column-name hints that can honestly
# answer them. If the word is asked but no hint column exists, Q&A must
# refuse instead of substituting the default measure (e.g. answering
# "total salary" with total sales).
MEASURE_ALIASES = {
    "salary": ["salary", "pay", "wage", "compensation"],
    "wages": ["wage", "salary", "pay"],
    "revenue": ["revenue", "sales"],
    "sales": ["sales", "revenue"],
    "profit": ["profit"],
    "discount": ["discount"],
    "quantity": ["quantity", "qty", "units"],
    "units": ["units", "quantity", "qty"],
    "price": ["price"],
    "amount": ["amount", "sales", "revenue"],
    "rental rate": ["rental rate", "rental_rate"],
    "replacement cost": ["replacement cost", "replacement_cost"],
    "cost": ["cost"],
    "expense": ["expense", "cost"],
    "expenses": ["expense", "cost"],
    "tax": ["tax"],
    "refund": ["refund"],
    "refunds": ["refund"],
    "churn": ["churn"],
    "conversion": ["conversion", "converted"],
    "clicks": ["click"],
    "impressions": ["impression"],
    "sessions": ["session"],
    "visitors": ["visitor", "user"],
    "inventory": ["inventory", "stock"],
    "stock": ["stock", "inventory"],
    "accuracy": ["accuracy", "correct", "rca"],
    "sla": ["sla"],
    "rating": ["rating", "score"],
    "ratings": ["rating", "score"],
    "age": ["age"],
    "weight": ["weight"],
    "height": ["height"],
    "temperature": ["temperature", "temp"],
    "duration": ["duration", "time taken", "resolution time",
                 "handle time", "talk time"],
    "length": ["length", "duration"],
    "aht": ["handle time", "aht", "duration"],
    "csat": ["csat", "satisfaction"],
    "fcr": ["fcr", "first call resolution"],
    "abandon": ["abandon"],
    "abandoned": ["abandon"],
    "abandonment": ["abandon"],
    "service": ["service level", "sla"],
    "occupancy": ["occupancy"],
    "fees": ["fees", "fee"],
    "fee": ["fee", "fees"],
    "marks": ["marks", "score"],
    "consumption": ["consumption", "consumed"],
    "generated": ["generated", "generation"],
    "recovery": ["recovered", "recovery"],
    "pass": ["passed", "pass"],
    "stay": ["stay", "duration"],
    "attrition": ["attrition", "churn"],
    "attendance": ["attendance"],
    "dividend": ["dividend"],
    "yield": ["yield"],
    "eps": ["eps", "earnings per share"],
    "pe": ["pe ratio", "p/e", "price earnings"],
    "beta": ["beta"],
    "market cap": ["market cap", "market capitalization"],
    "book value": ["book value"],
    "roe": ["roe", "return on equity"],
    "roce": ["roce", "return on capital"],
}

SUPERLATIVE_WORDS = ["most", "highest", "best", "largest", "top selling",
                     "best selling", "best-selling", "maximum", "max",
                     "number one", "no. 1", "leading"]
WORST_WORDS = ["least", "lowest", "worst", "smallest", "weakest",
               "poorest", "bottom"]


@dataclass
class Intent:
    aggregation: str = "sum"
    measure: str | None = None
    filters: dict = field(default_factory=dict)      # column -> value
    group_by: str | None = None
    last_n_months: int | None = None
    top_n: int | None = None
    trend: bool = False
    ascending: bool = False   # True for worst/least/bottom questions
    denominator: str | None = None  # for margin / per-unit ratios
    year: int | None = None
    month_number: int | None = None
    exclude_filters: dict = field(default_factory=dict)  # negation
    date_from: str | None = None     # ISO date, inclusive
    date_to: str | None = None       # ISO date, inclusive
    compare_years: tuple = ()        # years the user actually asked for
    distinct_col: str | None = None  # column for unique/distinct count
    count_label: str | None = None   # Films/Actors/... for entity counts


@dataclass
class Answer:
    text: str
    table: pd.DataFrame
    chart: dict          # {"type": "bar"|"line"|"none", "x": col, "y": col, "title": str}
    intent: Intent
    source: str = "rule"  # "rule" (free parser) or "llm" (LLM filled Intent)
    bullets: list = field(default_factory=list)  # formatted answer bullets
    chart_table: pd.DataFrame = field(default_factory=pd.DataFrame)


def _find_column(question: str, columns: list[str]) -> str | None:
    q = " " + re.sub(r"[^a-z0-9]+", " ", question.lower()).strip() + " "
    # Exact (underscore-insensitive) longest first: "fees paid" must
    # match fees_paid, "stay days" must match stay_days.
    for col in sorted(columns, key=len, reverse=True):
        name = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        if name and f" {name} " in q:
            return col
    # Partial: every significant token of a shorter asked phrase is in
    # the column ("consumption" -> consumption_kwh, "units generated"
    # -> units_generated_kwh). Most matched tokens wins.
    q_tokens = set(q.split())
    best, best_score = None, 0
    for col in columns:
        tokens = [t for t in re.split(r"[^a-z0-9]+", col.lower())
                  if len(t) > 2 and t not in ("kwh", "pct", "percent",
                                              "avg", "average", "total",
                                              "sum", "mean")]
        matched = [t for t in tokens if t in q_tokens]
        if matched and len(matched) == len(tokens):
            score = len(matched)
        elif len(matched) >= 2:
            score = len(matched)
        elif len(matched) == 1 and len(tokens) <= 2:
            score = 1
        else:
            continue
        if score > best_score:
            best, best_score = col, score
    return best


def is_id_like(column: str) -> bool:
    """order_id / customer_id style columns are identifiers, not groups."""
    return _is_id_like(column)


def find_entity_column(question: str, columns: list[str]) -> str | None:
    """Which categorical column is the question about?

    Exact column-name mention wins ("salesperson", "payment_method"),
    then known aliases ("seller" -> salesperson column, "item" ->
    product column). Returns None when the question names no entity.
    """
    q = re.sub(r"[^a-z0-9]+", " ", normalize_question(question)).strip()
    q = f" {q} "
    for col in sorted(columns, key=len, reverse=True):
        canon = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        variants = {canon}
        expanded = set(variants)
        for v in variants:
            expanded.add(v + "s")
            if v.endswith("y"):
                expanded.add(v[:-1] + "ies")
        if any(f" {v} " in q for v in expanded):
            return col
    for alias, hints in sorted(ENTITY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        phrases = [alias] + hints
        if any(re.search(rf"\b{re.escape(p)}s?\b", q) for p in phrases):
            for col in columns:
                if any(hint in col.lower().replace("_", " ") or
                       hint in col.lower() for hint in hints):
                    return col
    return None


_NEGATION_RE = re.compile(
    r"\b(excluding|exclude|except|other than|not in|not from|not|without|"
    r"non[- ]?|!=|<>|apart from|besides)\b[^,;]*$")


def _filter_matches(question: str, df: pd.DataFrame, prof) -> list:
    """All categorical-value mentions with spans, longest first.

    Longest-span claiming is what makes multiword places work:
    "New York City" claims the city value only (not region/state
    "New York"), and "West Virginia" claims the state only (not
    region "West"). The same text in several columns claims one
    column: the one named in the question ("West region",
    "New York state"), else the most specific (city > state >
    region > other, then fewest distinct values).
    """
    q = question.lower()
    matches = []
    for col in prof.categorical_cols:
        if df[col].nunique() > 2000:
            continue
        for value in df[col].dropna().unique():
            text = str(value).strip()
            if not text or text.lower() in JUNK_CATEGORY_VALUES:
                continue
            candidates = {text.lower()}
            if any(h in col.lower() for h in
                   ("salesperson", "seller", "customer", "employee",
                    "name", "agent", "representative")):
                candidates.add(text.split()[0].lower())
            for cand in candidates:
                if len(cand) < 3:
                    continue
                for m in re.finditer(rf"\b{re.escape(cand)}\b", q):
                    matches.append((m.start(), m.end(), col, value))
    specificity = {"city": 0, "state": 1, "province": 1, "region": 2,
                   "country": 3}
    def rank(match):
        start, end, col, _value = match
        col_word = col.lower().replace("_", " ")
        named = 0 if re.search(rf"\b{re.escape(col_word)}\b", q) else 1
        spec = next((v for k, v in specificity.items() if k in col_word), 4)
        return (-(end - start), named, spec, int(df[col].nunique()), start)
    claimed, taken = [], []
    for match in sorted(matches, key=rank):
        start, end, col, _value = match
        if any(start < t_end and end > t_start
               for t_start, t_end in taken):
            continue
        # Same column, different value/span ("West and East") is a
        # multi-value filter, not a conflict. Same value repeated in
        # another column at a different span still claims once below
        # via span overlap only when spans overlap.
        if any(c == col and str(_v) == str(_value)
               for _s, _e, c, _v in claimed):
            continue
        claimed.append(match)
        taken.append((start, end))
    return sorted(claimed)


def _split_filters(question: str, df: pd.DataFrame, prof):
    """(include, exclude) filters; negation words flip a mention.

    "sales excluding West", "not in West", "other than Tech",
    "non-West" exclude; plain mentions include.
    """
    q = question.lower()
    include, exclude = {}, {}
    for start, _end, col, value in _filter_matches(question, df, prof):
        before = q[max(0, start - 40):start]
        target = exclude if _NEGATION_RE.search(before) else include
        existing = target.get(col)
        if existing is None:
            target[col] = value
        elif isinstance(existing, list):
            if value not in existing:
                existing.append(value)
        elif existing != value:
            target[col] = [existing, value]
    return include, exclude


def _find_filters(question: str, df: pd.DataFrame, prof) -> dict:
    """Match known categorical values mentioned in the question."""
    return _split_filters(question, df, prof)[0]



_RATE_NAME_HINTS = {"pct", "percent", "rate", "ratio", "accuracy",
                    "correct", "sla", "met", "pass", "passed", "flag",
                    "recovered", "attrition", "abandonment",
                    "occupancy", "fcr"}


def _is_binary(df: pd.DataFrame, col: str | None) -> bool:
    if not col or col not in df.columns:
        return False
    vals = pd.to_numeric(df[col], errors="coerce").dropna().unique()
    return 0 < len(vals) <= 2 and set(vals) <= {0, 1, 0.0, 1.0}


_MONEY_HINTS = ("sales", "profit", "revenue", "amount", "price",
                "close", "open", "high", "low", "salary", "cost",
                "fees", "avg_order_value", "rental_rate", "rental rate")


def _money_fmt(df, measure, value):
    """Q&A numbers for money measures carry the file's currency
    symbol (₹15.89 Cr style answers, never bare sales totals);
    counts/rates/temperatures stay bare."""
    text = format_number(value)
    if measure and any(h in str(measure).lower() for h in _MONEY_HINTS):
        sym = currency_symbol(df)
        if sym:
            return f"-{sym}{text[1:]}" if text.startswith("-") \
                else f"{sym}{text}"
    return text


def _is_rate_measure(df: pd.DataFrame, col: str | None) -> bool:
    """Binary 0/1 or percent/rate KPI: average it, never sum it.

    Summing rca_correct by team gives "2" instead of 100%; summing
    accuracy_pct gives 340 instead of 85%. Both are rates.
    """
    if not col or is_money_rate_column(col):
        return False
    tokens = set(re.split(r"[^a-z]+", col.lower()))
    return (_is_binary(df, col) or "%" in col
            or "service level" in col.lower()
            or bool(tokens & _RATE_NAME_HINTS))


def _rate_scale(df: pd.DataFrame, col: str | None) -> float:
    """100 when a rate is stored as 0-1 fraction/binary, else 1."""
    if not col or col not in df.columns:
        return 1.0
    vals = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(vals) and vals.abs().max() <= 1 and _is_rate_measure(df, col):
        return 100.0
    return 1.0


_MONTHS = {name: i for i, name in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())})


def _parse_date_range(q: str):
    """Explicit date range -> (from_iso, to_iso) or (None, None).

    Handles ISO dates, "Jan 2023 to Jun 2023", "between January and
    June 2023", "5 Jan 2023 - 20 Feb 2023", "since/after/before X".
    Month-year endpoints expand to the whole month.
    """
    import calendar as _cal
    from datetime import date as _date

    def iso(y, m, d):
        return _date(int(y), int(m), int(d)).isoformat()

    def month_end(y, m):
        return iso(y, m, _cal.monthrange(int(y), int(m))[1])

    mq = re.search(r"\bq([1-4])\s*(20\d{2})\b", q)
    if mq:
        qtr, yr = int(mq.group(1)), int(mq.group(2))
        return iso(yr, (qtr - 1) * 3 + 1, 1), month_end(yr, qtr * 3)
    iso_dates = re.findall(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", q)
    if len(iso_dates) >= 2:
        a, b = sorted(iso(*d) for d in iso_dates[:2])
        return a, b
    if len(iso_dates) == 1:
        d = iso(*iso_dates[0])
        if re.search(r"\b(before|until|till|up to)\b", q):
            return None, d
        if re.search(r"\b(after|since|from)\b", q):
            return d, None
        return d, d
    # "5 jan 2023 to 20 feb 2023" / "jan 5 2023 - feb 20 2023"
    named = re.findall(
        r"\b(?:(\d{1,2})\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|"
        r"nov|dec)[a-z]*\s+(?:(\d{1,2})\s*,?\s*)?(20\d{2})\b", q)
    if len(named) >= 2:
        (d1, m1, d1b, y1), (d2, m2, d2b, y2) = named[0], named[1]
        start = iso(y1, _MONTHS[m1], d1 or d1b or 1)
        end = (iso(y2, _MONTHS[m2], d2 or d2b) if (d2 or d2b)
               else month_end(y2, _MONTHS[m2]))
        return (start, end) if start <= end else (end, start)
    # "between january and june 2023" (checked before single month-year)
    m = re.search(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*"
        r"(?:-|–|to|and|through)\s*"
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+"
        r"(20\d{2})\b", q)
    if m and len(named) < 2:
        y = m.group(3)
        return iso(y, _MONTHS[m.group(1)], 1), month_end(y, _MONTHS[m.group(2)])
    if len(named) == 1:
        d1, m1, d1b, y1 = named[0]
        if d1 or d1b:
            d = iso(y1, _MONTHS[m1], d1 or d1b)
            if re.search(r"\b(before|until|till|up to)\b", q):
                return None, d
            if re.search(r"\b(after|since|from)\b", q):
                return d, None
            return d, d
        # single month-year only counts as a range with range words;
        # plain "sales in Jan 2023" is handled by year+month filters.
        if re.search(r"\bafter\b", q):
            # After March = from April; March itself is excluded.
            y2, m2 = (int(y1) + 1, 1) if _MONTHS[m1] == 12 \
                else (int(y1), _MONTHS[m1] + 1)
            return iso(y2, m2, 1), None
        if re.search(r"\b(since|from)\b", q):
            return iso(y1, _MONTHS[m1], 1), None
        if re.search(r"\bbefore\b", q):
            y2, m2 = (int(y1) - 1, 12) if _MONTHS[m1] == 1 \
                else (int(y1), _MONTHS[m1] - 1)
            return None, month_end(y2, m2)
        if re.search(r"\b(until|till|up to)\b", q):
            return None, month_end(y1, _MONTHS[m1])
        return None, None
    # "between january and june 2023" / "jan to jun 2023" / "jan-jun 2023"
    m = re.search(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*"
        r"(?:-|–|to|and|through)\s*"
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+"
        r"(20\d{2})\b", q)
    if m:
        y = m.group(3)
        return iso(y, _MONTHS[m.group(1)], 1), month_end(y, _MONTHS[m.group(2)])
    return None, None


def _available_text(df: pd.DataFrame, prof) -> tuple[str, str]:
    measures = [pretty_label(c) for c in prof.numeric_cols][:8]
    from src.analyzer import category_priority
    cols = [c for c in prof.categorical_cols
            if c not in prof.id_cols and df[c].nunique() > 1]
    cols.sort(key=category_priority)
    return (", ".join(measures) or "none",
            ", ".join(pretty_label(c) for c in cols[:8]) or "none")


# Only row-grain words may fall back to a row count. Named entities
# (employees/customers/patients/...) need a matching id/label column,
# otherwise "how many employees?" on a sales file answered "600".
_GENERIC_COUNT_NOUNS = {
    "record", "row", "order", "call", "ticket", "transaction", "sale"}


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if word.endswith("ses"):
        return word[:-2]
    return word[:-1] if word.endswith("s") else word


def _count_entity(question: str, df: pd.DataFrame, prof):
    """(noun, distinct_column_or_None) for 'how many films?' etc.

    A matching *_id column means distinct entities (film_actor has
    5,462 rows but 200 actors / 997 films); row count would lie.
    """
    q = normalize_question(question).replace("-", " ")
    m = re.search(
        r"\b(?:how many|number of|count of|total number of)\s+"
        r"(?:unique\s+|distinct\s+)?([a-z][a-z ]*?)"
        r"(?=\s+(?:by|in|for|are|is|were|was|there|per|each)\b|[?.]|$)",
        q)
    if not m:
        return None, None
    noun = m.group(1).strip()
    noun = re.sub(r"\b(are there|is there|there)\b", "", noun).strip()
    if not noun or noun in ("unique", "distinct"):
        return None, None
    singular = _singular(noun.split()[-1])
    # Exact *_id stem first, then a same-named label column.
    for col in prof.id_cols:
        stem = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        stem = re.sub(r"\s+id$", "", stem)
        if stem == noun or _singular(stem.split()[-1]) == singular:
            return noun, col
    for col in prof.categorical_cols:
        stem = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        if stem == noun or stem == singular:
            return noun, col
    # Token / alias match: employee_name counts employees, "items"
    # counts the product column. Without this the generic fallback
    # answered row count for an entity that is not in the file.
    hints = ENTITY_ALIASES.get(noun) or ENTITY_ALIASES.get(singular) or []
    for col in list(prof.id_cols) + list(prof.categorical_cols):
        stem = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        tokens = {_singular(t) for t in stem.split()}
        if singular in tokens or any(
                h.replace("_", " ") in stem for h in hints):
            return noun, col
    return noun, None


_MEASURE_STOPWORDS = {
    "the", "a", "an", "of", "overall", "monthly", "daily", "weekly",
    "yearly", "annual", "annually", "predicted", "forecast", "future",
    "next", "last", "all", "each", "per", "number", "count", "value",
    "values", "amounts", "in", "for", "by", "gross", "net", "combined",
    "cumulative", "running", "current", "latest", "recent",
    "unique", "distinct", "total", "sum", "average", "avg", "mean",
    "median", "maximum", "minimum", "max", "min", "highest", "lowest",
    "wise", "share", "month", "months", "year", "years", "quarter",
    "week", "which", "aur", "kaun", "hai", "kyun", "kya", "sabse",
    "zyada", "wala", "wali"}
_GRAIN_WORDS = {"record", "row", "order", "call", "ticket",
                "transaction", "sale", "month", "year", "day", "date"}
_WORD_STEMS = {"profitable": "profit", "selling": "sales",
               "sold": "sales", "revenue": "sales"}


def _phrase_supported(phrase: str, prof) -> bool:
    """True when an explicitly asked measure phrase can be answered
    from a real numeric column / known derived measure / row grain /
    a single named entity (distinct count). Anything else must be
    refused: the old fallback silently substituted the default
    measure ("total happiness" -> Total Sales)."""
    _cat_tokens = {_singular(t) for c in prof.categorical_cols
                   for t in re.sub(r"[^a-z0-9]+", " ",
                                   c.lower()).split()}
    words = [w[:-4] if w.endswith("wise") and len(w) > 4 else w
             for w in re.findall(r"[a-z]+", phrase)]
    words = [w for w in words
             if w not in _MEASURE_STOPWORDS
             and _singular(w) not in _cat_tokens]
    if not words:
        return True
    if any(w in ("churn", "attrition") for w in words) or \
            "at risk" in phrase:
        return True  # derived churn-risk route handles/refuses itself
    singulars = [_singular(_WORD_STEMS.get(w, w)) for w in words]
    numeric = [re.sub(r"[^a-z0-9]+", " ", c.lower()).strip()
               for c in prof.numeric_cols]
    numeric_tokens = {_singular(t) for c in numeric for t in c.split()}
    if len(words) > 1:
        # Generic suffixes ("rate", "score", "amount"...) are shared by
        # unrelated measures in every domain: "interest rate" must not
        # match conversion_rate / rent_yield_rate just because both end
        # in "rate". The meaningful modifier words must all be covered
        # by one real numeric column (or an exact known alias below).
        generic = {"rate", "ratio", "percent", "percentage", "score",
                   "index", "amount", "value", "level", "time", "days",
                   "day", "count", "number"}
        modifiers = [w for w in singulars if w not in generic]
        if modifiers:
            for c in numeric:
                col_tokens = {_singular(t) for t in c.split()}
                if set(modifiers) <= col_tokens:
                    return True
            # Modifier itself is a known alias whose hint column exists
            # ("delivery time" -> delivery_days, "csat score" -> csat).
            for w in modifiers:
                hints = MEASURE_ALIASES.get(w) or []
                if hints and any(h.replace("_", " ") in c
                                 for h in hints for c in numeric):
                    return True
            if phrase.strip() not in MEASURE_ALIASES:
                return False
    elif any(w in numeric_tokens for w in singulars):
        return True
    # Known measure aliases resolve only if a hint column exists.
    for key, hints in MEASURE_ALIASES.items():
        if re.search(rf"\b{re.escape(key)}\b", phrase) and any(
                h.replace("_", " ") in c for h in hints for c in numeric):
            return True
    if "margin" in words and any("profit" in c for c in numeric):
        return True
    if phrase.strip() in ("order value", "aov"):
        return any(h in c for c in numeric
                   for h in ("sales", "revenue", "amount"))
    if set(singulars) <= _GRAIN_WORDS:
        # Records/rows are always the grain; orders/calls/tickets
        # only when this file actually has that grain (weather rows
        # are not orders).
        grain_entities = set(singulars) & {
            "order", "call", "ticket", "transaction", "sale"}
        if not grain_entities:
            return True
        all_stems = [re.sub(r"[^a-z0-9]+", " ", c.lower()).strip()
                     for c in list(prof.numeric_cols)
                     + list(prof.categorical_cols) + list(prof.id_cols)
                     + list(prof.date_cols)]
        all_tokens = {_singular(t) for c in all_stems for t in c.split()}
        if grain_entities <= all_tokens:
            return True
        if grain_entities <= {"order", "sale"} and any(
                h in c for c in numeric
                for h in ("sales", "revenue", "amount")):
            return True
        return False
    if len(words) == 1:
        # Single entity noun = distinct count, needs a real column.
        hints = ENTITY_ALIASES.get(words[0]) or \
            ENTITY_ALIASES.get(singulars[0]) or []
        for col in list(prof.id_cols) + list(prof.categorical_cols):
            stem = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
            if singulars[0] in {_singular(t) for t in stem.split()} or \
                    any(h.replace("_", " ") in stem for h in hints):
                return True
    return False


def _explicit_measure_refusal(q: str, prof):
    """Asked-measure phrase with no matching column -> refusal text.

    Covers "total happiness", "average customer satisfaction",
    "median income", "happiness by region", "highest happiness":
    all used to fall back to the default measure's total/average.
    """
    stop = (r"(?=\s+(?:by|for|in|on|per|each|where|when|from|with|"
            r"excluding|except|and|or|vs|versus|between|during|over|"
            r"across|next|last|of)\b|[?.!,;]|$)")
    patterns = [
        r"\b(?:total|sum|average|avg|mean|median|maximum|minimum|max|min)"
        r"\s+(?:of\s+|the\s+)?([a-z][a-z ]{0,40}?)" + stop,
        r"\b(?:highest|lowest|most|least)\s+([a-z][a-z ]{0,40}?)" + stop,
    ]
    for pattern in patterns:
        for m in re.finditer(pattern, q):
            phrase = " ".join(m.group(1).split()[:4]).strip()
            if not phrase or phrase.split()[0] in (
                    "by", "for", "in", "per", "each", "number",
                    "and", "why", "or", "the"):
                continue
            if not _phrase_supported(phrase, prof):
                return phrase
    # "share of sales by region": share is the aggregation, sales is
    # the measure — supported when the measure itself exists.
    m_share = re.search(r"\bshare of\s+([a-z][a-z ]{0,30}?)"
                        r"(?=\s+by\b|[?.]|$)", q)
    if m_share:
        return None if _phrase_supported(m_share.group(1).strip(), prof) \
            else m_share.group(1).strip()
    # Bare measure phrase ("mortality rate" alone) must refuse too,
    # not fall back to the headline total.
    bare = q.strip(" ?.!")
    if 1 <= len(bare.split()) <= 4 and not any(
            w in bare.split() for w in (
                "which", "how", "what", "why", "top", "trend", "by",
                "compare", "predict", "forecast", "report", "show",
                "list", "total", "average", "avg", "mean", "median",
                "latest", "current", "in", "for", "maximum", "minimum",
                "highest", "lowest")):
        if not _phrase_supported(bare, prof):
            return bare
    m = re.match(r"^([a-z][a-z ]{0,40}?)\s+by\s+([a-z][a-z ]{0,30})$", q)
    if m and not any(w in m.group(1) for w in (
            "which", "why", "top", "trend", "compare", "how")):
        breakdown = m.group(2).strip()
        if (_find_column(breakdown, prof.categorical_cols)
                or find_entity_column(breakdown, prof.categorical_cols)) \
                and not _phrase_supported(m.group(1).strip(), prof):
            return m.group(1).strip()
    return None


def unsupported_reason(question: str, df: pd.DataFrame) -> str | None:
    """Refusal text when the question asks for something not in the data.

    Generic guard: an asked entity (salesperson/department/...), an
    asked measure (salary/churn/...), or an asked filter value
    (a named person/place in quotes or after for/in/from) that does
    not exist must be refused, never silently substituted with a
    different column or the grand total.
    """
    prof = profile(df)
    q = normalize_question(question).replace("-", " ")
    measures_text, breakdowns_text = _available_text(df, prof)

    def refuse(what: str) -> str:
        return (f"I can't answer that from this data: {what}. "
                "I won't substitute a different column or the overall "
                f"total. Measures available: {measures_text}. "
                f"Breakdowns available: {breakdowns_text}.")

    # Count of a named entity with no matching id/label column:
    # "how many films?" on a payment table is not 16,049 records.
    _noun, _count_col = _count_entity(question, df, prof)
    _grain_ok = True
    if _noun and _singular(_noun.split()[-1]) in (
            "order", "call", "ticket", "transaction", "sale"):
        _grain_ok = _phrase_supported(_noun, prof)
    if _noun and not _count_col and not _grain_ok:
        return refuse(f"there is no '{_noun}' entity column")
    if _noun and not _count_col and \
            _singular(_noun.split()[-1]) not in _GENERIC_COUNT_NOUNS and \
            not re.search(r"\b(churn|risk|anomal|outlier|fraud|"
                          r"duplicate|missing)\b", _noun) and \
            not re.search(r"\b(unique|distinct)\b", q):
        return refuse(f"there is no '{_noun}' entity column")
    # Exact absent measure phrase ("average rental rate" on rental):
    # refuse before the parser falls back to any available measure.
    for _phrase in ("rental rate", "replacement cost"):
        if re.search(rf"\b{_phrase}\b", q) and not any(
                _phrase.replace(" ", "_") in c.lower()
                or _phrase in c.lower().replace("_", " ")
                for c in prof.numeric_cols):
            return refuse(f"there is no '{_phrase}' measure")
    _asked = _explicit_measure_refusal(q, prof)
    if _asked:
        return refuse(f"there is no '{_asked}' measure")

    # Asked entity with no matching categorical column.
    for alias, hints in sorted(ENTITY_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias == "agent" and "agent" in q and \
                not re.search(r"\b(top|by|which|per|each|unique|distinct)\b"
                              r"[^?]*\bagent\b", q):
            continue  # "ask the agent" is not an entity request
        phrases = [alias] + hints
        if any(re.search(rf"\b{re.escape(p)}s?\b", q) for p in phrases):
            if not any(any(h in c.lower().replace("_", " ") or
                           h in c.lower() for h in hints)
                       for c in prof.categorical_cols):
                # Only refuse when used as a breakdown/entity, not as
                # a passing word ("customer motivation" in advice).
                if re.search(rf"\b(top|by|which|per|each|unique|distinct|"
                             rf"wise|most|least|best|worst)\b[^?]*"
                             rf"\b{re.escape(alias)}s?\b", q) or \
                        re.search(rf"\b{re.escape(alias)}s?\s*-?\s*wise\b", q) or \
                        re.search(rf"\b{re.escape(alias)}s?\b[^?]*"
                                  rf"\b(sold|sales|profit|revenue|orders)\b", q):
                    return refuse(f"there is no '{alias}' column")
    # "by <unknown>" breakdown.
    m = re.search(r"\bby\s+([a-z][a-z_ ]{1,30}?)(?:\?|$|\s+in\s|\s+for\s)", q)
    if m:
        target = m.group(1).strip()
        if target not in ("month", "year", "how much", "itself") and \
                not _find_column(target, prof.categorical_cols) and \
                not _find_column(target, prof.numeric_cols) and \
                not find_entity_column(target, prof.categorical_cols) and \
                target not in ("sales", "profit", "revenue", "quantity",
                               "discount", "orders", "value"):
            return refuse(f"there is no '{target}' column to break down by")
    # Asked measure with no matching numeric column. First remove exact
    # breakdown phrases ("age group", "customer segment") so a word inside
    # a categorical column name is not mistaken for a numeric measure.
    q_measure = q
    for col in sorted(prof.categorical_cols, key=len, reverse=True):
        phrase = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        if phrase:
            q_measure = re.sub(rf"\b{re.escape(phrase)}s?\b", " ", q_measure)
    for word, hints in MEASURE_ALIASES.items():
        if word in ("churn", "attrition") and re.search(
                r"\b(churn|win back|win-back|at risk)\b", q_measure):
            # Churn RISK is a derived customer-analytics route computed
            # from customer+date+value, not a raw measure column. The
            # UI Q&A path (answer_question_smart) used to refuse here
            # before that route ever ran, while the industry panel on
            # the same page showed many high-risk customers.
            continue
        if re.search(rf"\b{word}\b", q_measure):
            if word == "sla" and re.search(
                    r"\b(dropping|dropped|increase|improve|manage|why)\b", q_measure):
                continue  # advice route states the missing column itself
            if word == "cost" and re.search(
                    r"\b(reduce|cut|lower|save|improve|should)\b", q_measure) and \
                    not re.search(r"\b(total|average|median|by|top)\b", q_measure):
                continue
            if not any(any(h.replace("_", " ") in
                           c.lower().replace("_", " ")
                           for h in hints)
                       for c in prof.numeric_cols):
                return refuse(f"there is no '{word}' measure")
    if "margin" in q and not (
            any("profit" in c.lower() for c in prof.numeric_cols) and
            any(h in c.lower() for c in prof.numeric_cols
                for h in ("sales", "revenue", "amount"))):
        return refuse("profit margin needs profit and sales columns")
    # Asked filter value that matches nothing: quoted values, and
    # capitalised names after for/in/from/at (person/place filters).
    include, exclude = _split_filters(question, df, prof)
    matched_texts = {str(v).lower() for v in
                     list(include.values()) + list(exclude.values())}
    known_values = set()
    for col in prof.categorical_cols:
        if df[col].nunique() <= 2000:
            for v in df[col].dropna().unique():
                known_values.add(str(v).strip().lower())
                known_values.add(str(v).strip().split()[0].lower()
                                 if str(v).strip() else "")
    for quoted in re.findall(r"['\"]([^'\"]{2,60})['\"]", question):
        if quoted.strip().lower() not in known_values and \
                quoted.strip().lower() not in q.replace(quoted.lower(), ""):
            return refuse(f"'{quoted.strip()}' is not a value in this data")
    month_words = set(_MONTHS) | {n.title() for n in _MONTHS}
    for m in re.finditer(
            r"\b(?:for|in|from|at)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
            question):
        name = m.group(1).strip()
        low = name.lower()
        if low in known_values or low in matched_texts:
            continue
        if any(w in month_words for w in name.split()):
            continue
        if low in ("the", "total", "sales", "profit", "next", "past",
                   "last", "this", "each", "all"):
            continue
        # Trim trailing words that are column/entity words.
        words = low.split()
        while words and (find_entity_column(" ".join(words),
                                            prof.categorical_cols)
                         or " ".join(words) in ENTITY_ALIASES):
            words.pop()
        if words and " ".join(words) not in known_values:
            return refuse(f"'{' '.join(words)}' is not a value in this data")
    # Date question with no date column.
    if re.search(r"\b(20\d{2}|trend|monthly|forecast|predict|"
                 r"last \d+|past \d+)\b", q) and not prof.date_cols:
        return refuse("there is no date column")
    return None


def parse_question(question: str, df: pd.DataFrame) -> Intent:
    """Turn English/Hinglish wording into a validated Intent.

    The parser only decides what was asked; execute_intent() computes
    the number from the DataFrame, so wording can never invent data.
    """
    prof = profile(df)
    q = normalize_question(question)
    intent = Intent()

    # Aggregation words on word boundaries: "discount" must NOT trigger
    # "count" (dis-count), which used to crash "discount by category".
    for phrase, agg in sorted(AGG_WORDS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            intent.aggregation = agg
            break

    sales_col = next((c for c in prof.numeric_cols
                      if any(h in c.lower() for h in ("sales", "revenue", "amount"))), None)
    profit_col = next((c for c in prof.numeric_cols if "profit" in c.lower()), None)
    qty_col = next((c for c in prof.numeric_cols
                    if any(h in c.lower() for h in ("quantity", "qty", "units"))), None)
    discount_col = next((c for c in prof.numeric_cols if "discount" in c.lower()), None)

    # Unique/distinct count: "how many unique customers by region".
    distinct_match = re.search(
        r"\b(?:unique|distinct)\s+([a-z_ ]+?)(?:\s+by\s+|\s+in\s+|\?|$)", q)
    if distinct_match or re.search(r"\b(unique|distinct)\b", q):
        target = distinct_match.group(1).strip() if distinct_match else ""
        col = (_find_column(target, prof.categorical_cols)
               or find_entity_column(target, prof.categorical_cols)
               or find_entity_column(q, prof.categorical_cols))
        if col:
            intent.aggregation = "nunique"
            intent.distinct_col = col
    # Share %: "share of sales by region", "what percentage of sales
    # is from West" — but not "discount percent"/"accuracy percent".
    if intent.aggregation != "nunique" and re.search(
            r"\b(share|percentage of|percent of|proportion of|% of)\b", q) \
            and "margin" not in q \
            and not re.search(r"\b(discount|accuracy)\s+(percent|percentage)\b", q):
        intent.aggregation = "share"

    # Ratio / count questions first — they change the meaning entirely.
    _count_noun, _count_col = _count_entity(question, df, prof)
    if intent.aggregation in ("nunique", "share"):
        pass
    elif _count_col and _count_noun not in ("records", "rows"):
        intent.aggregation = "nunique"
        intent.distinct_col = _count_col
        intent.count_label = _count_noun.title()
    elif "margin" in q and profit_col and sales_col:
        intent.aggregation = "margin"
        intent.measure, intent.denominator = profit_col, sales_col
    elif re.search(r"\b(per order|average order value|aov)\b", q) and sales_col:
        intent.aggregation = "per_order"
        intent.measure = sales_col
    elif re.search(r"\bper unit\b", q) and qty_col:
        intent.aggregation = "per_unit"
        intent.measure = profit_col if "profit" in q else sales_col
        intent.denominator = qty_col
    elif re.search(r"\b(calls?|call volume)\b", q) and not re.search(
            r"\b(duration|handle|talk|wait|hold|csat|sla|fcr|abandon|"
            r"quality|score|rate|percent|average|avg|median)\b", q):
        # "total calls by channel" / "how many calls": sum the volume
        # column on aggregated agent-day data, count rows on
        # one-row-per-call data. Never average an Index column.
        calls_col = next(
            (c for c in prof.numeric_cols
             if any(h in c.lower() for h in
                    ("calls handled", "calls answered", "calls offered",
                     "total calls", "call volume"))), None)
        if calls_col:
            intent.aggregation = "sum"
            intent.measure = calls_col
        else:
            intent.aggregation = "count"
            intent.measure = pick_measure(df, prof)
    elif re.search(r"\bhow many\s+(employees|patients|students|records|"
                   r"rows|tickets|customers|users|people)\b", q) and \
            not re.search(r"\bby\b", q):
        intent.aggregation = "count"
        intent.measure = pick_measure(df, prof)
    elif re.search(r"\b(orders|order count|how many orders|used most|"
                   r"most orders|number of orders)\b", q) and \
            not re.search(r"\b(sales|profit|revenue|quantity|discount)\b.*\border", q):
        # "orders by segment", "which state has most orders",
        # "which ship mode is used most" count rows, not money.
        if any(w in q for w in ("by ", "most", "how many", "which", "top")):
            intent.aggregation = "count"
            intent.measure = sales_col or pick_measure(df, prof)
    if discount_col and "discount" in q and \
            intent.aggregation in ("sum", "mean", "max", "min"):
        # Discount is a percent: average it, never sum percents.
        # ("highest discount category" = highest AVERAGE discount.)
        intent.aggregation = "mean"
        intent.measure = discount_col
    if intent.aggregation not in ("margin", "per_order", "per_unit", "count",
                                  "nunique") \
            and not (discount_col and "discount" in q and intent.aggregation == "mean"):
        named = _find_column(q, prof.numeric_cols)
        if not named:
            for word, hints in (("profitable", ["profit"]),
                                ("accuracy", ["accuracy", "correct", "rca"]),
                                ("profit", ["profit", "margin"]),
                                ("sales", ["sales", "revenue", "amount"]),
                                ("revenue", ["revenue", "sales", "amount"]),
                                ("discount", ["discount"]),
                                ("salary", ["salary", "pay", "wage"]),
                                ("cost", ["cost"]),
                                ("sla", ["sla"]),
                                ("aht", ["handle time", "aht", "duration"]),
                                ("csat", ["csat", "satisfaction"]),
                                ("fcr", ["fcr"]),
                                ("duration", ["duration", "handle time",
                                              "talk time"]),
                                ("price", ["price"]),
                                ("recovery", ["recovered", "recovery"]),
                                ("pass", ["passed", "pass"]),
                                ("attrition", ["attrition"]),
                                ("fees", ["fees", "fee"]),
                                ("marks", ["marks"]),
                                ("consumption", ["consumption"]),
                                ("attendance", ["attendance"])):
                if re.search(rf"\b{word}\b", q):
                    named = next((c for h in hints
                                  for c in prof.numeric_cols
                                  if h in c.lower()), None)
                    if named:
                        break
        if not named and any(w in q for w in ["units", "quantity", "qty"]):
            named = qty_col
        intent.measure = named or pick_measure(df, prof)
    elif intent.measure is None:
        intent.measure = pick_measure(df, prof)

    # Binary/percent KPI (rca_correct, sla_met, accuracy_pct): a rate
    # is averaged and shown as %, never summed.
    if intent.measure and _is_rate_measure(df, intent.measure) and \
            intent.aggregation in ("sum", "share"):
        if intent.aggregation == "sum":
            intent.aggregation = "mean"

    # Time windows
    if re.search(r"\b(last|previous|past)\s+month\b", q):
        intent.last_n_months = 1
    m = re.search(r"(?:last|past|previous)\s+(\d+)\s*(month|day|year)s?", q)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        intent.last_n_months = n if unit == "month" else (
            max(1, round(n / 30)) if unit == "day" else n * 12)
    intent.date_from, intent.date_to = _parse_date_range(q)
    years = re.findall(r"\b(20\d{2})\b", q)
    if len(set(years)) >= 2 and not intent.date_from:
        # Years the user actually asked to compare — never substitute
        # the latest two years in the file.
        intent.compare_years = tuple(int(y) for y in dict.fromkeys(years))
    elif len(years) == 1 and not intent.last_n_months \
            and not intent.date_from and not intent.date_to:
        intent.year = int(years[0])
    month_names = dict(_MONTHS)
    if not intent.date_from and not intent.date_to:
        for name, num in month_names.items():
            if re.search(rf"\b{name}\b", q):
                intent.month_number = num
                break

    m = re.search(r"top\s+(\d+)", q)
    if m:
        intent.top_n = int(m.group(1))
        if intent.aggregation not in ("count", "margin", "per_order",
                                      "per_unit", "mean", "median",
                                      "share", "nunique"):
            intent.aggregation = "sum"
    if re.search(r"\b(bottom|lowest|least|worst|minimum|min)\b", q):
        intent.ascending = True

    intent.trend = any(w in q for w in
                       ["trend", "over time", "monthly", "by month",
                        "per month", "report"])
    intent.filters, intent.exclude_filters = _split_filters(
        question, df, prof)

    entity = find_entity_column(q, prof.categorical_cols)
    superlative = any(re.search(rf"\b{re.escape(w)}\b", q)
                      for w in SUPERLATIVE_WORDS + WORST_WORDS)
    # "region-wise" / "region wise" / "categorywise" == "by region".
    wise = re.search(r"\b([a-z][a-z_ ]*?)[- ]?wise\b", q)
    if wise:
        target = wise.group(1).strip().split()[-2:]
        for cand in (" ".join(target), target[-1]):
            col = (_find_column(cand, prof.categorical_cols)
                   or find_entity_column(cand, prof.categorical_cols))
            if col:
                intent.group_by = col
                break
    m = re.search(r"\bby\s+([a-z_ ]+)", q)
    if m and not intent.group_by:
        col = _find_column(m.group(1), prof.categorical_cols) or \
            find_entity_column(m.group(1), prof.categorical_cols)
        if col and col not in intent.filters:
            intent.group_by = col
    if entity and entity == intent.distinct_col:
        entity = None
    if intent.aggregation == "count" and not re.search(r"\bby\b", q):
        entity = None  # "how many employees" = total count, not by id
    if not intent.group_by and entity and (
            intent.top_n or superlative
            or intent.aggregation in ("margin", "per_order", "per_unit",
                                      "count", "min", "max", "share")
            or re.search(r"\b(by|which|what)\b", q)):
        intent.group_by = entity
        if superlative and not intent.top_n and intent.aggregation == "sum":
            intent.top_n = 5
    if intent.top_n and not intent.group_by:
        candidates = [c for c in prof.categorical_cols
                      if c not in intent.filters and not is_id_like(c)
                      and 1 < df[c].nunique() <= 100]
        candidates.sort(key=lambda c: (
            0 if c == primary_category(df, prof) else 1))
        if candidates:
            intent.group_by = candidates[0]
    if intent.group_by and intent.group_by in intent.filters and intent.top_n:
        del intent.filters[intent.group_by]
    if intent.group_by and intent.measure and \
            _is_rate_measure(df, intent.measure) and \
            intent.aggregation in ("max", "min", "sum"):
        # "which team has highest accuracy" = highest AVERAGE rate.
        intent.aggregation = "mean"
    return intent


def _apply_filters(df: pd.DataFrame, intent: Intent, prof) -> pd.DataFrame:
    work = df.copy()
    for col, value in intent.filters.items():
        work = work[work[col].isin(value)] if isinstance(value, list) \
            else work[work[col] == value]
    for col, value in intent.exclude_filters.items():
        work = work[~work[col].isin(value)] if isinstance(value, list) \
            else work[work[col] != value]
    if prof.date_cols and (intent.last_n_months or intent.year
                           or intent.month_number or intent.date_from
                           or intent.date_to):
        date_col = prof.date_cols[0]
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.dropna(subset=[date_col])
        if intent.date_from:
            work = work[work[date_col] >= pd.Timestamp(intent.date_from)]
        if intent.date_to:
            # Inclusive end date: whole day/month endpoint included.
            work = work[work[date_col] < pd.Timestamp(intent.date_to)
                        + pd.Timedelta(days=1)]
        if intent.year:
            work = work[work[date_col].dt.year == intent.year]
        if intent.month_number:
            work = work[work[date_col].dt.month == intent.month_number]
        if intent.last_n_months and not work.empty:
            cutoff = work[date_col].max() - pd.DateOffset(
                months=intent.last_n_months)
            work = work[work[date_col] > cutoff]
    return work


def _numeric_col(df: pd.DataFrame, prof, hints: list[str]) -> str | None:
    return next((c for c in prof.numeric_cols
                 if any(h in c.lower() for h in hints)), None)


def evidence_answer(df: pd.DataFrame, group_col: str,
                    measure: str | None = None,
                    ascending: bool = False,
                    aggregation: str = "sum",
                    denominator: str | None = None) -> Answer:
    """'Which X is top/bottom and why' with computed evidence.

    Ranks by the asked measure — sales, profit, margin %, average
    discount, order count or units — and explains the leader with
    orders, quantity, average price, share and profit.
    """
    prof = profile(df)
    measure = measure or pick_measure(df, prof)
    if aggregation in ("sum", "max", "min") and measure:
        # Ranking groups by 'highest sales' means group total/average,
        # not the single largest row in each group.
        if aggregation in ("max", "min"):
            ascending = aggregation == "min"
        aggregation = default_aggregation(df, measure)
    qty_col = _numeric_col(df, prof, ["quantity", "qty", "units"])
    price_col = next((c for c in prof.numeric_cols
                      if "price" in c.lower() and "cost" not in c.lower()),
                     None) or _numeric_col(df, prof, ["price"])
    profit_col = _numeric_col(df, prof, ["profit", "margin"])
    sales_col = next((c for c in prof.numeric_cols
                      if any(h in c.lower()
                             for h in ("sales", "revenue", "amount"))), None)

    work = df[~df[group_col].astype(str).str.strip().str.lower()
              .isin(JUNK_CATEGORY_VALUES)]
    work = work[work[group_col].notna()]
    grouped = work.groupby(group_col)
    _cols_lower = " ".join(str(c).lower() for c in df.columns)
    if "film_id" in _cols_lower or "film id" in _cols_lower:
        count_col = "films"
    elif "order" in _cols_lower or (sales_col and any(
            h in sales_col.lower() for h in ("sales", "revenue"))):
        count_col = "orders"
    elif any(h in _cols_lower for h in ("respondent", "satisfaction",
                                         "nps", "survey", "likert")):
        count_col = "respondents"
    elif any(h in _cols_lower for h in ("call", "aht", "handle time",
                                         "talk time")):
        count_col = "calls"
    else:
        count_col = "records"
    table = pd.DataFrame({count_col: grouped.size()})
    if sales_col:
        table[sales_col] = (grouped[sales_col].agg(aggregation)
                            if aggregation in ("mean", "median")
                            and measure == sales_col
                            else grouped[sales_col].sum())
    if measure and measure not in table.columns:
        if aggregation in ("mean", "median", "max", "min", "last"):
            _work = work
            if aggregation == "last" and prof.date_cols:
                _work = work.copy()
                _work[prof.date_cols[0]] = pd.to_datetime(
                    _work[prof.date_cols[0]], errors="coerce")
                _work = _work.sort_values(prof.date_cols[0])
            table[measure] = _work.groupby(group_col)[measure].agg(
                aggregation)
            if aggregation == "mean":
                _weighted, _w = weighted_mean(_work, measure,
                                              group_by=group_col)
                if _w:
                    table[measure] = _weighted
            if _is_rate_measure(df, measure):
                table[measure] = table[measure] * _rate_scale(df, measure)
        else:
            table[measure] = grouped[measure].sum()
    if qty_col and qty_col not in table.columns:
        table[qty_col] = grouped[qty_col].sum()
    if profit_col and profit_col not in table.columns:
        table[profit_col] = grouped[profit_col].sum()
    if price_col:
        table[f"avg_{price_col}"] = grouped[price_col].mean()

    if aggregation == "count":
        rank_col, rank_label = count_col, count_col
        table["share_pct"] = (table[count_col] / table[count_col].sum()
                              * 100).round(1)
    elif aggregation == "margin" and profit_col and sales_col:
        rank_col, rank_label = "profit_margin_pct", "profit margin"
        table[rank_col] = (table[profit_col]
                           / table[sales_col].replace(0, pd.NA) * 100)
        _sales_total = float(table[sales_col].sum())
        table["share_pct"] = (table[sales_col] / _sales_total * 100).round(1) \
            if _sales_total else pd.NA
    elif aggregation == "per_order" and sales_col:
        rank_col, rank_label = "avg_order_value", "average order value"
        table[rank_col] = table[sales_col] / table[count_col]
        table["share_pct"] = pd.NA
    elif aggregation == "per_unit" and measure and qty_col:
        rank_col = f"{measure}_per_unit"
        rank_label = f"{pretty_label(measure)} per unit"
        table[rank_col] = table[measure] / table[qty_col].replace(0, pd.NA)
        table["share_pct"] = pd.NA
    else:
        rank_col = measure or count_col
        rank_label = pretty_label(rank_col)
        total = float(table[rank_col].sum()) or 1.0
        table["share_pct"] = (table[rank_col] / total * 100).round(1) \
            if aggregation == "sum" else pd.NA
        if aggregation in ("mean", "median", "max", "min", "last"):
            rank_label = (f"{'average' if aggregation == 'mean' else aggregation} "
                          f"{rank_label}")
    if sales_col:
        table["avg_order_value"] = (table[sales_col]
                                    / table[count_col]).round(2)
    table = table.sort_values(rank_col, ascending=ascending).reset_index()
    for col in table.columns:
        if col != group_col:
            table[col] = pd.to_numeric(table[col], errors="coerce").round(2)

    leader = table.iloc[0]
    rank_word = "lowest" if ascending else "top"
    _is_pct = aggregation == "margin" or (
        aggregation in ("mean", "median") and measure
        and _is_rate_measure(df, measure))
    value_text = (f"{leader[rank_col]:.1f}%" if _is_pct
                  else _money_fmt(df, rank_col, leader[rank_col]))
    share_text = (f" ({leader['share_pct']:.1f}% share)"
                  if pd.notna(leader.get("share_pct"))
                  and aggregation == "sum" else "")
    parts = [f"'{leader[group_col]}' is the {rank_word} "
             f"{pretty_label(group_col)} by {rank_label}: "
             f"{value_text}{share_text}."]
    reasons = [f"{format_number(leader[count_col])} {count_col}"]
    if qty_col and qty_col in table.columns:
        reasons.append(f"{format_number(leader[qty_col])} "
                       f"{pretty_label(qty_col).lower()}")
    if sales_col and sales_col in table.columns:
        reasons.append(f"{pretty_label(sales_col)} "
                       f"{_money_fmt(df, sales_col, leader[sales_col])}")
    if price_col and f"avg_{price_col}" in table.columns:
        reasons.append(f"average {pretty_label(price_col).lower()} "
                       f"{format_number(leader[f'avg_{price_col}'])}")
    if "avg_order_value" in table.columns:
        reasons.append(f"average order value "
                       f"{_money_fmt(df, 'avg_order_value', leader['avg_order_value'])}")
    if profit_col and profit_col in table.columns:
        reasons.append(f"{pretty_label(profit_col).lower()} "
                       f"{_money_fmt(df, profit_col, leader[profit_col])}")
    parts.append("Why (evidence from the data): " + ", ".join(reasons) + ".")
    if qty_col and qty_col in table.columns and rank_col != qty_col:
        qty_leader = table.loc[table[qty_col].idxmax()]
        if qty_leader[group_col] != leader[group_col]:
            parts.append(
                f"By {pretty_label(qty_col).lower()} alone, "
                f"'{qty_leader[group_col]}' leads with "
                f"{format_number(qty_leader[qty_col])} units — volume "
                "and value leaders are different, so check both.")
        else:
            parts.append(f"It also leads by "
                         f"{pretty_label(qty_col).lower()} "
                         f"({format_number(leader[qty_col])} units), so "
                         "it wins on both volume and value.")
    if len(table) > 1:
        runner = table.iloc[1]
        runner_text = (f"{runner[rank_col]:.1f}%" if _is_pct
                       else _money_fmt(df, rank_col, runner[rank_col]))
        parts.append(f"Next is '{runner[group_col]}' at {runner_text}.")
    parts.append("Note: this shows drivers in the data; it cannot "
                 "prove why people behaved that way.")
    intent = Intent(aggregation="evidence", measure=measure,
                    group_by=group_col, ascending=ascending,
                    denominator=denominator)
    if "share_pct" in table.columns and table["share_pct"].isna().all():
        table = table.drop(columns=["share_pct"])
    head = table.head(15)
    return Answer(" ".join(parts), head,
                  {"type": "bar", "x": group_col, "y": rank_col,
                   "purpose": ("share" if aggregation in ("sum", "count")
                               else "ranking"),
                   "title": f"{rank_label} by {pretty_label(group_col)}"},
                  intent, bullets=parts, chart_table=table.head(10))


def _sla_answer(df: pd.DataFrame) -> Answer:
    """SLA dropping -> current level, monthly trend chart, manage steps."""
    prof = profile(df)
    sla_col = next((c for c in df.columns if "sla" in c.lower()), None)
    rca = _kpi_drop_rca(df)
    steps = [
        "Work the segment causing most of the SLA drop first (RCA "
        "breakdown below) instead of spreading effort everywhere.",
        "Daily SLA board: list tickets/orders at risk of breaching "
        "today, with one named owner each; review every morning.",
        "Prioritise the breaching category in the queue and add "
        "capacity there before adding general staff.",
        "Tag every breach reason weekly (waiting on customer, missing "
        "info, handoff delay, tool issue) and fix the top repeat cause.",
        "Track SLA % weekly; escalate if it falls two weeks in a row, "
        "and report recovered SLA with the same chart.",
    ]
    bullets, table, chart = [], pd.DataFrame(), {"type": "none"}
    if rca.get("ok"):
        bullets.append(rca["summary"])
        bullets.extend(rca["reasons"][:3])
        top = rca.get("top_contributor")
        if top:
            table = rca["dimensions"][top["dimension"]]
            chart = {"type": "bar", "x": "segment",
                     "y": "contribution_points",
                     "title": f"Contribution to {rca['kpi']} change by "
                              f"{top['dimension']}"}
    elif sla_col and prof.date_cols:
        work = df.copy()
        work[prof.date_cols[0]] = pd.to_datetime(
            work[prof.date_cols[0]], errors="coerce")
        numeric = pd.to_numeric(work[sla_col], errors="coerce")
        if numeric.notna().mean() < 0.5:  # met/breached style text
            numeric = work[sla_col].astype(str).str.lower().isin(
                ["met", "within_sla", "yes", "pass", "ok", "1", "true"]
            ).astype(float)
        work["_sla"] = numeric * (100 if numeric.max() <= 1 else 1)
        monthly = work.groupby(
            pd.Grouper(key=prof.date_cols[0], freq="ME"))["_sla"].mean()
        table = monthly.reset_index().rename(columns={"_sla": "sla_pct"})
        table[prof.date_cols[0]] = table[prof.date_cols[0]].dt.strftime("%Y-%m")
        if len(table) >= 2:
            bullets.append(
                f"SLA moved from {table['sla_pct'].iloc[-2]:.1f}% "
                f"({table[prof.date_cols[0]].iloc[-2]}) to "
                f"{table['sla_pct'].iloc[-1]:.1f}% "
                f"({table[prof.date_cols[0]].iloc[-1]}).")
        chart = {"type": "line", "x": prof.date_cols[0], "y": "sla_pct",
                 "title": "Monthly SLA %"}
    else:
        bullets.append("No SLA column found in this file, so SLA level "
                       "cannot be computed from the data; the management "
                       "steps below still apply once SLA data is added.")
    bullets.append("How to increase and manage SLA:")
    bullets.extend(f"{i + 1}. {step}" for i, step in enumerate(steps))
    intent = Intent(aggregation="sla_advice", measure=sla_col)
    return Answer(" ".join(bullets), table, chart, intent,
                  bullets=bullets, chart_table=table)




def _mentioned_measures(question: str, df: pd.DataFrame, prof) -> list[str]:
    """Numeric measures named in the question, in mention order.

    Multi-part compare ("compare sales and profit 2022 vs 2023")
    must answer BOTH measures, not silently drop the second.
    """
    q = normalize_question(question).replace("-", " ")
    found = []
    aliases = [("sales", ["sales", "revenue", "amount"]),
               ("revenue", ["revenue", "sales", "amount"]),
               ("profit", ["profit"]), ("quantity", ["quantity", "qty", "units"]),
               ("units", ["units", "quantity", "qty"]),
               ("discount", ["discount"]), ("cost", ["cost"]),
               ("price", ["price"]), ("salary", ["salary", "pay"]),
               ("fees", ["fees", "fee"]), ("marks", ["marks", "score"])]
    for word, hints in aliases:
        m = re.search(rf"\b{word}\b", q)
        if m:
            col = next((c for h in hints for c in prof.numeric_cols
                        if h in c.lower()), None)
            if col and col not in [c for _, c in found]:
                found.append((m.start(), col))
    for col in prof.numeric_cols:
        name = re.sub(r"[^a-z0-9]+", " ", col.lower()).strip()
        # skip derived marker words; exact multiword names only
        if len(name.split()) >= 2:
            m = re.search(rf"\b{re.escape(name)}\b", q)
            if m and col not in [c for _, c in found]:
                found.append((m.start(), col))
    return [c for _, c in sorted(found)]


def _is_hinglish(question: str) -> bool:
    q = f" {question.lower()} "
    return bool(re.search(
        r"\b(badhi|badha|badhe|mukable|muqable|pichhle|pichle|kitna|"
        r"kitni|kitne|saal|batao|dikhao|bikri|munafa|kyun|kaun)\b", q)
        or re.search(r"[\u0900-\u097f]", question))


def _growth_answer(question: str, df: pd.DataFrame) -> Answer:
    """Year comparison / which group grew most (latest vs previous year).

    Chronological always: "2023 me sales kitni badhi 2022 ke mukable"
    compares 2022 -> 2023 (positive growth), never reversed by the
    order years happen to be mentioned. Multi-measure compares
    answer every named measure. Hinglish questions get a Hinglish
    headline.
    """
    prof = profile(df)
    intent = parse_question(question, df)
    measures = _mentioned_measures(question, df, prof)
    measure = measures[0] if measures else (intent.measure or pick_measure(df, prof))
    if measure not in measures:
        measures = [measure] + measures
    date_col = prof.date_cols[0]
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    work["_year"] = work[date_col].dt.year
    years = sorted(int(y) for y in work["_year"].unique())
    hinglish = _is_hinglish(question)
    if len(years) < 2:
        text = (f"Only one year ({years[0] if years else 'none'}) is in "
                "the data, so year growth cannot be compared.")
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      bullets=[text])
    asked = list(dict.fromkeys(
        int(y) for y in re.findall(r"\b(20\d{2})\b", question)))
    if len(asked) >= 2:
        missing = [y for y in asked if y not in years]
        if missing:
            text = (f"I can't compare {asked}: year(s) {missing} are not "
                    f"in this data (available years: {years}). "
                    "I won't substitute different years.")
            return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                          bullets=[text])
        prev_y, cur_y = min(asked), max(asked)
    else:
        prev_y, cur_y = years[-2], years[-1]
    _inc, _exc = _split_filters(question, df, prof)
    for _c, _v in _inc.items():
        work = work[work[_c].isin(_v)] if isinstance(_v, list) \
            else work[work[_c] == _v]
    for _c, _v in _exc.items():
        work = work[~work[_c].isin(_v)] if isinstance(_v, list) \
            else work[work[_c] != _v]

    def agg_for(col):
        return "mean" if (_is_rate_measure(df, col)
                          or "discount" in col.lower()) else "sum"

    def scale_for(col):
        return _rate_scale(df, col) if agg_for(col) == "mean" else 1.0

    def fmt_for(col, v):
        return (f"{float(v):.1f}%" if agg_for(col) == "mean"
                and _is_rate_measure(df, col) else format_number(v))

    def total_for(col, year):
        part = work[work["_year"] == year][col]
        return float(getattr(part, agg_for(col))() * scale_for(col)) \
            if len(part) else 0.0

    def headline(col):
        prev_v, cur_v = total_for(col, prev_y), total_for(col, cur_y)
        change = (cur_v - prev_v) / abs(prev_v) * 100 if prev_v else 0.0
        label = pretty_label(col)
        if hinglish:
            word = "badha" if change > 0 else "kam hua" if change < 0 else "same raha"
            return (f"{label} {prev_y} me {fmt_for(col, prev_v)} tha, "
                    f"{cur_y} me {fmt_for(col, cur_v)} ho gaya "
                    f"({change:+.1f}% {word}).")
        return (f"{label}: {fmt_for(col, prev_v)} in {prev_y} → "
                f"{fmt_for(col, cur_v)} in {cur_y} ({change:+.1f}%).")

    entity = find_entity_column(normalize_question(question),
                                prof.categorical_cols)
    if entity and entity not in prof.id_cols and \
            re.search(r"\b(by|which|per|each)\b|wise\b",
                      normalize_question(question)):
        table = None
        for col in measures:
            prev = work[work["_year"] == prev_y].groupby(entity)[col] \
                .agg(agg_for(col)) * scale_for(col)
            cur = work[work["_year"] == cur_y].groupby(entity)[col] \
                .agg(agg_for(col)) * scale_for(col)
            part = pd.DataFrame({
                f"{pretty_label(col)} {prev_y}": prev,
                f"{pretty_label(col)} {cur_y}": cur}).fillna(0)
            part[f"{pretty_label(col)} change"] = \
                part[f"{pretty_label(col)} {cur_y}"] - part[f"{pretty_label(col)} {prev_y}"]
            part[f"{pretty_label(col)} growth %"] = (
                part[f"{pretty_label(col)} change"]
                / part[f"{pretty_label(col)} {prev_y}"].replace(0, pd.NA)
                * 100).round(1)
            table = part if table is None else table.join(part, how="outer")
        table = table.fillna(0).reset_index()
        first_change = f"{pretty_label(measure)} change"
        table = table.sort_values(first_change, ascending=False)
        leader = table.iloc[0]
        bullets = [headline(col) for col in measures]
        if hinglish:
            bullets.append(
                f"{pretty_label(entity)} me sabse zyada growth "
                f"'{leader[entity]}' ki hai ({pretty_label(measure)} "
                f"{format_number(leader[first_change])} change, "
                f"{prev_y} se {cur_y}). Poori table neeche hai.")
        else:
            bullets.append(
                f"By {pretty_label(entity)}, '{leader[entity]}' grew "
                f"most in {pretty_label(measure)} "
                f"({format_number(leader[first_change])} change, "
                f"{prev_y}→{cur_y}); full table below.")
        chart_table = table.head(10).rename(columns={first_change: "value"})
        return Answer(" ".join(bullets), table.head(15),
                      {"type": "bar", "x": entity, "y": "value",
                       "title": f"{pretty_label(measure)} change "
                                f"{prev_y}→{cur_y} by {pretty_label(entity)}"},
                      intent, bullets=bullets, chart_table=chart_table)

    if len(measures) >= 2:
        rows = []
        for col in measures:
            prev_v, cur_v = total_for(col, prev_y), total_for(col, cur_y)
            rows.append({
                "measure": pretty_label(col), str(prev_y): round(prev_v, 1),
                str(cur_y): round(cur_v, 1),
                "change": round(cur_v - prev_v, 1),
                "growth_pct": round((cur_v - prev_v) / abs(prev_v) * 100, 1)
                if prev_v else 0.0})
        table = pd.DataFrame(rows)
        bullets = [headline(col) for col in measures]
        return Answer(" ".join(bullets), table,
                      {"type": "bar", "x": "measure",
                       "y": [str(prev_y), str(cur_y)],
                       "title": f"{prev_y} vs {cur_y} by measure"},
                      intent, bullets=bullets, chart_table=table)

    _agg, _scale = agg_for(measure), scale_for(measure)
    yearly = (work.groupby("_year")[measure].agg(_agg) * _scale).reset_index()
    yearly.columns = ["year", "value"]
    yearly["growth_pct"] = yearly["value"].pct_change().mul(100).round(1)
    bullets = [headline(measure)]
    _yoy = growth_summary(df, measure=measure)
    _offsets = _yoy.get("category_offsets") or []
    if _offsets:
        _pos = [o for o in _offsets if o["change"] > 0]
        _neg = [o for o in _offsets if o["change"] < 0]
        _parts = []
        if _pos:
            _parts.append("growth from " + ", ".join(
                f"{o['category']} +{format_number(o['change'])}" for o in _pos))
        if _neg:
            _parts.append("offset by " + ", ".join(
                f"{o['category']} {format_number(o['change'])}" for o in _neg))
        if _parts:
            bullets.append("Category offset (latest 12 months vs prior "
                           "12): " + "; ".join(_parts) + ".")
    # Year as text so the chart is categorical bars labelled 2022,
    # 2023 — not a numeric axis with fractional year ticks.
    yearly["year"] = yearly["year"].astype(str)
    return Answer(" ".join(bullets), yearly,
                  {"type": "bar", "x": "year", "y": "value",
                   "title": f"{pretty_label(measure)} by year"},
                  intent, bullets=bullets, chart_table=yearly)


def _loss_answer(question: str, df: pd.DataFrame) -> Answer:
    """Loss-making groups: negative total profit, honestly reported."""
    prof = profile(df)
    profit = next((c for c in prof.numeric_cols if "profit" in c.lower()), None)
    intent = parse_question(question, df)
    if not profit:
        text = "No profit column in this file, so loss-making groups cannot be identified."
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      bullets=[text])
    entity = find_entity_column(normalize_question(question),
                                prof.categorical_cols) \
        or primary_category(df, prof)
    grouped = df.groupby(entity)[profit].sum().sort_values()
    losses = grouped[grouped < 0]
    table = grouped.reset_index().rename(columns={profit: "value"})
    if losses.empty:
        worst = grouped.index[0]
        bullets = [f"No {pretty_label(entity)} group is loss-making in "
                   f"total: even the lowest, '{worst}', made "
                   f"{format_number(grouped.iloc[0])} "
                   f"{pretty_label(profit).lower()}.",
                   "Individual orders can still lose money — check the "
                   "anomaly/advanced section for unusual rows."]
    else:
        bullets = [f"{len(losses)} {pretty_label(entity)} group(s) lost "
                   f"money in total: " + ", ".join(
                       f"'{k}' ({format_number(v)})"
                       for k, v in losses.items()) + "."]
    return Answer(" ".join(bullets), table.head(15),
                  {"type": "bar", "x": entity, "y": "value",
                   "title": f"{pretty_label(profit)} by {pretty_label(entity)}"},
                  intent, bullets=bullets, chart_table=table.head(10))



def _churn_answer(question: str, df: pd.DataFrame) -> Answer:
    """Churn-risk Q&A from customer analytics, not a missing measure."""
    from src.customer_analytics import churn_risk
    result = churn_risk(df, top_n=50)
    intent = Intent(aggregation="churn_risk")
    if not result.get("ok"):
        text = ("Churn risk cannot be computed from this data: "
                + result.get("reason", "customer/date columns missing."))
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      bullets=[text])
    table = result["table"]
    q = normalize_question(question)
    bullets = [result["summary"], result["limits"]]
    # "churn risk by segment/region": aggregate the scored customers
    # back to that breakdown when it exists; refuse only that part.
    entity = find_entity_column(q, profile(df).categorical_cols)
    _by = re.search(r"\bby\s+([a-z_ ]+?)(?:\?|$)", q)
    if _by and (not entity or entity == result.get("entity")):
        bullets.append(
            f"There is no '{_by.group(1).strip()}' column in this data, "
            "so I cannot break churn risk down by it; the table below "
            "is the overall high-risk list, not a substituted breakdown.")
    if entity and entity != result.get("entity") and \
            re.search(r"\bby\b", q):
        scored = result["all_customers"].copy()
        # Map masked customer back is unsafe; group from source rows:
        # count distinct entities per breakdown + high-risk share via
        # entity-level max score merged on the raw entity column.
        ent = result["entity"]
        raw = df[[ent, entity]].drop_duplicates()
        # all_customers customer may be masked email; match only when
        # unmasked, otherwise report overall table honestly.
        merged = raw.merge(scored, left_on=ent, right_on="customer",
                           how="inner")
        if len(merged):
            grouped = merged.groupby(entity).agg(
                customers=("customer", "nunique"),
                high_risk=("risk_band", lambda v: int((v == "High").sum())),
                avg_score=("churn_risk_score", "mean"),
                value_at_risk=("monetary", "sum")).reset_index()
            grouped["high_risk_pct"] = (
                grouped["high_risk"] / grouped["customers"] * 100).round(1)
            grouped = grouped.sort_values("high_risk_pct", ascending=False)
            bullets.append(
                f"By {pretty_label(entity)}, '{grouped.iloc[0][entity]}' "
                f"has the highest high-risk share "
                f"({grouped.iloc[0]['high_risk_pct']:.1f}%).")
            return Answer(" ".join(bullets), grouped,
                          {"type": "bar", "x": entity, "y": "high_risk_pct",
                           "title": f"High churn-risk % by {pretty_label(entity)}"},
                          intent, bullets=bullets, chart_table=grouped)
        bullets.append(
            f"I could not safely map scored customers to "
            f"{pretty_label(entity)} (masked IDs), so the table is the "
            "overall high-risk list, not a substituted breakdown.")
    if "high" in q:
        table = table[table["risk_band"] == "High"]
        if table.empty:
            bullets.append("No customer is in the High band right now.")
    return Answer(" ".join(bullets), table.head(15),
                  {"type": "bar", "x": "customer", "y": "churn_risk_score",
                   "title": "Churn risk score by customer"},
                  intent, bullets=bullets, chart_table=table.head(10))


def _value_compare_answer(question: str, df: pd.DataFrame):
    """Compare two category VALUES (Technology vs Furniture).

    Returns None when this is not a value compare. Missing values are
    refused by name instead of misrouting to a year comparison.
    """
    q = normalize_question(question)
    m = re.search(r"compare\s+(.+?)\s+(?:vs|versus|and)\s+(.+?)"
                  r"(?:\s+on\s+|\s+by\s+|,| then |\?|$)", q)
    if not m or re.search(r"\b20\d{2}\b", q):
        return None
    left, right = m.group(1).strip(), m.group(2).strip()
    # Measure words are not values ("compare sales and profit").
    measure_words = {"sales", "profit", "revenue", "quantity", "margin",
                     "discount", "cost", "price"}
    if left in measure_words or right in measure_words:
        return None
    prof = profile(df)
    found = {}
    for col in prof.categorical_cols:
        if col in prof.id_cols or df[col].nunique() > 200:
            continue
        values = {str(v).strip().lower(): v
                  for v in df[col].dropna().unique()}
        if left in values and right in values:
            found = {left: (col, values[left]), right: (col, values[right])}
            break
    intent = Intent(aggregation="value_compare")
    if not found:
        text = (f"I can't compare '{left}' vs '{right}': those values "
                "do not both appear in one breakdown column in this "
                "data. I won't substitute a year or overall comparison.")
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      bullets=[text])
    col = found[left][0]
    measures = _mentioned_measures(question, df, prof)
    if not measures:
        measures = [pick_measure(df, prof)]
    rows, bullets = [], []
    sales_col = next((c for c in prof.numeric_cols
                      if any(h in c.lower() for h in
                             ("sales", "revenue", "amount"))), None)
    profit_col = next((c for c in prof.numeric_cols
                       if "profit" in c.lower()), None)
    for name in (left, right):
        part = df[df[col] == found[name][1]]
        row = {col: found[name][1], "records": len(part)}
        for measure in measures:
            row[pretty_label(measure)] = round(float(part[measure].sum()), 2)
        if "margin" in q and sales_col and profit_col \
                and float(part[sales_col].sum()):
            row["Margin %"] = round(
                float(part[profit_col].sum())
                / float(part[sales_col].sum()) * 100, 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    for measure in measures:
        label = pretty_label(measure)
        winner = table.loc[table[label].idxmax(), col]
        bullets.append(f"{label}: " + " vs ".join(
            f"{r[col]} {format_number(r[label])}" for r in rows)
            + f" — '{winner}' is ahead.")
    if "Margin %" in table.columns:
        winner = table.loc[table["Margin %"].idxmax(), col]
        bullets.append("Margin %: " + " vs ".join(
            f"{r[col]} {r['Margin %']:.1f}%" for r in rows)
            + f" — '{winner}' is more efficient.")
    if re.search(r"\b(prioritize|prioritise|priority|focus|recommend)\b", q):
        # Priority = protect the bigger profit pool, fix weaker margin.
        key = (pretty_label(profit_col) if profit_col
               and pretty_label(profit_col) in table.columns
               else pretty_label(measures[0]))
        leader = table.loc[table[key].idxmax(), col]
        other = [r[col] for r in rows if r[col] != leader][0]
        bullets.append(
            f"Prioritize: protect '{leader}' first (bigger {key} pool); "
            f"run a focused margin/volume fix on '{other}' second, "
            "instead of spreading effort evenly.")
    chart_y = pretty_label(measures[0])
    return Answer(" ".join(bullets), table,
                  {"type": "bar", "x": col, "y": chart_y,
                   "title": f"{chart_y}: {left} vs {right}"},
                  intent, bullets=bullets, chart_table=table)


def split_question_clauses(question: str) -> list[str]:
    """Split a multi-part question/goal into answerable clauses.

    "which region has highest sales and why, and predict next 3
    months" -> ["which region has highest sales and why",
    "predict next 3 months"]. The "and why" stays with its clause;
    forecast/churn/action clauses split off. Shared by Q&A and the
    planner so both UI paths answer every part, not just forecast.
    """
    q = normalize_question(question).strip(" ?")
    parts = [p.strip(" ,?") for p in re.split(
        r"\s+and\s+then\s+|\s*;\s*|\s*,?\s+and\s+(?=(?:predict|"
        r"forecast|churn|how many .*churn|which customers|root cause|"
        r"what (?:to do|should)|recommend|total|average|avg|median|top|"
        r"sales|profit|revenue|quantity|discount|how many|how much)\b)",
        q) if p.strip(" ,?")]
    # Trailing fragments ("... and how much?") refer to the previous
    # clause; splitting them creates an empty duplicate answer row.
    merged = []
    for part in parts:
        if merged and (part in ("how much", "how many", "why", "what")
                       or len(part.split()) <= 1):
            merged[-1] = f"{merged[-1]} and {part}"
        else:
            merged.append(part)
    return merged


def _multi_part_answer(question: str, df: pd.DataFrame):
    """Answer every clause, including forecast/churn clauses.

    'total sales and total profit', 'sales by region and profit by
    category', 'which region has highest sales and why, and predict
    next 3 months'. A clause that cannot be answered is named as
    unanswered; answerable clauses still return numbers.
    """
    q = normalize_question(question)
    parts = split_question_clauses(question)
    if len(parts) < 2:
        return None
    # A pure value-compare ("compare A vs B on sales and profit")
    # is one question, not two clauses.
    if _value_compare_answer(question, df) is not None and not any(
            w in q for w in ("predict", "forecast", "churn")):
        return None
    # Year/measure compare is one question ("compare sales and
    # profit 2022 vs 2023"), not separate total clauses.
    if any(w in q for w in ("compare", "versus", " vs ")) and not any(
            w in q for w in ("predict", "forecast", "churn")):
        return None
    answers, bullets, tables = [], [], []
    for part in parts:
        ans = _answer_question_inner(part, df)
        answers.append(ans)
        bullets.extend(ans.bullets or [ans.text])
        if ans.table is not None and not ans.table.empty:
            t = ans.table.copy()
            t.insert(0, "question_part", part)
            tables.append(t)
    table = pd.concat(tables, ignore_index=True, sort=False) \
        if tables else pd.DataFrame()
    if not table.empty:
        table = table.dropna(axis=1, how="all")
    first_chart = next((a for a in answers
                        if a.chart.get("type") in ("bar", "line")), None)
    return Answer(" ".join(bullets), table,
                  first_chart.chart if first_chart else {"type": "none"},
                  Intent(aggregation="multi_part"), bullets=bullets,
                  chart_table=(first_chart.chart_table
                               if first_chart else pd.DataFrame()))


def _call_center_answer(question: str, df: pd.DataFrame):
    """Exact ops answers from count reconciliation, not substitution.

    Answer/abandonment rates derive from Answered/Abandoned over
    Incoming; service level weights by incoming; answer-speed/talk
    weight by answered; waiting weights by incoming.
    """
    q = normalize_question(question)
    ops = call_center_metrics(df)
    if not ops.get("ok"):
        return None
    def answer(label, value, formula, percent=False, measure=None):
        shown = f"{value:.1f}%" if percent else format_number(value)
        text = f"{label}: {shown} ({formula})."
        table = pd.DataFrame([{"metric": label,
                               "value": round(float(value), 2),
                               "rows": len(df)}])
        return Answer(text, table, {"type": "none"},
                      Intent(aggregation="call_center", measure=measure),
                      bullets=[text])
    if "abandonment" in q or "abandon rate" in q or \
            "abandoned rate" in q:
        return answer(
            "Abandonment Rate", ops["abandonment_rate_pct"],
            f"Abandoned / Incoming = {format_number(ops['abandoned'])} / "
            f"{format_number(ops['incoming'])}", percent=True,
            measure=ops.get("abandoned_col"))
    if "answer rate" in q or "answered rate" in q:
        return answer(
            "Answer Rate", ops["answer_rate_pct"],
            f"Answered / Incoming = {format_number(ops['answered'])} / "
            f"{format_number(ops['incoming'])}", percent=True,
            measure=ops.get("answered_col"))
    if "service level" in q and ops.get("service_level_pct") is not None:
        return answer(
            "Service Level", ops["service_level_pct"],
            "weighted by " + pretty_label(ops.get("service_level_weight")),
            percent=True, measure=ops.get("service_level_col"))
    for phrase, key in (("answer speed", "answer_speed"),
                        ("speed of answer", "answer_speed"),
                        ("talk duration", "talk_duration"),
                        ("talk time", "talk_duration"),
                        ("waiting time", "waiting_time"),
                        ("wait time", "waiting_time"),
                        ("handle time", "handle_time")):
        if phrase in q and ops.get(key) is not None:
            col = ops[key + "_col"]
            label = "Weighted average " + pretty_label(col).replace(
                " (AVG)", "")
            return answer(
                label, ops[key],
                f"from {format_number(len(df))} rows, weighted by "
                + pretty_label(ops.get(key + "_weight")), measure=col)
    for phrase, key in (("incoming calls", "incoming"),
                        ("answered calls", "answered"),
                        ("abandoned calls", "abandoned"),
                        ("offered calls", "incoming"),
                        ("handled calls", "answered")):
        if phrase in q and ops.get(key) is not None and \
                not re.search(r"\bby\b", q):
            return answer(
                f"Total {pretty_label(ops[key + '_col'])}", ops[key],
                f"exact total from {format_number(len(df))} rows"
                + ("; Incoming = Answered + Abandoned"
                   if not ops.get("reconciliation_diff") else
                   f"; reconciliation gap {format_number(ops['reconciliation_diff'])} "
                   "vs Answered + Abandoned (other outcomes)"),
                measure=ops.get(key + "_col"))
    return None

def _answer_question_inner(question: str, df: pd.DataFrame) -> Answer:
    q = normalize_question(question)
    _mp = _multi_part_answer(question, df)
    if _mp is not None:
        return _mp
    if "churn" in q or "win back" in q or "win-back" in q:
        return _churn_answer(question, df)
    # Refuse unsupported entity/measure/filter BEFORE domain/call-center
    # summaries, otherwise an absent measure (dividend yield) can be
    # silently substituted with a domain headline (latest close).
    refusal = unsupported_reason(question, df)
    if refusal:
        return Answer(refusal, pd.DataFrame(), {"type": "none"},
                      Intent(aggregation="unsupported"),
                      bullets=[refusal])
    try:
        from src.domain_analytics import domain_answer
        _domain = domain_answer(question, df)
    except Exception:
        _domain = None
    if _domain is not None:
        return Answer(_domain["text"], _domain["table"],
                      {"type": "none"},
                      Intent(aggregation="domain"),
                      bullets=[_domain["text"]])
    _vc = _value_compare_answer(question, df)
    if _vc is not None:
        return _vc
    _ops_ans = None if is_forecast_question(q) else _call_center_answer(question, df)
    if _ops_ans is not None:
        return _ops_ans
    # KPI drop root-cause question, e.g. "why did RCA drop from 97 to 90?"
    if any(w in q for w in ["root cause", "rca drop", "why did", "kpi drop",
                            "accuracy drop", "drop reason", "gir gaya", "kyun gira"]):
        rca = _kpi_drop_rca(df)
        intent = Intent(aggregation="kpi_rca", measure=rca.get("kpi"))
        if not rca.get("ok"):
            return Answer(rca["reason"], pd.DataFrame(), {"type": "none"}, intent)
        top = rca["top_contributor"]
        table = rca["dimensions"][top["dimension"]] if top else pd.DataFrame()
        text = (rca["summary"] + " Reasons: " + " ".join(rca["reasons"]) +
                " Steps to prevent next month: " + " ".join(rca["steps"]) +
                " Limit: " + rca["limits"])
        return Answer(text, table,
                      {"type": "bar", "x": "segment", "y": "contribution_points",
                       "title": f"Contribution to {rca['kpi']} change by {top['dimension']}"}
                      if top else {"type": "none"}, intent)

    # SLA advice: "SLA is dropping, how to increase / manage it?"
    # Plain numbers ("total sla_met", "sla by team") are data
    # questions and fall through to the executor as a rate %.
    if "sla" in q and re.search(
            r"\b(dropping|dropped|increase|improve|manage|why|how|"
            r"steps|fix|raise)\b", q):
        return _sla_answer(df)
    prof0 = profile(df)
    # Year comparison / growth questions
    _asked_years = list(dict.fromkeys(re.findall(r"\b(20\d{2})\b", q)))
    if prof0.date_cols and not (is_forecast_question(q)
                                and "next year" in q) and (
            (any(w in q for w in ("growth", "grew", "year over year",
                                  "yoy"))
             or (any(w in q for w in ("compare", "compared to",
                                      "versus", " vs ", "by year"))
                 and (len(_asked_years) >= 1 or "year" in q
                      or "last year" in q)))
            or len(_asked_years) >= 2):
        return _growth_answer(question, df)
    # Loss-making / negative profit groups
    if any(w in q for w in ("loss", "negative profit", "losing")) \
            and not is_forecast_question(q):
        return _loss_answer(question, df)
    # Unsupported / gibberish: clarify instead of inventing a total.
    _known = ("sales", "revenue", "profit", "margin", "discount",
              "quantity", "units", "order", "total", "average", "avg",
              "top", "most", "least", "highest", "lowest", "best",
              "worst", "trend", "monthly", "predict", "forecast",
              "maximum", "minimum", "max", "min",
              "why", "recommend", "drop", "report", "by ", "which",
              "how many", "how much", "compare", "growth", "median",
              "unique", "distinct", "share", "percentage", "wise", "year",
              "next", "future", "aht", "csat", "sla", "fcr",
              "duration", "calls", "handle time", "abandon",
              "occupancy", "response time", "answer speed",
              "service level", "waiting", "talk", "rate",
              "excluding", "except", "between", "latest", "current")
    if not any(w in q for w in _known) and \
            not _find_column(q, prof0.numeric_cols) and \
            not find_entity_column(q, prof0.categorical_cols) and \
            not _find_filters(question, df, prof0):
        from src.analyzer import category_priority
        _cols = [c for c in prof0.categorical_cols
                 if c not in prof0.id_cols and df[c].nunique() > 1]
        _cols.sort(key=category_priority)
        cols = [pretty_label(c) for c in _cols[:6]]
        measures = [pretty_label(c) for c in prof0.numeric_cols][:6]
        bullets = [
            "I could not match that question to this data, so I will "
            "not guess a number.",
            f"Measures available: {', '.join(measures) or 'none'}.",
            f"Breakdowns available: {', '.join(cols) or 'none'}.",
            "Try: 'total sales', 'sales by region', 'top 3 category', "
            "'which category sold most and why?', "
            "'predict next 3 months'."]
        return Answer(" ".join(bullets), pd.DataFrame(), {"type": "none"},
                      Intent(aggregation="clarification"), bullets=bullets)
    # "Which product sold most and why" / "sabse zyada bikne wala product
    # kaun sa hai aur kyun": rank the named entity with evidence.
    prof = profile(df)
    entity = find_entity_column(q, prof.categorical_cols)
    superlative = any(re.search(rf"\b{re.escape(w)}\b", q)
                      for w in SUPERLATIVE_WORDS + WORST_WORDS)
    dropping = any(w in q for w in ["dropping", "dropped", "decline", "drop"])
    if entity and (superlative or "why" in q
                   or re.search(r"\b(minimum|maximum|min|max)\b", q)) \
            and not dropping and not is_forecast_question(q) \
            and not re.search(r"top\s+\d+", q):
        intent = parse_question(question, df)
        if intent.aggregation in ("share", "nunique"):
            return execute_intent(intent, df)
        scoped = _apply_filters(df, intent, prof)
        if scoped.empty:
            return execute_intent(intent, df)
        return evidence_answer(scoped, entity, measure=intent.measure,
                               ascending=intent.ascending,
                               aggregation=intent.aggregation,
                               denominator=intent.denominator)
    # Future prediction question: ANY numeric measure, horizon up to
    # 12 months. "profit next year" / "quantity next 12 months" /
    # "agle saal munafa kitna hoga" all land here with the asked
    # measure and a 12-month total, not a substituted sales forecast.
    if is_forecast_question(q):
        horizon = parse_forecast_horizon(q)
        asked_measure = parse_question(question, df).measure
        fc = _forecast(df, horizon=horizon, measure=asked_measure)
        intent = Intent(aggregation="forecast", measure=fc.get("measure"))
        if not fc.get("ok"):
            reason = fc.get("reason") or "Forecast is not possible on this data."
            return Answer(reason, pd.DataFrame(), {"type": "none"}, intent,
                          bullets=[reason])
        table = fc.get("forecast")
        if table is None or (hasattr(table, "empty") and table.empty):
            text = ("Forecast could not be produced for this data; "
                    "no forecast numbers to show.")
            return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                          bullets=[text])
        bt = fc.get("backtest") or {}
        mape = bt.get("mape_pct")
        bt_text = (f"Backtest on last 3 months: MAPE {mape}%."
                   if mape is not None and mape == mape else
                   "Backtest MAPE is not available for this history.")
        measure_name = pretty_label(fc.get("measure") or asked_measure)
        method = fc.get("method") or fc.get("model") or "trend model"
        period = fc.get("period_label") or f"next {horizon} month(s)"
        period_word = fc.get("period_word") or "average"
        _sym = currency_symbol(df) if any(h in str(fc.get("measure") or "").lower() for h in ("sales","profit","revenue","amount","price","close","salary","cost","fees")) else ""
        bullets = [
            f"{measure_name} predicted {period_word} for {period}: "
            f"{_sym}{format_number(fc.get('total_predicted'))} "
            f"(plan range {_sym}{format_number(fc.get('total_lower'))}–"
            f"{_sym}{format_number(fc.get('total_upper'))}).",
            f"Monthly breakdown is in the table/chart below "
            f"({table['month'].iloc[0]} to {table['month'].iloc[-1]}).",
            f"Model: {method}. {bt_text}",
            "Use the lower–upper range for planning, not one exact "
            "number. " + (fc.get("limits") or ""),
        ]
        _requested = requested_forecast_months(question)
        if _requested and _requested > 12:
            bullets.insert(1, 
                f"You asked for {_requested} months; this forecast is "
                "capped at 12 months because accuracy drops sharply "
                "beyond a year on monthly history. Plan on the "
                "12-month range below and re-forecast every quarter "
                "instead of locking a longer number.")
        elif horizon >= 9:
            bullets.insert(1, 
                "Long horizon (9-12 months): the plan range is wide "
                "for a reason — budget on the range, and re-forecast "
                "quarterly as new months arrive.")
        if entity and (superlative or re.search(r"top\s+\d+", q)):
            bullets.append(
                f"Note: this is the overall {measure_name} forecast; "
                f"a separate forecast per {pretty_label(entity)} is "
                "not available, so no per-group ranking is claimed.")
        return Answer(" ".join(bullets), table,
                      {"type": "line", "x": "month", "y": "predicted",
                       "title": f"Forecast {measure_name}"}, intent,
                      bullets=bullets)
    # Recommendation / why dropping question
    if any(w in q for w in ["recommend", "suggestion", "what should", "dropping", "dropped", "decline", "steps", "improve"]):
        recs = _recommendations(df)
        intent = Intent(aggregation="recommendation", measure=pick_measure(df, profile(df)))
        _trend = trend_data(df, measure=intent.measure)
        _prefix = ""
        if dropping and len(_trend) >= 6:
            _recent = float(_trend["value"].iloc[-3:].sum())
            _prev = float(_trend["value"].iloc[-6:-3].sum())
            if _prev and _recent >= _prev:
                _prefix = (f"First, {pretty_label(intent.measure)} is "
                           f"not dropping overall: last 3 months "
                           f"{format_number(_recent)} vs previous 3 "
                           f"{format_number(_prev)} "
                           f"({(_recent - _prev) / abs(_prev) * 100:+.1f}%). "
                           "If one segment feels weak, check the "
                           "breakdowns below. ")
        lines = []
        rows = []
        for r in recs:
            lines.append(f"{r['title']}. Evidence: {r['evidence']} Steps: " + " ".join(
                f"{i+1}) {step}" for i, step in enumerate(r["steps"])))
            rows.append({"recommendation": r["title"], "evidence": r["evidence"]})
        bullets = [_prefix.strip()] if _prefix else []
        for r in recs:
            bullets.append(f"{r['title']} — Evidence: {r['evidence']}")
            bullets.extend(f"  {i + 1}. {step}"
                           for i, step in enumerate(r["steps"]))
        trend = trend_data(df, measure=intent.measure)
        if not trend.empty:
            trend = trend.copy()
            trend[trend.columns[0]] = pd.to_datetime(
                trend[trend.columns[0]]).dt.strftime("%Y-%m")
            chart = {"type": "line", "x": trend.columns[0], "y": "value",
                     "title": f"Monthly {intent.measure} trend"}
            chart_table = trend
        else:
            chart_table = category_data(df, measure=intent.measure)
            chart = ({"type": "bar", "x": chart_table.columns[0],
                      "y": "value",
                      "title": f"{intent.measure} by {chart_table.columns[0]}"}
                     if not chart_table.empty else {"type": "none"})
        return Answer(_prefix + " ".join(lines), pd.DataFrame(rows), chart, intent,
                      bullets=bullets, chart_table=chart_table)
    # Any other why-question: answer with evidence on the most relevant
    # breakdown instead of a bare total.
    if "why" in q:
        candidates = [c for c in prof.categorical_cols
                      if not is_id_like(c) and 1 < df[c].nunique() <= 50]
        if candidates:
            intent = parse_question(question, df)
            ans = evidence_answer(
                _apply_filters(df, intent, prof),
                entity or primary_category(df, prof) or candidates[0],
                measure=intent.measure, ascending=intent.ascending,
                aggregation=intent.aggregation,
                denominator=intent.denominator)
            recs = _recommendations(df)
            if recs:
                ans.text += (" Suggested action: " + recs[0]["title"] +
                             ". Evidence: " + recs[0]["evidence"])
            return ans
    return execute_intent(parse_question(question, df), df)


_CURRENCY_WORDS = [
    (r"(?<![a-z])(rupees?|inr|rs\.?)(?![a-z])|₹", "INR (rupees)"),
    (r"(?<![a-z])(dollars?|usd)(?![a-z])|\$", "USD (dollars)"),
    (r"(?<![a-z])(euros?|eur)(?![a-z])|€", "EUR (euros)"),
    (r"(?<![a-z])(pounds?|gbp)(?![a-z])|£", "GBP (pounds)"),
]


def _currency_note(question: str, df: pd.DataFrame) -> str | None:
    """Honest currency/units note; never silently relabel amounts.

    "total sales in dollars" on a file with no currency column must
    not present the same number as dollars.
    """
    q = question.lower()
    asked = next((name for pat, name in _CURRENCY_WORDS
                  if re.search(pat, q)), None)
    if not asked:
        return None
    known = None
    for pat, name in _CURRENCY_WORDS:
        if any(re.search(pat, str(c).lower()) for c in df.columns):
            known = name
            break
    if known is None:
        for col in df.columns:
            if "currency" in col.lower():
                vals = [str(v).strip() for v in df[col].dropna().unique()[:3]]
                if vals:
                    known = ", ".join(vals)
                break
    if known and known.split()[0] in asked:
        return (f"Currency: the file already labels amounts in {known}, "
                "so no conversion was applied.")
    if known:
        return (f"Currency note: amounts in this file are in {known}. "
                f"I have not converted them to {asked} — conversion "
                "needs an exchange rate and date, which the file does "
                "not give.")
    return (f"Currency note: this file does not specify a currency, so "
            f"amounts are shown in the file's own units — they are NOT "
            f"converted {asked}. Add a currency column/rate if you "
            "need conversion.")


def answer_question(question: str, df: pd.DataFrame) -> Answer:
    """Public Q&A entry point, with the currency note added once."""
    ans = _answer_question_inner(question, df)
    note = _currency_note(question, df)
    if note and note not in ans.text:
        ans.text = ans.text + " " + note
        ans.bullets = list(ans.bullets or [ans.text]) + [note]
    return ans



def execute_intent(intent: Intent, df: pd.DataFrame,
                   source: str = "rule") -> Answer:
    """Execute a structured Intent with Pandas.

    Shared by the rule parser and the optional LLM Q&A: whoever fills
    the Intent, numbers always come from Pandas on the user's data.
    """
    prof = profile(df)
    work = _apply_filters(df, intent, prof)
    measure = intent.measure
    if intent.aggregation not in ("count", "nunique", "share") and \
            measure not in prof.numeric_cols:
        measures_text, breakdowns_text = _available_text(df, prof)
        text = ("I can't answer that from this data: the asked measure "
                "is not available. I won't substitute a different "
                f"column. Measures available: {measures_text}. "
                f"Breakdowns available: {breakdowns_text}.")
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      source=source, bullets=[text])
    if measure and intent.group_by and intent.aggregation in ("max", "min"):
        intent.ascending = intent.aggregation == "min"
        intent.aggregation = default_aggregation(df, measure)
    if measure and intent.aggregation in ("sum", "share") \
            and measure_kind(df, measure) != "flow":
        # "Total close/temperature/total_cases" is not a sum: answer
        # with average/latest and say so in the label.
        intent.aggregation = default_aggregation(df, measure)
    label = pretty_label(measure)

    filter_desc = ", ".join(f"{pretty_label(c)} = {v}"
                            for c, v in intent.filters.items())
    scope = f" for {filter_desc}" if filter_desc else ""
    if intent.exclude_filters:
        scope += " excluding " + ", ".join(
            f"{pretty_label(c)} = {v}"
            for c, v in intent.exclude_filters.items())
    if intent.date_from or intent.date_to:
        scope += (f" from {intent.date_from or 'start'} "
                  f"to {intent.date_to or 'end'}")
    if intent.year:
        scope += f" in {intent.year}"
    if intent.month_number:
        import calendar
        scope += f" in {calendar.month_name[intent.month_number]}"
    if intent.last_n_months:
        scope += f" in the last {intent.last_n_months} month(s)"

    if work.empty:
        text = f"No rows match{scope}. Check the name/filter and try again."
        return Answer(text, pd.DataFrame(), {"type": "none"}, intent,
                      source=source, bullets=[text])

    def agg_series(frame, group_col=None):
        """Aggregated series honouring count/margin/per-order/per-unit."""
        if intent.aggregation == "nunique" and intent.distinct_col:
            if group_col:
                return frame.groupby(group_col)[intent.distinct_col].nunique()
            return pd.Series([frame[intent.distinct_col].nunique()])
        if intent.aggregation == "share":
            # Share of the (filtered) whole, as %. Count share when
            # the question is about orders/rows.
            if group_col:
                if measure:
                    part = frame.groupby(group_col)[measure].sum()
                else:
                    part = frame.groupby(group_col).size()
                total = float(part.sum())
                return part / total * 100 if total else part * 0
            return pd.Series([100.0])
        if intent.aggregation == "count":
            return (frame.groupby(group_col).size() if group_col
                    else pd.Series([len(frame)]))
        if intent.aggregation == "margin" and intent.denominator:
            if group_col:
                num = frame.groupby(group_col)[measure].sum()
                den = frame.groupby(group_col)[intent.denominator].sum()
                return num / den.replace(0, pd.NA) * 100
            return pd.Series([frame[measure].sum()
                              / frame[intent.denominator].sum() * 100])
        if intent.aggregation == "per_order":
            if group_col:
                return (frame.groupby(group_col)[measure].sum()
                        / frame.groupby(group_col).size())
            return pd.Series([frame[measure].sum() / max(len(frame), 1)])
        if intent.aggregation == "per_unit" and intent.denominator:
            if group_col:
                return (frame.groupby(group_col)[measure].sum()
                        / frame.groupby(group_col)[intent.denominator]
                        .sum().replace(0, pd.NA))
            return pd.Series([frame[measure].sum()
                              / frame[intent.denominator].sum()])
        if intent.aggregation == "mean" and measure and \
                "discount" in measure.lower():
            # Weighted by gross value, same as dashboard/KPI.
            if group_col:
                series, _ = weighted_discount(frame, group_by=group_col)
                return series
            value, _ = weighted_discount(frame)
            return pd.Series([value])
        if intent.aggregation == "mean" and measure:
            # Aggregated agent-days: weight AHT/CSAT/SLA by volume.
            _scale = (_rate_scale(df, measure)
                      if _is_rate_measure(df, measure) else 1.0)
            if group_col:
                series, _w = weighted_mean(frame, measure,
                                           group_by=group_col)
                if _w:
                    return series * _scale
            else:
                value, _w = weighted_mean(frame, measure)
                if _w:
                    return pd.Series([value * _scale])
        if intent.aggregation == "last" and measure:
            _frame = frame
            if prof.date_cols:
                _frame = frame.copy()
                _frame[prof.date_cols[0]] = pd.to_datetime(
                    _frame[prof.date_cols[0]], errors="coerce")
                _frame = _frame.sort_values(prof.date_cols[0])
            if group_col:
                return _frame.groupby(group_col)[measure].last()
            entity = _entity_col(_frame, prof)
            value = latest_value(_frame, measure, entity=entity)
            return pd.Series([value])
        agg = intent.aggregation if intent.aggregation in (
            "sum", "mean", "median", "max", "min", "count") else "sum"
        scale = (_rate_scale(df, measure)
                 if agg in ("mean", "median")
                 and _is_rate_measure(df, measure) else 1.0)
        if group_col:
            return frame.groupby(group_col)[measure].agg(agg) * scale
        return pd.Series([getattr(frame[measure], agg)() * scale])

    _weight_col = (weight_column_for(work, measure)
                   if intent.aggregation == "mean" and measure else None)
    agg_label = {"sum": f"Total {label}",
                 "mean": ("Weighted average discount"
                          if measure and "discount" in measure.lower()
                          else f"Weighted average {label}"
                          if _weight_col else f"Average {label}"),
                 "count": ("Orders" if any("order" in c.lower() for c in prof.id_cols)
                        or any("sales" in c.lower() for c in prof.numeric_cols)
                        else "Calls" if any(
                            h in c.lower() for c in df.columns
                            for h in ("call", "aht", "handle time",
                                      "talk time"))
                        else "Records"), "max": f"Maximum {label}",
                 "median": f"Median {label}",
                 "nunique": (intent.count_label
                             or (f"Unique {pretty_label(intent.distinct_col)}"
                                 if intent.distinct_col
                                 else "Unique values")),
                 "share": f"Share of {label}",
                 "min": f"Minimum {label}", "last": f"Latest {label}",
                 "margin": "Profit margin",
                 "per_order": "Average order value",
                 "per_unit": f"{label} per unit"}.get(
                     intent.aggregation, label)
    is_percent = intent.aggregation in ("margin", "share") or (
        intent.aggregation in ("mean", "median") and measure
        and _is_rate_measure(df, measure))

    def fmt(v):
        return (f"{float(v):.1f}%" if is_percent
                else _money_fmt(df, measure, v))

    # Trend / report over time
    if (intent.trend or intent.last_n_months) and prof.date_cols \
            and not intent.group_by:
        date_col = prof.date_cols[0]
        work = work.copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        grouped = work.groupby(pd.Grouper(key=date_col, freq="ME"))
        if intent.aggregation == "nunique" and intent.distinct_col:
            series = grouped[intent.distinct_col].nunique()
        elif measure:
            _agg = intent.aggregation if intent.aggregation in (
                "sum", "mean", "median", "max", "min", "last") \
                else default_aggregation(df, measure)
            if _agg == "median":
                series = grouped[measure].median()
            else:
                series = monthly_measure_series(
                    work, measure, aggregation=_agg)
            if _is_rate_measure(df, measure) and _agg in ("mean", "median"):
                series = series * _rate_scale(df, measure)
        else:
            series = grouped.size()
        table = series.reset_index().rename(columns={series.name: "value"})
        table[date_col] = table[date_col].dt.strftime("%Y-%m")
        if intent.aggregation in ("mean", "median", "max", "min",
                                  "last", "nunique"):
            headline = float(agg_series(work).iloc[0])
            text = (f"{agg_label}{scope}: {fmt(headline)} across "
                    f"{format_number(len(work))} rows. Monthly breakdown "
                    "is in the chart/table below.")
        else:
            total = float(series.sum())
            text = (f"Total {label}{scope}: {fmt(total)} across "
                    f"{format_number(len(work))} rows. Monthly breakdown "
                    "is in the chart/table below.")
        return Answer(text, table,
                      {"type": "line", "x": date_col, "y": "value",
                       "title": f"{label} by month{scope}"}, intent,
                      source=source, bullets=[text], chart_table=table)

    # Group-by / top-N
    if intent.group_by:
        work = work[~work[intent.group_by].astype(str).str.strip()
                    .str.lower().isin(JUNK_CATEGORY_VALUES)]
        series = agg_series(work, intent.group_by).dropna()
        series = series.sort_values(ascending=intent.ascending)
        total_groups = len(series)
        shown = series.head(intent.top_n or 15)
        table = shown.reset_index()
        table.columns = [intent.group_by, "value"]
        table["value"] = table["value"].apply(
            lambda v: float(f"{float(v):.1f}") if is_percent
            else int(round(float(v))) if float(v) == round(float(v))
            else round(float(v), 2))
        top_row = table.iloc[0]
        rank_word = "lowest" if intent.ascending else "top"
        text = (f"{agg_label} by {pretty_label(intent.group_by)}{scope}: "
                f"{rank_word} is '{top_row[intent.group_by]}' with "
                f"{fmt(top_row['value'])}.")
        bullets = [text] + [
            f"{row[intent.group_by]}: {fmt(row['value'])}"
            for row in table.head(5).to_dict("records")]
        if total_groups > len(table):
            bullets.append(f"Showing {len(table)} of {total_groups} "
                           f"{pretty_label(intent.group_by)} groups.")
        return Answer(text, table,
                      {"type": "bar", "x": intent.group_by, "y": "value",
                       "title": f"{agg_label} by "
                                f"{pretty_label(intent.group_by)}"},
                      intent, source=source, bullets=bullets,
                      chart_table=table.head(10))

    # Share of a named part: "what percentage of sales is from West"
    if intent.aggregation == "share" and not intent.group_by:
        from dataclasses import replace as _replace
        whole = _apply_filters(df, _replace(intent, filters={}), prof)
        if measure:
            part = float(work[measure].sum())
            total = float(whole[measure].sum())
        else:
            part, total = float(len(work)), float(len(whole))
        value = part / total * 100 if total else 0.0
        table = pd.DataFrame([{"metric": agg_label,
                               "value": float(f"{value:.1f}"),
                               "part": round(part), "total": round(total),
                               "rows": len(work)}])
        text = (f"{agg_label}{scope}: {value:.1f}% "
                f"({_money_fmt(df, measure, part)} of "
                f"{_money_fmt(df, measure, total)}).")
        return Answer(text, table, {"type": "none"}, intent,
                      source=source, bullets=[text],
                      chart_table=pd.DataFrame())

    # Single-number answer
    value = float(agg_series(work).iloc[0])
    _valid_rows = (int(work[measure].notna().sum())
                   if measure and intent.aggregation in
                   ("mean", "median", "max", "min") else len(work))
    table = pd.DataFrame([{"metric": agg_label,
                           "value": (float(f"{value:.1f}") if is_percent
                                     else int(round(value))
                                     if value == round(value)
                                     else round(value, 2)),
                           "rows": _valid_rows}])
    _basis = (f"distinct {pretty_label(intent.distinct_col)} across "
              f"{format_number(len(work))} rows"
              if intent.aggregation == "nunique" and intent.distinct_col
              else f"from {format_number(_valid_rows)} rows")
    text = (f"{agg_label}{scope}: {fmt(value)} "
            f"({_basis}"
            + (f", weighted by {pretty_label(_weight_col)}"
               if _weight_col else "") + ").")
    if measure and "discount" in measure.lower() and intent.aggregation == "mean":
        _cat = primary_category(work, prof)
        _series, _ = weighted_discount(work, group_by=_cat) if _cat else (None, False)
        chart_table = (_series.rename("value").rename_axis(_cat).reset_index()
                       if _cat and _series is not None and len(_series)
                       else pd.DataFrame())
    elif intent.aggregation in ("nunique", "share"):
        chart_table = pd.DataFrame()
    else:
        chart_table = category_data(work, measure=measure) if measure \
            else pd.DataFrame()
    if not chart_table.empty:
        chart = {"type": "bar", "x": chart_table.columns[0], "y": "value",
                 "title": f"{label} by {pretty_label(chart_table.columns[0])}"}
        bullets = [text,
                   f"Top {pretty_label(chart_table.columns[0])}: "
                   f"'{chart_table.iloc[0][chart_table.columns[0]]}' with "
                   f"{fmt(chart_table.iloc[0]['value'])}."]
    else:
        chart, bullets = {"type": "none"}, [text]
    return Answer(text, table, chart, intent, source=source,
                  bullets=bullets, chart_table=chart_table)
