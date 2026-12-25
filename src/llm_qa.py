"""Optional LLM free-form Q&A (env key) with free rule fallback.

Design (industry pattern, honest): the LLM never computes numbers and
never sees data rows. It only translates the user's free-form question
into the same structured `Intent` the rule parser produces
(aggregation / measure / filters / group_by / last_n_months / top_n /
trend, or a special route: forecast / rca / recommendation). The Intent
is validated against the actual columns and category values in the file,
then executed with Pandas by `src.agent.execute_intent`. So every number
in the answer comes from the user's data, not the LLM's imagination.

Privacy: only the question + column names/types are sent to the LLM
provider. Filter values (e.g. a salesperson name) come from the user's
own question text and are matched to real values locally.

Enable (optional): set env LLM_API_KEY (or OPENAI_API_KEY); optional
LLM_MODEL (default gpt-4o-mini), LLM_BASE_URL (default
https://api.openai.com/v1 — any OpenAI-compatible endpoint works).
On Streamlit Cloud the same names can go in app Secrets.
No key / any error / invalid Intent -> free rule parser answers instead,
so the app always works at zero cost.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import pandas as pd

from src.agent import (Answer, Intent, answer_question,
                       execute_intent, unsupported_reason)
from src.analyzer import pick_measure, profile

AGGREGATIONS = {"sum", "mean", "median", "count", "max", "min",
                "nunique", "share"}
SPECIALS = {"forecast", "rca", "recommendation"}


def llm_settings() -> dict | None:
    """LLM config from env (or Streamlit secrets), or None if not set."""
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("LLM_MODEL")
    base = os.environ.get("LLM_BASE_URL")
    if not key:
        try:  # Streamlit Cloud Secrets (optional; absent locally)
            import streamlit as st
            key = st.secrets.get("LLM_API_KEY") or st.secrets.get("OPENAI_API_KEY")
            model = model or st.secrets.get("LLM_MODEL")
            base = base or st.secrets.get("LLM_BASE_URL")
        except Exception:
            pass
    if not key:
        return None
    return {"api_key": key, "model": model or "gpt-4o-mini",
            "base_url": (base or "https://api.openai.com/v1").rstrip("/")}


def llm_available() -> bool:
    """True only when a complete optional LLM configuration exists."""
    return llm_settings() is not None


def _match_filter_value(df: pd.DataFrame, col: str, wanted) -> object | None:
    """Match an LLM-proposed filter value to a real value in the column.

    Accepts exact (case-insensitive) or first-word match ("Rahul" ->
    "Rahul Sharma"). Returns None if nothing real matches, so a
    hallucinated filter can never silently filter to zero/wrong rows.
    """
    wanted_text = str(wanted).strip().lower()
    if not wanted_text:
        return None
    for value in df[col].dropna().unique():
        text = str(value).strip()
        if text.lower() == wanted_text or text.split()[0].lower() == wanted_text:
            return value
    return None


def parse_llm_intent(text: str, df: pd.DataFrame) -> Intent | str | None:
    """Validate LLM JSON -> Intent, special-route string, or None (reject).

    Any unknown column/aggregation/value rejects the whole Intent so the
    caller falls back to the rule parser instead of answering wrongly.
    """
    prof = profile(df)
    try:
        raw = json.loads(text)
        if not isinstance(raw, dict):
            return None
        special = raw.get("special")
        if special:
            return special if special in SPECIALS else None
        aggregation = str(raw.get("aggregation", "sum")).lower()
        if aggregation not in AGGREGATIONS:
            return None
        measure = raw.get("measure")
        if measure is not None and measure not in prof.numeric_cols:
            return None
        measure = measure or pick_measure(df, prof)
        group_by = raw.get("group_by")
        if group_by is not None and group_by not in prof.categorical_cols:
            return None
        filters = {}
        for col, wanted in (raw.get("filters") or {}).items():
            if col not in prof.categorical_cols:
                return None
            matched = _match_filter_value(df, col, wanted)
            if matched is None:
                return None
            filters[col] = matched

        def _bounded_int(value, lo, hi):
            if value is None:
                return None
            number = int(value)
            return number if lo <= number <= hi else None

        last_n = _bounded_int(raw.get("last_n_months"), 1, 120)
        top_n = _bounded_int(raw.get("top_n"), 1, 100)
        if raw.get("last_n_months") is not None and last_n is None:
            return None
        if raw.get("top_n") is not None and top_n is None:
            return None
        distinct = raw.get("distinct_col")
        if distinct is not None and distinct not in prof.categorical_cols:
            return None
        return Intent(aggregation=aggregation, measure=measure,
                      filters=filters, group_by=group_by,
                      last_n_months=last_n, top_n=top_n,
                      trend=bool(raw.get("trend")),
                      distinct_col=distinct or group_by)
    except (ValueError, TypeError, AttributeError):
        return None


def _llm_intent(question: str, df: pd.DataFrame) -> Intent | str | None:
    settings = llm_settings()
    if not settings:
        return None
    prof = profile(df)
    columns = (f"numeric: {prof.numeric_cols}\n"
               f"category: {prof.categorical_cols}\n"
               f"date: {prof.date_cols}")
    prompt = (
        "Translate the user's question about a data table into ONE JSON "
        "object. Do not calculate anything.\n"
        f"Columns:\n{columns}\n"
        f"Question: {question}\n"
        "Reply ONLY JSON, one of:\n"
        '{"aggregation":"sum|mean|count|max|min","measure":"<numeric column '
        'or null>","filters":{"<category column>":"<value as written in '
        'question>"},"group_by":"<category column or null>",'
        '"last_n_months":<int or null>,"top_n":<int or null>,'
        '"trend":<true|false>}\n'
        'or {"special":"forecast"} for future prediction, '
        '{"special":"rca"} for why a percent KPI/accuracy dropped, '
        '{"special":"recommendation"} for what-to-do/improvement advice.\n'
        "Use only listed column names. Omit fields you are unsure about "
        "(use null / {}).")
    body = json.dumps({"model": settings["model"], "temperature": 0,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(
        f"{settings['base_url']}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {settings['api_key']}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read())
        content = payload["choices"][0]["message"]["content"]
        # Tolerate code fences around the JSON.
        content = re.sub(r"^```(?:json)?|```$", "", content.strip(),
                         flags=re.MULTILINE).strip()
        return parse_llm_intent(content, df)
    except Exception:
        return None  # any LLM failure -> free rule parser


# Canonical phrasings that route the rule engine to each special tool.
_SPECIAL_QUESTIONS = {
    "forecast": "predict next 3 months",
    "rca": "why did RCA drop",
    "recommendation": "why is sales dropping, what should we do?",
}


def answer_question_smart(question: str, df: pd.DataFrame) -> Answer:
    """LLM free-form Q&A when a key is configured; rule parser otherwise.

    `Answer.source` says which path answered ("llm" or "rule") so the UI
    can show it honestly.
    """
    refusal = unsupported_reason(question, df)
    if refusal:
        return Answer(refusal, pd.DataFrame(), {"type": "none"},
                      Intent(aggregation="unsupported"),
                      bullets=[refusal])
    parsed = _llm_intent(question, df)
    if isinstance(parsed, Intent):
        return execute_intent(parsed, df, source="llm")
    if isinstance(parsed, str):  # special route chosen by the LLM
        # Forecast keeps the user's own words so the asked measure and
        # horizon survive ("profit next year" must not become a generic
        # 3-month sales forecast).
        canonical = question if parsed == "forecast" \
            else _SPECIAL_QUESTIONS[parsed]
        answer = answer_question(canonical, df)
        answer.source = "llm"
        return answer
    return answer_question(question, df)  # free fallback, source="rule"
