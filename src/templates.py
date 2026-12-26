"""Saved dashboard templates: CONFIG ONLY, never raw data.

A template captures how a dashboard was set up (title/theme, semantic
overrides, filter selections, chart count, forecast measure/horizon)
so next month's file opens the same way. It deliberately contains no
rows, no credentials and no file contents; export/import is plain JSON
the user keeps. Applying a template to a different dataset only uses
settings whose columns still exist.
"""
from __future__ import annotations

import json
from datetime import date

TEMPLATE_VERSION = 1
_ALLOWED_KEYS = {
    "dashboard_title", "dashboard_subtitle", "theme", "font_name",
    "font_color_preset", "text_size", "chart_count_choice",
    "semantic_overrides", "filter_selections", "forecast_measure",
    "forecast_horizon",
}
# Anything that could smuggle data or secrets is refused outright.
_FORBIDDEN_SUBSTRINGS = ("password", "secret", "token", "rows", "data",
                         "credential", "api_key")


def build_template(name: str, config: dict) -> dict:
    clean = {}
    for key, value in (config or {}).items():
        if key not in _ALLOWED_KEYS:
            continue
        if any(bad in key.lower() for bad in _FORBIDDEN_SUBSTRINGS):
            continue
        clean[key] = value
    return {"template_version": TEMPLATE_VERSION,
            "name": str(name or "My dashboard template")[:80],
            "created": str(date.today()),
            "contains_raw_data": False,
            "config": clean}


def template_to_json(template: dict) -> bytes:
    return json.dumps(template, indent=2, default=str).encode()


def parse_template(raw: bytes | str) -> dict:
    try:
        obj = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    except Exception:
        raise ValueError("That file is not a valid template JSON.")
    if not isinstance(obj, dict) or "config" not in obj:
        raise ValueError("Template file is missing its config section.")
    if int(obj.get("template_version", 0)) != TEMPLATE_VERSION:
        raise ValueError("Unsupported template version.")
    # Rebuild through the allow-list so a hand-edited file cannot inject
    # unexpected keys into session state.
    return build_template(obj.get("name", "Imported template"),
                          obj.get("config") or {})


def applicable_config(template: dict, columns) -> dict:
    """Drop column-bound settings that do not exist in this dataset."""
    config = dict((template or {}).get("config") or {})
    cols = set(map(str, columns))
    overrides = config.get("semantic_overrides") or {}
    config["semantic_overrides"] = {
        k: v for k, v in overrides.items() if k in cols}
    filters = config.get("filter_selections") or {}
    config["filter_selections"] = {
        k: v for k, v in filters.items() if k in cols}
    if config.get("forecast_measure") not in cols:
        config.pop("forecast_measure", None)
    return config
