"""Privacy helpers: uploaded data lives only in session memory.

The app never writes uploaded rows (or anything derived from them) to
disk or a database, and never logs them. Reports are built in in-memory
buffers (io.BytesIO) purely so the user can download them. This module
holds the notice text and the session-wipe logic so both are testable
without Streamlit.
"""
from __future__ import annotations

import hashlib

PRIVACY_NOTICE = (
    "🔒 Privacy: your uploaded file is kept only in this session's memory "
    "while you analyze it. It is never saved to disk or a database, never "
    "logged, and never used for training. Insights/reports are generated "
    "in memory for you to download. Use 'Clear my data' in the sidebar to "
    "wipe this session immediately; closing the session also removes it. "
    "Database connections are read-only; credentials stay in session "
    "memory only and are never saved or logged. Saved dashboard "
    "templates contain configuration only, never data rows. "
    "Note: analysis runs in the app server's RAM for your session — if you "
    "deploy this on a public host, only upload data you are comfortable "
    "processing on that host. Optional LLM features (only if an API key "
    "is configured) send your question/goal + column names only, never "
    "data rows; with no key, nothing leaves the server."
)

# Session-state keys that hold uploaded data or anything derived from it.
DATA_SESSION_KEYS = (
    "uploaded_df",
    "uploaded_name",
    "uploaded_fingerprint",
    "agent_memory",
    "agent_run",
    "qa_answer",
    "qa_question_text",
    "qa_needs_recompute",
    "qa_dataset_id",
    "agent_dataset_id",
    "report_pdf",
    "report_excel",
    "report_html",
    "report_powerbi",
    "report_pbip",
    "dashboard_df",
    "dashboard_name",
    "custom_layout",
    "cleaning_audit",
    "cleaning_comparison",
    "cleaning_summary",
    "cleaning_history",
    # Persisted filter selections (non-widget keys so they survive
    # Page 1 <-> Page 2 switches; derived from the uploaded data).
    "dash_filter_selections",
    "dash_filter_date_range",
    "dash_filter_dataset",
    "builder_filter_selections",
    "builder_measure",
    "builder_agg",
    "builder_agg_for_measure",
    "builder_breakdown",
    "dash_filter_signature",
    "dash_filter_banner",
    "dash_filter_scope",
    "export_key",
    "cleaning_change_log",
    # Database connector: credentials/bytes are session-only and must
    # die with any data wipe or new dataset.
    "db_host", "db_port", "db_name", "db_user", "db_password",
    "db_sql", "db_tables", "db_sqlite_bytes", "db_table",
    "db_table_pending", "db_feedback", "db_source_label",
    "db_source_fingerprint", "db_reset_pending", "db_clear_sql_pending",
    "semantic_overrides", "dashboard_df_original", "join_report",
    "recaptcha_token",
)

# Kept across a wipe so the file-uploader widget gets a fresh key and
# does not resurrect the previously uploaded file.
_NONCE_KEY = "uploader_nonce"

# UI preferences (theme/font/text size) are not user data. They are
# mirrored into ui_* non-widget keys because Streamlit drops widget
# state for widgets not rendered on the current page — without the
# mirror, Dark silently reverted to Light on Page 1 / new dataset.
# "Clear my data" wipes data, not the user's theme.
UI_PREFERENCE_PREFIX = "ui_"


def fingerprint(data: bytes, filename: str = "") -> str:
    """Hash of upload bytes+name, to detect a changed file.

    Only the hash is kept in session state, never an extra copy of rows.
    """
    return hashlib.sha256(filename.encode() + b"\0" + data).hexdigest()


def clear_data_session(state) -> int:
    """Wipe every session key (data, derived results, widget state).

    Works on st.session_state or any mutable mapping. Returns how many
    keys were removed. The uploader nonce is bumped and kept so the
    next render creates a brand-new, empty file uploader.
    """
    nonce = int(state.get(_NONCE_KEY, 0)) + 1
    removed = 0
    for key in list(state.keys()):
        if key.startswith(UI_PREFERENCE_PREFIX):
            continue  # theme/font prefs survive a data wipe
        del state[key]
        removed += 1
    state[_NONCE_KEY] = nonce
    return removed


def clear_derived(state) -> None:
    """Drop results derived from a previous file (agent/Q&A/reports)."""
    for key in DATA_SESSION_KEYS:
        if key in ("uploaded_df", "uploaded_name", "uploaded_fingerprint"):
            continue
        if key in state:
            del state[key]
