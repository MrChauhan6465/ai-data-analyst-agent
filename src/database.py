"""Read-only database connector (SQLite / PostgreSQL / MySQL).

Security model — the non-negotiables:
- Credentials live only in the caller's session memory, are passed in
  per call, and are never stored, logged, or echoed in errors.
- Connections are opened read-only where the engine supports it
  (SQLite authorizer + deserialize, PostgreSQL/MySQL read-only
  transaction) AND every user query is validated SELECT-only before it
  runs. Defence in depth: either layer alone blocks writes.
- One statement only; write/DDL/admin keywords rejected; result rows
  capped (default 100k, hard max 500k) with an explicit truncation flag;
  statement timeout enforced.
- Public deployments must not become an SSRF probe into private
  networks: private/loopback/link-local hosts are blocked unless the
  operator sets ALLOW_PRIVATE_DB_HOSTS=1 (local development only).
- Recommend a dedicated read-only database user with SELECT on only
  the needed schema — the app cannot make a powerful account safe.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import sqlite3
import time
from dataclasses import dataclass, field

import pandas as pd

DEFAULT_ROW_LIMIT = 100_000
HARD_ROW_LIMIT = 500_000
DEFAULT_TIMEOUT_S = 30

_FORBIDDEN = {
    "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "grant", "revoke", "copy", "call", "exec", "execute", "merge",
    "replace", "vacuum", "attach", "detach", "pragma", "outfile",
    "dumpfile", "load_file", "pg_sleep", "sleep", "benchmark",
    "into",  # SELECT ... INTO writes; plain INTO has no read-only use
}
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ ]{0,127}$")


class DatabaseError_(Exception):
    """User-safe database error (never contains credentials)."""


@dataclass
class QueryResult:
    df: pd.DataFrame
    truncated: bool = False
    row_limit: int = DEFAULT_ROW_LIMIT
    source_label: str = ""
    tables: list = field(default_factory=list)


def clamp_limit(limit) -> int:
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = DEFAULT_ROW_LIMIT
    return max(1, min(limit, HARD_ROW_LIMIT))


def validate_select(sql: str) -> str:
    """Return the cleaned single SELECT/WITH statement or raise."""
    if not sql or not str(sql).strip():
        raise DatabaseError_("Write a SELECT query first.")
    text = str(sql).strip()
    # Strip comments so keywords cannot hide inside them (and a comment
    # cannot smuggle a second statement past the semicolon check).
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"--[^\n]*", " ", text)
    text = text.strip().rstrip(";").strip()
    if ";" in text:
        raise DatabaseError_("Only one statement is allowed.")
    words = re.findall(r"[A-Za-z_]+", text.lower())
    if not words or words[0] not in ("select", "with"):
        raise DatabaseError_("Only SELECT queries are allowed "
                             "(read-only connection).")
    bad = sorted(set(words) & _FORBIDDEN)
    if bad:
        raise DatabaseError_(
            f"Blocked keyword(s) for a read-only query: {', '.join(bad)}.")
    return text


def _limited(sql: str, limit: int) -> str:
    """Wrap so the database itself stops at limit+1 rows."""
    return f"SELECT * FROM ({sql}) AS _agent_q LIMIT {limit + 1}"


def quote_ident(name: str, dialect: str = "sqlite") -> str:
    if not _IDENT_RE.match(str(name)):
        raise DatabaseError_(f"Unsafe table name: {name!r}")
    q = "`" if dialect == "mysql" else '"'
    return f"{q}{name}{q}"


def check_host_allowed(host: str) -> None:
    """Block private-network targets on public deployments (SSRF)."""
    if os.environ.get("ALLOW_PRIVATE_DB_HOSTS") == "1":
        return
    host = str(host or "").strip()
    if not host:
        raise DatabaseError_("Database host is required.")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        raise DatabaseError_("Could not resolve the database host.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            raise DatabaseError_(
                "Private/local database hosts are blocked on this "
                "deployment. Use a publicly reachable read-only "
                "endpoint, or run the app locally with "
                "ALLOW_PRIVATE_DB_HOSTS=1.")


def _frame(cursor, limit: int, label: str) -> QueryResult:
    rows = cursor.fetchmany(limit + 1)
    cols = [d[0] for d in cursor.description or []]
    truncated = len(rows) > limit
    df = pd.DataFrame(rows[:limit], columns=cols)
    return QueryResult(df=df, truncated=truncated, row_limit=limit,
                       source_label=label)


# --------------------------------------------------------------- SQLite
def _sqlite_conn(data: bytes) -> sqlite3.Connection:
    """In-memory read-only SQLite from uploaded bytes (never on disk)."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.deserialize(data)  # Python 3.11+; bytes stay in RAM
    except Exception:
        conn.close()
        raise DatabaseError_("That file is not a valid SQLite database.")

    def authorizer(action, *_):
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                   sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        return sqlite3.SQLITE_OK if action in allowed \
            else sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    return conn


def sqlite_tables(data: bytes) -> list[str]:
    conn = _sqlite_conn(data)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN "
            "('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name")
        return [r[0] for r in cur.fetchall()]
    finally:
        conn.close()


def sqlite_query(data: bytes, sql: str, limit=DEFAULT_ROW_LIMIT,
                 timeout_s: int = DEFAULT_TIMEOUT_S) -> QueryResult:
    limit = clamp_limit(limit)
    clean_sql = validate_select(sql)
    conn = _sqlite_conn(data)
    deadline = time.monotonic() + max(1, timeout_s)
    conn.set_progress_handler(
        lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = conn.execute(_limited(clean_sql, limit))
        return _frame(cur, limit, "SQLite (uploaded file)")
    except DatabaseError_:
        raise
    except Exception as exc:
        raise DatabaseError_(f"SQLite query failed: {exc}")
    finally:
        conn.close()


def demo_sqlite_bytes(rows: int = 600) -> bytes:
    """Synthetic sales database so anyone can try the connector safely."""
    from src.sample_data import make_sample_sales
    df = make_sample_sales().head(rows)
    conn = sqlite3.connect(":memory:")
    df.to_sql("sales", conn, index=False)
    data = conn.serialize()
    conn.close()
    return data


# ------------------------------------------------- PostgreSQL / MySQL
def _connect(dialect: str, host: str, port: int, database: str,
             user: str, password: str, timeout_s: int):
    check_host_allowed(host)
    if dialect == "postgresql":
        try:
            import psycopg
        except ImportError:
            raise DatabaseError_("PostgreSQL driver (psycopg) is not "
                                 "installed on this deployment.")
        conn = psycopg.connect(
            host=host, port=int(port or 5432), dbname=database,
            user=user, password=password,
            connect_timeout=min(timeout_s, 15),
            options=f"-c statement_timeout={int(timeout_s) * 1000} "
                    f"-c default_transaction_read_only=on")
        return conn
    if dialect == "mysql":
        try:
            import pymysql
        except ImportError:
            raise DatabaseError_("MySQL driver (PyMySQL) is not "
                                 "installed on this deployment.")
        conn = pymysql.connect(
            host=host, port=int(port or 3306), database=database,
            user=user, password=password,
            connect_timeout=min(timeout_s, 15),
            read_timeout=timeout_s, write_timeout=timeout_s,
            autocommit=True)
        with conn.cursor() as cur:
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.execute(f"SET SESSION MAX_EXECUTION_TIME="
                        f"{int(timeout_s) * 1000}")
        return conn
    raise DatabaseError_(f"Unsupported database type: {dialect}")


def server_tables(dialect, host, port, database, user, password,
                  timeout_s: int = DEFAULT_TIMEOUT_S) -> list[str]:
    conn = _connect(dialect, host, port, database, user, password,
                    timeout_s)
    try:
        with conn.cursor() as cur:
            if dialect == "postgresql":
                cur.execute(
                    "SELECT table_schema || '.' || table_name FROM "
                    "information_schema.tables WHERE table_schema NOT IN "
                    "('pg_catalog','information_schema') ORDER BY 1")
            else:
                cur.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = DATABASE() ORDER BY 1")
            return [r[0] for r in cur.fetchall()]
    except DatabaseError_:
        raise
    except Exception:
        raise DatabaseError_("Could not list tables. Check host, "
                             "database, user and read-only permissions.")
    finally:
        conn.close()


def server_query(dialect, host, port, database, user, password, sql,
                 limit=DEFAULT_ROW_LIMIT,
                 timeout_s: int = DEFAULT_TIMEOUT_S) -> QueryResult:
    limit = clamp_limit(limit)
    clean_sql = validate_select(sql)
    conn = _connect(dialect, host, port, database, user, password,
                    timeout_s)
    try:
        with conn.cursor() as cur:
            cur.execute(_limited(clean_sql, limit))
            label = f"{dialect} · {database}"
            return _frame(cur, limit, label)
    except DatabaseError_:
        raise
    except Exception as exc:
        # Driver messages can echo connection details; keep it generic
        # beyond the SQL error class the user needs to fix their query.
        msg = str(exc).split("\n")[0][:200]
        if password and password in msg:
            msg = "query failed"
        raise DatabaseError_(f"Database query failed: {msg}")
    finally:
        conn.close()


def table_select_sql(table: str, dialect: str = "sqlite") -> str:
    """SELECT * for a picked table, identifier-validated per part."""
    parts = str(table).split(".")
    if len(parts) > 2:
        raise DatabaseError_(f"Unsafe table name: {table!r}")
    quoted = ".".join(quote_ident(p, dialect) for p in parts)
    return f"SELECT * FROM {quoted}"
