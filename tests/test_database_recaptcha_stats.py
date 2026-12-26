"""Database connector, reCAPTCHA, semantics, stats, templates, joins.

Security/privacy first: SELECT-only, no credential leakage, private
hosts blocked, templates carry no rows, session wipe kills secrets.
"""
import io
import json

import pandas as pd
import pytest

from src.database import (DatabaseError_, check_host_allowed,
                          demo_sqlite_bytes, sqlite_query, sqlite_tables,
                          table_select_sql, validate_select)
from src.privacy import clear_data_session, clear_derived
from src.recaptcha import RecaptchaConfig, load_config, verify_token
from src.semantics import apply_overrides, detected_roles
from src.analyzer import profile
from src.stats import ab_test, correlation_table, group_difference
from src.templates import (applicable_config, build_template,
                           parse_template, template_to_json)
from src.workbook import excel_sheet_names, join_tables, load_excel_sheet


# ------------------------------------------------------------ database
@pytest.mark.parametrize("sql", [
    "DELETE FROM sales", "UPDATE sales SET x=1", "DROP TABLE sales",
    "SELECT * FROM sales; DROP TABLE sales",
    "WITH x AS (DELETE FROM sales RETURNING *) SELECT * FROM x",
    "INSERT INTO sales SELECT * FROM sales",
    "SELECT * INTO backup FROM sales",
    "PRAGMA table_info(sales)", "", "  ",
])
def test_validate_select_blocks_writes(sql):
    with pytest.raises(DatabaseError_):
        validate_select(sql)


def test_validate_select_allows_reads():
    assert validate_select("SELECT region, SUM(sales) FROM sales "
                           "GROUP BY region;").startswith("SELECT")
    assert validate_select(
        "WITH t AS (SELECT 1 AS x) SELECT * FROM t").startswith("WITH")


def test_sqlite_demo_roundtrip_and_limit():
    data = demo_sqlite_bytes()
    assert sqlite_tables(data) == ["sales"]
    result = sqlite_query(data, "SELECT * FROM sales", limit=10)
    assert len(result.df) == 10 and result.truncated
    total = sqlite_query(data, "SELECT COUNT(*) AS n FROM sales")
    assert int(total.df["n"].iloc[0]) > 10


def test_sqlite_write_attempt_blocked():
    data = demo_sqlite_bytes()
    with pytest.raises(DatabaseError_):
        sqlite_query(data, "DELETE FROM sales")


def test_table_select_sql_identifier_validation():
    assert table_select_sql("sales") == 'SELECT * FROM "sales"'
    with pytest.raises(DatabaseError_):
        table_select_sql("sales; DROP TABLE x")


def test_private_host_blocked(monkeypatch):
    monkeypatch.delenv("ALLOW_PRIVATE_DB_HOSTS", raising=False)
    with pytest.raises(DatabaseError_):
        check_host_allowed("127.0.0.1")
    monkeypatch.setenv("ALLOW_PRIVATE_DB_HOSTS", "1")
    check_host_allowed("127.0.0.1")  # local dev opt-in


# ----------------------------------------------------------- recaptcha
def test_recaptcha_disabled_without_keys():
    config = load_config({})
    assert not config.enabled and not config.misconfigured
    assert verify_token(None, config).ok  # demo mode unchanged


def test_recaptcha_misconfigured_and_fail_closed():
    config = RecaptchaConfig(site_key="only-site")
    assert config.misconfigured
    enabled = RecaptchaConfig(site_key="s", secret_key="secret")
    assert not verify_token("", enabled).ok


def test_recaptcha_server_verify_and_score():
    enabled = RecaptchaConfig(site_key="s", secret_key="secret",
                              min_score=0.5)

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"success": True, "score": 0.9}).encode()

    result = verify_token("tok", enabled, opener=lambda r, timeout: Resp())
    assert result.ok and result.score == 0.9


# ----------------------------------------------------------- semantics
def test_semantic_correction_identifier_and_ignore():
    df = pd.DataFrame({"order_id": [1, 2, 3], "sales": [10, 20, 30],
                       "junk": ["a", "b", "c"]})
    roles = detected_roles(df, profile(df))
    assert roles["sales"] == "measure_sum"
    fixed, overrides = apply_overrides(
        df, {"sales": "identifier", "junk": "ignore",
             "nope": "ignore", "order_id": "auto"})
    assert "junk" not in fixed.columns
    assert not pd.api.types.is_numeric_dtype(fixed["sales"])
    assert overrides == {"sales": "identifier", "junk": "ignore"}
    assert "junk" in df.columns  # original untouched


# --------------------------------------------------------------- stats
def test_group_difference_and_correlation():
    df = pd.DataFrame({
        "region": ["A"] * 100 + ["B"] * 100,
        "sales": list(range(100, 200)) + list(range(50, 150)),
        "profit": list(range(10, 110)) + list(range(5, 105))})
    diff = group_difference(df, "sales", "region")
    assert diff["significant"] and diff["difference"] == 50
    assert "not proof of cause" in diff["verdict"]
    corr = correlation_table(df, ["sales", "profit"])
    assert corr.iloc[0]["r"] > 0.8


def test_ab_test():
    result = ab_test(120, 1000, 150, 1000)
    assert result["rate_a"] == 0.12 and result["difference_pp"] == -3.0
    with pytest.raises(ValueError):
        ab_test(1, 0, 1, 10)


# ----------------------------------------------------------- templates
def test_template_contains_no_rows_or_secrets():
    tpl = build_template("Monthly", {
        "theme": "Dark", "semantic_overrides": {"sales": "measure_sum"},
        "password": "hunter2", "rows": [[1, 2]], "api_key": "x"})
    blob = template_to_json(tpl).decode()
    assert "hunter2" not in blob and "rows" not in blob
    assert tpl["contains_raw_data"] is False
    parsed = parse_template(blob)
    cfg = applicable_config(parsed, ["region"])
    assert cfg["semantic_overrides"] == {}  # missing column dropped


# ------------------------------------------------------------ workbook
def test_excel_sheets_and_join_reconciliation():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as writer:
        pd.DataFrame({"id": [1, 2], "sales": [10, 20]}).to_excel(
            writer, sheet_name="orders", index=False)
        pd.DataFrame({"id": [1, 1, 3], "city": ["A", "A2", "C"]}
                     ).to_excel(writer, sheet_name="customers",
                                index=False)
    raw = buf.getvalue()
    assert excel_sheet_names(raw) == ["orders", "customers"]
    left = load_excel_sheet(raw, "orders")
    right = load_excel_sheet(raw, "customers")
    merged, report = join_tables(left, right, "id", how="left")
    assert report["left_rows"] == 2 and report["result_rows"] == 3
    assert report["duplicate_right_keys"] == 1
    assert "warning" in report


# -------------------------------------------------------------- privacy
def test_session_wipe_kills_credentials_and_data():
    state = {"dashboard_df": object(), "db_password": "x",
             "db_host": "h", "recaptcha_token": "t",
             "ui_theme": "Dark"}
    clear_data_session(state)
    assert "db_password" not in state and "dashboard_df" not in state
    assert state["ui_theme"] == "Dark"  # prefs are not user data
    state2 = {"dashboard_df": 1, "db_password": "x"}
    clear_derived(state2)
    assert "db_password" not in state2


# ------------------------------------------------------------- powerbi
def test_powerbi_pack_contents_and_honesty():
    import zipfile as _zf
    from src.powerbi import build_powerbi_pack, dax_measures
    df = pd.DataFrame({"order_date": pd.date_range("2026-01-01", periods=3),
                       "region": ["A", "B", "A"],
                       "sales": [100.0, 200.0, 300.0],
                       "profit": [10.0, 20.0, 30.0],
                       "margin_pct": [10.0, 10.0, 10.0]})
    pack = build_powerbi_pack(df)
    with _zf.ZipFile(io.BytesIO(pack)) as zf:
        names = set(zf.namelist())
        readme = zf.read("README-POWERBI.md").decode()
    assert names == {"cleaned_data.csv", "measures.dax", "power_query.m",
                     "model_schema.json", "README-POWERBI.md"}
    assert "not** a .pbix" in readme and "embeds your data" in readme
    dax = dax_measures(df)
    assert "Total Sales = SUM" in dax
    assert "Average Margin" in dax  # rate averaged, never summed
    assert "Profit Margin %" in dax


def test_pbip_structure_internal_consistency():
    import json as _json
    import zipfile as _zf
    from src.powerbi_pbip import build_pbip_zip
    df = pd.DataFrame({
        "order_date": pd.date_range("2026-01-01", periods=3),
        "region": ["A", "B", "A"], "sales": [100.0, 200.0, 300.0]})
    with _zf.ZipFile(io.BytesIO(build_pbip_zip(df))) as zf:
        names = zf.namelist()
        pbip = _json.loads(zf.read(
            "AIDataAnalyst/AIDataAnalyst.pbip"))
        tmdl = zf.read("AIDataAnalyst/AIDataAnalyst.SemanticModel/"
                       "definition/tables/Data.tmdl").decode()
        pbir = _json.loads(zf.read(
            "AIDataAnalyst/AIDataAnalyst.Report/definition.pbir"))
        readme = zf.read("AIDataAnalyst/README-PBIP.md").decode()
        visuals = [n for n in names if n.endswith("visual.json")]
        for v in visuals:
            _json.loads(zf.read(v))  # every visual is valid JSON
    assert pbip["artifacts"][0]["report"]["path"] == \
        "AIDataAnalyst.Report"
    assert pbir["datasetReference"]["byPath"]["path"] == \
        "../AIDataAnalyst.SemanticModel"
    assert "measure 'Total Sales' = SUM" in tmdl
    assert "Binary.FromText" in tmdl  # self-contained embedded data
    assert visuals and "not opened in Power BI Desktop" in readme
