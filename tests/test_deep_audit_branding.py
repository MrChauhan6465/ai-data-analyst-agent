"""Deep-audit regressions: consistent product name, honest DB claims."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_product_name_consistent():
    app = (ROOT / "app.py").read_text()
    readme = (ROOT / "README.md").read_text()
    assert 'st.header("🤖 AI Data Analyst Agent")' in app
    assert 'page_title="AI Data Analyst Agent"' in app
    assert readme.startswith("# AI Data Analyst Agent")
    # Live URL is only an address, never the product name.
    assert "ai-data-agent-pro.streamlit.app" in readme


def test_database_claims_match_support():
    app = (ROOT / "app.py").read_text()
    assert '"SQLite file / demo", "PostgreSQL", "MySQL"' in app
    assert "SQL Server" not in app
