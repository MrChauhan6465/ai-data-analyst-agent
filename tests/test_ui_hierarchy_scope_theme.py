"""Icon ligature / KPI hierarchy / filter scope / dark widgets /
theme persistence regressions.

Root causes covered:
- Global `* { font-family: ... }` overrode Streamlit's Material
  Symbols icon font, so ligature names ("expand_more",
  "keyboard_double_arrow_left") rendered as literal overlapping text.
- KPI label/value rendered the same size (generic .stApp p rule won
  over the metric rules) — no hierarchy for stakeholders to scan.
- Filter banner/scope was computed with total rows as shown rows
  ("Scope: showing 600 of 600" under an active North filter), and
  only some sections showed scope at all.
- Dark expander headers / dropdown popovers / glide table states
  leaked Streamlit's light base theme.
- Theme widget only renders on Page 2; Streamlit drops widget state
  off-page, so Dark reverted to Light on Page 1 / new dataset.
"""
import os
import re

from src.dashboard import filter_banner_text, filter_scope_text
from src.privacy import clear_data_session
from src.ui_style import THEMES, build_css


def _css(theme="Dark"):
    return build_css(theme, "Default (sans)", THEMES[theme]["text"], 16)


def test_icon_ligature_font_restored_and_no_wildcard_font_override():
    css = _css()
    # Icon font restored with fixed box, after all other rules.
    assert '[data-testid="stIconMaterial"]' in css
    assert '"Material Symbols Rounded"' in css
    assert "font-feature-settings: \"liga\"" in css
    assert css.index("stIconMaterial") > css.index("stExpander\"] summary")
    # No wildcard descendant rule may set font-family (that is what
    # broke the ligatures in expander/sidebar/toolbar/select).
    bare = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    for selector, body in re.findall(r"([^{}]+)\{([^{}]+)\}", bare):
        if " *" in selector and "font-family" in body:
            raise AssertionError(f"wildcard font override: {selector}")
    # Expander chevron gets its own flex slot, title can shrink.
    assert '[data-testid="stExpander"] summary {' in css
    assert "display: flex !important" in css
    assert "margin-left: auto" in css


def test_kpi_hierarchy_card_label_value():
    css = _css("Light")
    # Card level.
    assert '[data-testid="stMetric"] {' in css
    assert "border-top: 4px solid" in css
    assert "border-radius: 12px" in css
    # Label level: small uppercase muted.
    label = re.search(r'stMetricLabel"\] p \{([^}]+)\}', css).group(1)
    assert "font-size: 12px !important" in label
    assert "text-transform: uppercase" in label
    assert "letter-spacing: .08em" in label
    # Value level: large bold tabular, wins over generic p rule.
    value = re.search(r'stMetricValue"\] p \{([^}]+)\}', css).group(1)
    assert "font-size: 34px !important" in value
    assert "font-weight: 850 !important" in value
    assert "tabular-nums" in value


def test_dark_expander_dropdown_table_covered():
    css = _css("Dark")
    for selector in (
            '[data-testid="stExpander"] summary {',
            'details[open] > summary',
            'div[data-baseweb="select"] > div',
            'div[data-baseweb="popover"]',
            'li[data-baseweb="menu-option"]:hover',
            'div[aria-selected="true"][role="option"]',
            'div[data-baseweb="calendar"]',
            "--gdg-bg-header-hovered", "--gdg-bg-bubble-selected",
            "--gdg-text-header", "--gdg-accent-light",
            '[data-testid="stTable"] th', '[data-testid="stTable"] td',
            '[data-testid="stSidebarCollapsedControl"]'):
        assert selector in css, selector
    # Dark surfaces, not light leaks, on expander + dropdown control.
    summary = re.search(r'stExpander"\] summary \{([^}]+)\}', css).group(1)
    assert THEMES["Dark"]["surface"] in summary
    assert THEMES["Dark"]["text"] in summary


def test_filter_scope_truthful_counts():
    assert filter_scope_text(600, 600) == \
        "Scope: all 600 rows — no filters applied."
    scope = filter_scope_text(600, 150, {"region": ["North"]})
    assert scope == "Scope: Region = North — 150 of 600 rows."
    banner = filter_banner_text(600, 150, {"region": ["North"]})
    assert "showing 150 of 600 rows" in banner
    # Full-range date is not a filter in scope either.
    assert "no filters" in filter_scope_text(
        600, 600, {}, ("2025-01-01", "2025-12-31"),
        ("2025-01-01", "2025-12-31"))


def test_clear_data_preserves_theme_prefs_only():
    state = {"dashboard_df": "rows", "qa_answer": 1, "theme": "Dark",
             "ui_theme": "Dark", "ui_font_name": "Georgia",
             "uploader_nonce": 2}
    removed = clear_data_session(state)
    assert state == {"ui_theme": "Dark", "ui_font_name": "Georgia",
                     "uploader_nonce": 3}
    assert removed == 4  # dashboard_df, qa_answer, theme, nonce key


def test_app_theme_persists_and_scope_every_section():
    from streamlit.testing.v1 import AppTest
    app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    at = AppTest.from_file(app_path, default_timeout=180).run()
    assert not at.exception, at.exception
    at.selectbox(key="sample_kind").set_value("Sales sample").run()
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    # Pick Dark in Customize: mirrored to ui_theme immediately.
    at.selectbox(key="theme").set_value("Dark").run()
    assert not at.exception, at.exception
    assert at.session_state["ui_theme"] == "Dark"
    # Filter: scope must say 150 of 600 (not 600 of 600), in many
    # sections (KPI/insights/charts/custom/industry/Q&A/forecast/
    # export), and KPI metrics still render.
    at.multiselect(key="dash_filter_region").set_value(["North"]).run()
    assert not at.exception, at.exception
    assert "150 of 600" in at.session_state["dash_filter_banner"]
    assert at.session_state["dash_filter_scope"] == \
        "Scope: Region = North — 150 of 600 rows."
    scopes = [str(getattr(e, "value", "")) for e in at.caption
              if str(getattr(e, "value", "")).startswith("Scope:")]
    assert len(scopes) >= 6, scopes
    assert all("150 of 600" in s for s in scopes), scopes
    assert len(at.metric) >= 3
    # Page 1: theme widget not rendered there, Dark must survive
    # (CSS injected on Page 1 uses the Dark background).
    at.button(key="nav_upload").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ui_theme"] == "Dark"
    markdown = " ".join(str(getattr(e, "value", "")) for e in at.markdown)
    assert THEMES["Dark"]["bg"] in markdown
    # New dataset submit: still Dark, widget restored from mirror.
    at.selectbox(key="sample_kind").set_value("Sales sample").run()
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ui_theme"] == "Dark"
    assert at.selectbox(key="theme").value == "Dark"
