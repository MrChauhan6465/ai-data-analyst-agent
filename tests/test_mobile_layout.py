"""Mobile layout: phone users must get one readable column.

Streamlit's st.columns() squeezes columns side-by-side on narrow
screens, so KPI cards / chart pairs / upload controls turned into
slivers on a phone. build_css() must carry the responsive rules
for every theme, and the dashboard customization CSS (which wraps
build_css) must keep them.
"""
from src.ui_style import THEMES, DashboardCustomization, build_css


def _css(theme="Light"):
    return build_css(theme, "Default (sans)", THEMES[theme]["text"], 16)


def test_phone_breakpoint_stacks_columns():
    css = _css()
    assert "@media (max-width: 640px)" in css
    phone = css.split("@media (max-width: 640px)", 1)[1]
    # KPI/chart/control column rows -> single full-width column.
    assert '[data-testid="stHorizontalBlock"]' in phone
    assert "flex-direction: column !important" in phone
    assert '[data-testid="stColumn"]' in phone
    assert "width: 100% !important" in phone


def test_phone_upload_and_buttons_are_full_width_tappable():
    phone = _css().split("@media (max-width: 640px)", 1)[1]
    assert '[data-testid="stFileUploaderDropzone"]' in phone
    assert "min-height: 48px" in phone
    # 16px inputs stop iOS Safari auto-zoom on focus.
    assert "font-size: 16px !important" in phone


def test_phone_kpi_and_headings_shrink():
    phone = _css().split("@media (max-width: 640px)", 1)[1]
    assert '[data-testid="stMetric"]' in phone
    assert "min-height: 0" in phone
    assert "clamp(1.55rem, 8vw, 2rem)" in phone
    assert ".stApp h1" in phone


def test_tables_scroll_inside_box_not_page():
    css = _css()
    assert "overflow-x: hidden" in css  # page itself never scrolls wide
    assert '[data-testid="stDataFrame"]' in css
    assert "overflow-x: auto" in css
    assert '[data-testid="stTable"] table' in css


def test_tablet_gets_two_columns_per_row():
    css = _css()
    assert "@media (min-width: 641px) and (max-width: 900px)" in css
    assert "calc(50% - 0.5rem)" in css


def test_mobile_css_present_for_every_theme_and_customization():
    for theme in THEMES:
        assert "@media (max-width: 640px)" in _css(theme), theme
    custom = DashboardCustomization(theme="Dark").css()
    assert "@media (max-width: 640px)" in custom
    assert "flex-direction: column !important" in custom
