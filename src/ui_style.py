"""UI customization: background themes, font name/color, text size.

Pure logic (no Streamlit) so it is unit-testable. app.py renders the
sidebar selectors and injects the CSS returned by build_css().
"""
from __future__ import annotations

import re

# name -> background, surface (cards/sidebar), default text, accent,
#         matching Plotly template
THEMES = {
    "Light":        {"bg": "#ffffff", "surface": "#f4f6f8", "text": "#1a1a1a",
                     "accent": "#2563eb", "plotly": "plotly_white"},
    "Dark":         {"bg": "#0e1117", "surface": "#1a1f2b", "text": "#f0f2f6",
                     "accent": "#4da3ff", "plotly": "plotly_dark"},
    "Ocean Blue":   {"bg": "#e8f3fb", "surface": "#d3e7f7", "text": "#0b2e4a",
                     "accent": "#0077b6", "plotly": "plotly_white"},
    "Forest Green": {"bg": "#eef6ee", "surface": "#dcefe0", "text": "#14301b",
                     "accent": "#2e7d32", "plotly": "plotly_white"},
    "Sunset":       {"bg": "#fff3e6", "surface": "#ffe3c7", "text": "#4a2400",
                     "accent": "#e65100", "plotly": "plotly_white"},
    "Royal Purple": {"bg": "#f1eafa", "surface": "#e0d3f7", "text": "#2a1450",
                     "accent": "#6a1b9a", "plotly": "plotly_white"},
    "Charcoal":     {"bg": "#232323", "surface": "#333333", "text": "#f5f5f5",
                     "accent": "#ffb300", "plotly": "plotly_dark"},
}

# Display name -> CSS font-family stack (system fonts, no downloads needed)
FONTS = {
    "Default (sans)": "-apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "Arial": "Arial, Helvetica, sans-serif",
    "Verdana": "Verdana, Geneva, sans-serif",
    "Trebuchet": "'Trebuchet MS', Helvetica, sans-serif",
    "Georgia": "Georgia, 'Times New Roman', serif",
    "Times New Roman": "'Times New Roman', Times, serif",
    "Courier New": "'Courier New', Courier, monospace",
}

FONT_COLOR_PRESETS = {
    "Auto (match theme)": None,
    "Black": "#000000",
    "White": "#ffffff",
    "Dark blue": "#0b2e4a",
    "Maroon": "#6d071a",
    "Dark green": "#14532d",
    "Custom…": "custom",
}

MIN_TEXT_SIZE, MAX_TEXT_SIZE, DEFAULT_TEXT_SIZE = 12, 24, 16

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def resolve_font_color(theme_name: str, preset: str, custom: str | None = None) -> str:
    """Final font color hex for a theme + preset (+ custom picker value)."""
    theme = THEMES[theme_name]
    value = FONT_COLOR_PRESETS[preset]
    if value is None:
        return theme["text"]
    if value == "custom":
        chosen = custom.lower() if custom and _HEX.match(custom) \
            else theme["text"]
    else:
        chosen = value
    # Never apply an unreadable preset (Black on Dark = invisible):
    # fall back to the theme text instead of warning after the fact.
    if contrast_ratio(chosen, theme["bg"]) < 3.0:
        return theme["text"]
    return chosen


def _luminance(hex_color: str) -> float:
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    rgb = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def contrast_ratio(color_a: str, color_b: str) -> float:
    """WCAG contrast ratio (1 = invisible, 21 = black on white)."""
    la, lb = _luminance(color_a), _luminance(color_b)
    hi, lo = max(la, lb), min(la, lb)
    return round((hi + 0.05) / (lo + 0.05), 2)


def is_readable(font_color: str, bg: str, minimum: float = 3.0) -> bool:
    """Whether text/background contrast clears the chosen minimum."""
    return contrast_ratio(font_color, bg) >= minimum


def readable_foreground(background: str, preferred: str | None = None) -> str:
    """Black/white (or preferred) text that actually reads on background."""
    candidates = [c for c in (preferred, "#ffffff", "#111111")
                  if c and _HEX.match(c)]
    return max(candidates, key=lambda c: contrast_ratio(c, background))


def clamp_text_size(size: int) -> int:
    """Keep user text size inside the supported readable range."""
    return max(MIN_TEXT_SIZE, min(MAX_TEXT_SIZE, int(size)))


# Responsive layout, appended to every theme's CSS. Streamlit's
# st.columns() keeps columns side-by-side and simply squeezes them
# on a phone, so KPI cards, chart pairs and control rows become
# unreadable slivers. Below 640px every column row stacks into one
# full-width column (KPIs one per row, charts one per row, upload
# controls full width); 641-900px (tablet portrait) gets two per
# row. Tables scroll sideways inside their own box instead of
# pushing the page wide, and inputs use 16px text so iOS Safari
# does not auto-zoom on focus. Plain string (no theme values) so
# the braces need no f-string escaping.
_MOBILE_CSS = """
/* ---- Responsive: never let content push the page sideways ---- */
html, body { max-width: 100%; overflow-x: hidden; }
*, *::before, *::after { box-sizing: border-box; }
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 100%; }
.stApp img, .stApp video, .stApp canvas {
    max-width: 100% !important; height: auto; }
[data-testid="stPlotlyChart"], .js-plotly-plot, .plot-container,
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
    max-width: 100% !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    max-width: 100%; overflow-x: auto;
    -webkit-overflow-scrolling: touch; }
[data-testid="stTable"] table { width: max-content; min-width: 100%; }
.stApp pre, .stApp code { max-width: 100%; overflow-x: auto; }
[data-testid="stMarkdownContainer"] { overflow-wrap: break-word; }

/* ---- Tablet portrait: two columns per row, not four slivers ---- */
@media (min-width: 641px) and (max-width: 900px) {
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important; row-gap: 0.75rem; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        flex: 1 1 calc(50% - 0.5rem) !important;
        min-width: calc(50% - 0.5rem) !important; }
}

/* ---- Phone: single column everywhere ---- */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"], .block-container {
        padding: 1rem 0.75rem 2.5rem !important; }
    .stApp h1 { font-size: 1.85rem !important; line-height: 1.15 !important;
        overflow-wrap: break-word; }
    .stApp h2 { font-size: 1.45rem !important; line-height: 1.2 !important; }
    .stApp h3 { font-size: 1.2rem !important; line-height: 1.25 !important; }
    .stApp p, .stApp li { line-height: 1.55; }
    /* KPI cards, chart pairs, forecast metrics, button rows:
       one full-width column, stacked top to bottom. */
    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important; gap: 0.75rem !important; }
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    [data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        width: 100% !important; flex: 1 1 auto !important;
        min-width: 0 !important; }
    [data-testid="stMetric"] { min-height: 0; padding: 14px 16px; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div,
    [data-testid="stMetricValue"] p {
        font-size: clamp(1.55rem, 8vw, 2rem) !important; }
    /* Full-width, thumb-sized buttons (Submit, downloads, nav). */
    .stButton, .stDownloadButton,
    [data-testid="stFormSubmitButton"] { width: 100%; }
    .stButton > button, .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] > button,
    button[kind="primary"], button[kind="secondary"] {
        width: 100% !important; min-height: 48px; height: auto;
        white-space: normal; padding: 0.7rem 1rem; }
    /* Upload dropzone: stack label + Browse button, both tappable. */
    [data-testid="stFileUploader"] { width: 100%; }
    [data-testid="stFileUploaderDropzone"] {
        flex-direction: column !important; align-items: stretch !important;
        gap: 0.6rem; padding: 1rem; text-align: center; }
    [data-testid="stFileUploaderDropzone"] button {
        width: 100% !important; min-height: 48px; }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] {
        white-space: normal !important; overflow-wrap: break-word; }
    /* 16px form text stops iOS Safari zooming in on focus. */
    .stApp input, .stApp textarea, .stApp select,
    div[data-baseweb="select"] input, div[data-baseweb="input"] input {
        font-size: 16px !important; }
    [data-testid="stSelectbox"], [data-testid="stMultiSelect"],
    [data-testid="stTextInput"], [data-testid="stTextArea"],
    [data-testid="stNumberInput"], [data-testid="stDateInput"] {
        width: 100% !important; }
    /* Sidebar must not cover the whole phone screen. */
    [data-testid="stSidebar"] {
        min-width: min(85vw, 300px) !important;
        max-width: 85vw !important; }
    [data-testid="stSidebar"] > div:first-child {
        width: min(85vw, 300px) !important; }
    /* Tables: readable cells, sideways scroll inside the box. */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        font-size: 0.875rem; }
    [data-testid="stTable"] th, [data-testid="stTable"] td {
        padding: 0.45rem 0.6rem !important; white-space: nowrap; }
    /* Chart toolbar icons crowd a phone chart; hide them. */
    .modebar { display: none !important; }
    /* Tabs scroll sideways instead of squashing labels. */
    [data-testid="stTabs"] [role="tablist"] {
        flex-wrap: nowrap !important; overflow-x: auto;
        -webkit-overflow-scrolling: touch; }
    [data-testid="stTabs"] [role="tab"] { flex: 0 0 auto !important; }
    [data-testid="stExpander"] summary { padding: 0.7rem 0.8rem; }
    [data-testid="stAlert"] { padding: 0.8rem; }
}
@media (max-width: 380px) {
    [data-testid="stMainBlockContainer"], .block-container {
        padding-left: 0.6rem !important; padding-right: 0.6rem !important; }
    .stApp h1 { font-size: 1.65rem !important; }
}
"""


def build_css(theme_name: str, font_name: str, font_color: str, text_size: int) -> str:
    """CSS injected by app.py. Headings scale with the text-size slider."""
    theme = THEMES[theme_name]
    family = FONTS[font_name]
    size = clamp_text_size(text_size)
    return f"""
<style>
/* Cover every Streamlit container, not just .stApp: with the Dark /
   Charcoal themes the app-view container, header and main block
   otherwise keep Streamlit's light base background. */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
[data-testid="stToolbar"], .main, section.main,
[data-testid="stMainBlockContainer"] {{
    background-color: {theme['bg']}; color: {font_color};
    font-family: {family}; font-size: {size}px; }}
[data-testid="stSidebar"] {{ background-color: {theme['surface']};
    color: {font_color}; font-family: {family}; }}
/* NOTE: never set font-family on `*` descendants. Streamlit's icons
   are Material Symbols ligatures ("expand_more",
   "keyboard_double_arrow_left"); overriding their font-family turns
   the glyph into that literal text, overlapping the label beside it.
   Container font-family inherits safely because the icon element has
   its own font rule; a wildcard rule would override it. */
[data-testid="stExpander"] details, [data-testid="stMetric"],
[data-testid="stFileUploaderDropzone"] {{
    background-color: {theme['surface']}; color: {font_color}; }}
.stApp input, .stApp textarea, .stApp select,
div[data-baseweb="select"] > div, div[data-baseweb="input"] {{
    background-color: {theme['surface']}; color: {font_color}; }}
.stApp h1 {{ font-size: {round(size * 2.1)}px; color: {font_color}; font-family: {family}; }}
.stApp h2 {{ font-size: {round(size * 1.6)}px; color: {font_color}; font-family: {family}; }}
.stApp h3 {{ font-size: {round(size * 1.3)}px; color: {font_color}; font-family: {family}; }}
.stApp p, .stApp li, .stApp label, .stApp .stCaption {{
    color: {font_color}; font-family: {family}; font-size: {size}px; }}
/* KPI hierarchy: a stakeholder must scan values in seconds, so the
   card, label and value get three distinct levels — accent-topped
   card, small uppercase muted label, large bold tabular value.
   !important + descendant selectors because Streamlit wraps label
   and value in <p>/<div> that the generic .stApp p rule above
   otherwise wins over (label and value rendered the same size). */
[data-testid="stMetric"] {{
    background-color: {theme['surface']}; color: {font_color};
    border: 1px solid {theme['accent']}; border-top: 4px solid {theme['accent']};
    border-radius: 12px; padding: 16px 18px; min-height: 112px;
    box-shadow: 0 1px 4px rgba(0, 0, 0, .18); }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] > div,
[data-testid="stMetricLabel"] p {{
    color: {font_color} !important; font-family: {family};
    font-size: {max(11, round(size * 0.75))}px !important;
    font-weight: 700 !important; letter-spacing: .08em;
    text-transform: uppercase; opacity: .75; line-height: 1.3;
    white-space: normal !important; overflow: visible !important;
    text-overflow: clip !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div,
[data-testid="stMetricValue"] p {{
    color: {font_color} !important; font-family: {family};
    font-size: {round(size * 2.1)}px !important;
    font-weight: 850 !important; line-height: 1.08 !important;
    letter-spacing: -.02em; font-variant-numeric: tabular-nums;
    white-space: normal !important; overflow: visible !important;
    text-overflow: clip !important; }}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] p {{
    font-size: {max(12, round(size * 0.85))}px !important;
    font-weight: 650 !important; font-variant-numeric: tabular-nums; }}
.stApp a {{ color: {theme['accent']}; }}
/* Every button kind, not just .stButton: download/primary/form
   buttons kept Streamlit defaults and failed contrast on Dark/
   Charcoal accents (white on #ffb300 = 1.79:1). Foreground is
   chosen by measured contrast against the accent. */
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button,
button[kind="primary"], button[kind="secondary"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {{
    background-color: {theme['accent']};
    color: {readable_foreground(theme['accent'])};
    font-family: {family}; font-size: {size}px;
    border: 1px solid {readable_foreground(theme['accent'])}; }}
.stButton > button *, .stDownloadButton > button *,
button[kind="primary"] *, button[kind="secondary"] * {{
    color: {readable_foreground(theme['accent'])}; }}
.stButton > button:hover, .stDownloadButton > button:hover,
button[kind="primary"]:hover, button[kind="secondary"]:hover {{
    filter: brightness(1.12); }}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
button[kind="primary"]:focus-visible {{
    outline: 3px solid {font_color}; outline-offset: 2px; }}
.stButton > button:disabled, .stDownloadButton > button:disabled {{
    opacity: .55; }}
/* Dark remnants: Streamlit's light base theme leaks through widgets
   the container rules above do not reach — expander headers, alerts,
   select popovers, placeholders, dataframes, tabs, toasts. Cover
   them explicitly so Dark/Charcoal has no white patches. */
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *,
[data-testid="stAlert"], [data-testid="stAlertContainer"],
[data-testid="stAlert"] *, [data-testid="stToast"], [data-testid="stToast"] *,
[data-testid="stDialog"], [data-testid="stDialog"] *,
div[data-baseweb="popover"], div[data-baseweb="menu"],
ul[data-baseweb="menu"], li[data-baseweb="menu-option"],
div[data-baseweb="select"] *, div[data-baseweb="input"] *,
[data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] *,
[data-testid="stTextInput"] *, [data-testid="stTextArea"] *,
[data-testid="stNumberInput"] *, [data-testid="stDateInput"] *,
[data-testid="stColorPicker"] *, [data-testid="stSlider"] *,
[data-testid="stCheckbox"] *, [data-testid="stRadio"] *,
[data-testid="stTabs"] *, [data-testid="stFileUploader"] *,
[data-testid="stCaptionContainer"], [data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] *, [data-testid="stHeading"] *,
[data-testid="stMetricDelta"], [data-testid="stToolbar"] *,
[data-testid="stHeader"] *, [data-testid="stSidebarCollapseButton"] *,
[data-testid="stSidebarCollapsedControl"] * {{
    color: {font_color} !important; }}
[data-testid="stAlert"], [data-testid="stAlertContainer"],
div[data-baseweb="popover"], div[data-baseweb="menu"],
ul[data-baseweb="menu"], [data-testid="stToast"],
[data-testid="stDialog"] > div, [data-testid="stTabs"] [role="tablist"] {{
    background-color: {theme['surface']} !important; }}
li[data-baseweb="menu-option"]:hover,
li[aria-selected="true"][data-baseweb="menu-option"] {{
    background-color: {theme['bg']} !important; }}
.stApp input::placeholder, .stApp textarea::placeholder {{
    color: {font_color}; opacity: .65; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{
    background-color: {theme['surface']}; color: {font_color};
    --gdg-bg-cell: {theme['surface']}; --gdg-bg-header: {theme['bg']};
    --gdg-bg-header-has-focus: {theme['bg']};
    --gdg-text-dark: {font_color}; --gdg-text-medium: {font_color};
    --gdg-text-light: {font_color}; --gdg-border-color: {theme['accent']};
    --gdg-accent-color: {theme['accent']}; }}
[data-testid="stDataFrame"] *, [data-testid="stTable"] *,
[data-testid="stDataFrameToolbar"] * {{ color: {font_color} !important; }}
[data-testid="stTable"] th, [data-testid="stTable"] td {{
    background-color: {theme['surface']} !important;
    border-color: {theme['accent']} !important; }}
.stApp code, .stApp pre {{ background-color: {theme['surface']};
    color: {font_color}; }}
.stApp hr {{ border-color: {theme['accent']}; }}
div[data-baseweb="tag"] {{ background-color: {theme['accent']} !important;
    color: {readable_foreground(theme['accent'])} !important; }}
div[data-baseweb="tag"] * {{ color: {readable_foreground(theme['accent'])} !important; }}
/* ---- Dark expander: header must not stay white-on-light, and the
   chevron icon sits in its own flex slot instead of overlapping
   the title text. ---- */
[data-testid="stExpander"] details {{
    background-color: {theme['surface']} !important;
    border: 1px solid {theme['accent']}; border-radius: 10px; }}
[data-testid="stExpander"] summary {{
    display: flex !important; align-items: center; gap: .5rem;
    background-color: {theme['surface']} !important;
    color: {font_color} !important; padding: .65rem .9rem;
    border-radius: 10px; cursor: pointer; list-style: none; }}
[data-testid="stExpander"] summary:hover {{
    background-color: {theme['bg']} !important; }}
[data-testid="stExpander"] details[open] > summary {{
    border-bottom: 1px solid {theme['accent']};
    border-radius: 10px 10px 0 0; }}
[data-testid="stExpander"] summary > div,
[data-testid="stExpander"] summary p {{
    flex: 1 1 auto; min-width: 0; color: {font_color} !important;
    font-family: {family}; font-weight: 650; }}
[data-testid="stExpander"] summary svg {{ fill: {font_color}; flex: 0 0 auto; }}
/* ---- Dark dropdowns / inputs: control, value, placeholder,
   chevron, popover menu and options all on the theme surface. ---- */
div[data-baseweb="select"] > div, div[data-baseweb="input"],
[data-testid="stDateInput"] div[data-baseweb="input"],
[data-testid="stNumberInput"] div[data-baseweb="input"] {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important;
    border: 1px solid {theme['accent']} !important; border-radius: 8px; }}
div[data-baseweb="select"] > div > div,
div[data-baseweb="select"] [data-baseweb="value-container"],
div[data-baseweb="input"] > div {{
    background-color: transparent !important; color: {font_color} !important; }}
div[data-baseweb="select"] input, div[data-baseweb="input"] input {{
    color: {font_color} !important; caret-color: {font_color}; }}
div[data-baseweb="select"] svg, div[data-baseweb="input"] svg,
[data-testid="stSelectbox"] svg, [data-testid="stMultiSelect"] svg {{
    fill: {font_color} !important; color: {font_color} !important; }}
div[data-baseweb="popover"], div[data-baseweb="menu"],
ul[data-baseweb="menu"], div[data-baseweb="calendar"],
div[role="listbox"], ul[role="listbox"] {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important;
    border: 1px solid {theme['accent']} !important; border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, .35); }}
li[data-baseweb="menu-option"], div[role="option"], li[role="option"] {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important; }}
li[data-baseweb="menu-option"]:hover, div[role="option"]:hover,
li[aria-selected="true"][data-baseweb="menu-option"],
div[aria-selected="true"][role="option"] {{
    background-color: {theme['bg']} !important;
    color: {font_color} !important;
    box-shadow: inset 3px 0 0 {theme['accent']}; }}
div[data-baseweb="calendar"] * {{ color: {font_color} !important; }}
.stApp input[type="checkbox"], .stApp input[type="radio"] {{
    accent-color: {theme['accent']}; }}
[data-testid="stSlider"] [role="slider"] {{
    background-color: {theme['accent']} !important;
    border: 2px solid {font_color} !important; }}
/* ---- Dark tables: glide-data-grid canvas variables (full set, so
   header/hover/bubble/search states do not leak light) + st.table. */
[data-testid="stDataFrame"], [data-testid="stTable"] {{
    --gdg-accent-color: {theme['accent']};
    --gdg-accent-fg: {readable_foreground(theme['accent'])};
    --gdg-accent-light: {theme['bg']};
    --gdg-text-dark: {font_color}; --gdg-text-medium: {font_color};
    --gdg-text-light: {font_color}; --gdg-text-header: {font_color};
    --gdg-text-header-selected: {readable_foreground(theme['accent'])};
    --gdg-text-group-header: {font_color};
    --gdg-bg-cell: {theme['surface']};
    --gdg-bg-cell-medium: {theme['bg']};
    --gdg-bg-header: {theme['bg']};
    --gdg-bg-header-has-focus: {theme['bg']};
    --gdg-bg-header-hovered: {theme['surface']};
    --gdg-bg-group-header: {theme['bg']};
    --gdg-bg-group-header-hovered: {theme['surface']};
    --gdg-bg-bubble: {theme['bg']};
    --gdg-bg-bubble-selected: {theme['accent']};
    --gdg-bg-search-result: {theme['bg']};
    --gdg-border-color: {theme['accent']};
    --gdg-drilldown-border: {theme['accent']};
    --gdg-link-color: {theme['accent']};
    --gdg-font-family: {family};
    font-variant-numeric: tabular-nums; }}
[data-testid="stDataFrameToolbar"] button {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important; }}
[data-testid="stTable"] th {{
    background-color: {theme['bg']} !important;
    color: {font_color} !important; font-weight: 700;
    text-align: left; }}
[data-testid="stTable"] td {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important;
    font-variant-numeric: tabular-nums; }}
/* ---- Icon ligatures LAST so nothing above can override them:
   restore the Material Symbols font, fixed 1.25rem box, no wrap,
   own flex slot — the glyph renders, never its name as text. ---- */
[data-testid="stIconMaterial"], .material-icons,
.material-symbols-rounded, .material-symbols-outlined,
.material-symbols-sharp, span[class*="material-symbols"] {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined",
        "Material Icons" !important;
    font-weight: normal !important; font-style: normal !important;
    font-size: 1.25rem !important; line-height: 1 !important;
    letter-spacing: normal !important; text-transform: none !important;
    white-space: nowrap !important; word-wrap: normal !important;
    direction: ltr; -webkit-font-feature-settings: "liga";
    font-feature-settings: "liga"; -webkit-font-smoothing: antialiased;
    overflow: hidden !important; flex: 0 0 auto !important;
    width: 1.25rem; height: 1.25rem; display: inline-flex !important;
    align-items: center; justify-content: center;
    color: {font_color} !important; }}
[data-testid="stExpander"] summary [data-testid="stIconMaterial"] {{
    margin-left: auto; }}
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {{
    background-color: {theme['surface']} !important;
    color: {font_color} !important; border-radius: 8px;
    border: 1px solid {theme['accent']}; z-index: 1000001; }}
{_MOBILE_CSS}
</style>
"""


# ------------------------------------------------ dashboard customization
import base64
from dataclasses import asdict, dataclass

MAX_IMAGE_BYTES = 2 * 1024 * 1024  # logo/background cap, keeps exports light


def image_data_uri(data: bytes, filename: str = "") -> str:
    """Validate uploaded logo/background image -> data URI.

    Checks magic bytes (not just extension) and size; raises ValueError
    with a user-readable reason. Session/export only, never disk.
    """
    if not data:
        raise ValueError("That image file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(
            f"Image is {len(data) / 1e6:.1f} MB; limit is 2 MB so "
            "exports stay light. Compress/resize and retry.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    elif data.startswith(b"GIF8"):
        mime = "image/gif"
    else:
        raise ValueError("Only PNG, JPG, WEBP or GIF images are supported "
                         f"for logo/background (got {filename or 'unknown file'}).")
    return f"data:{mime};base64," + base64.b64encode(data).decode()


@dataclass
class DashboardCustomization:
    """User's dashboard identity: name/title, theme, logo, background,
    colors and font. Travels into HTML/PDF/Excel exports."""
    title: str = "AI Data Analyst Dashboard"
    subtitle: str = ""
    theme: str = "Light"
    font: str = "Default (sans)"
    font_color: str = ""          # "" = theme default
    accent_color: str = ""        # "" = theme accent
    background_color: str = ""    # "" = theme background
    text_size: int = DEFAULT_TEXT_SIZE
    logo_data_uri: str = ""
    background_image_data_uri: str = ""

    def validated(self) -> "DashboardCustomization":
        self.title = (self.title or "AI Data Analyst Dashboard").strip()[:120]
        self.subtitle = (self.subtitle or "").strip()[:200]
        if self.theme not in THEMES:
            self.theme = "Light"
        if self.font not in FONTS:
            self.font = "Default (sans)"
        for field in ("font_color", "accent_color", "background_color"):
            value = getattr(self, field) or ""
            setattr(self, field, value.lower() if _HEX.match(value) else "")
        # Stale-default guard: a color that is exactly ANOTHER theme's
        # default was carried over when the user switched themes (the
        # classic bug: Light's white background + Dark's light text =
        # invisible dashboard). Drop it so the new theme's own color
        # applies. Genuinely custom colors are untouched.
        current = THEMES[self.theme]
        if self.background_color in {t["bg"] for t in THEMES.values()} \
                and self.background_color != current["bg"]:
            self.background_color = ""
        if self.accent_color in {t["accent"] for t in THEMES.values()} \
                and self.accent_color != current["accent"]:
            self.accent_color = ""
        if self.font_color in {t["text"] for t in THEMES.values()} \
                and self.font_color != current["text"]:
            self.font_color = ""
        self.text_size = clamp_text_size(self.text_size)
        for field in ("logo_data_uri", "background_image_data_uri"):
            value = getattr(self, field) or ""
            if value and not value.startswith("data:image/"):
                setattr(self, field, "")
        return self

    @property
    def resolved_font_color(self) -> str:
        # Stale other-theme defaults never resolve (see validated()).
        if self.font_color in {t["text"] for t in THEMES.values()} \
                and self.font_color != THEMES[self.theme]["text"]:
            return THEMES[self.theme]["text"]
        return self.font_color or THEMES[self.theme]["text"]

    @property
    def resolved_accent(self) -> str:
        if self.accent_color in {t["accent"] for t in THEMES.values()} \
                and self.accent_color != THEMES[self.theme]["accent"]:
            return THEMES[self.theme]["accent"]
        return self.accent_color or THEMES[self.theme]["accent"]

    @property
    def resolved_background(self) -> str:
        if self.background_color in {t["bg"] for t in THEMES.values()} \
                and self.background_color != THEMES[self.theme]["bg"]:
            return THEMES[self.theme]["bg"]
        return self.background_color or THEMES[self.theme]["bg"]

    def readability_warning(self) -> str | None:
        if self.background_image_data_uri:
            return ("Background image is on — check text is still readable "
                    "over it; a light/dark font color may work better.")
        if not is_readable(self.resolved_font_color,
                           self.resolved_background):
            return (f"Font color {self.resolved_font_color} on background "
                    f"{self.resolved_background} is hard to read "
                    f"(contrast {contrast_ratio(self.resolved_font_color, self.resolved_background)}:1).")
        return None

    def css(self) -> str:
        base = build_css(self.theme, self.font, self.resolved_font_color,
                         self.text_size)
        extra = [".stApp, [data-testid=\"stAppViewContainer\"], "
                 "[data-testid=\"stHeader\"], .main, section.main, "
                 "[data-testid=\"stMainBlockContainer\"] "
                 f"{{ background-color: {self.resolved_background}; }}",
                 f".stApp a {{ color: {self.resolved_accent}; }}",
                 ".stButton > button, .stDownloadButton > button, "
                 "button[kind=\"primary\"], button[kind=\"secondary\"] "
                 f"{{ background-color: {self.resolved_accent}; "
                 f"color: {readable_foreground(self.resolved_accent)}; }}",
                 ".stButton > button *, .stDownloadButton > button *, "
                 "button[kind=\"primary\"] *, button[kind=\"secondary\"] * "
                 f"{{ color: {readable_foreground(self.resolved_accent)}; }}",
                 "[data-testid=\"stMetric\"] "
                 f"{{ border-color: {self.resolved_accent}; "
                 f"border-top-color: {self.resolved_accent}; }}",
                 "[data-testid=\"stExpander\"] details, "
                 "[data-testid=\"stExpander\"] summary, "
                 "div[data-baseweb=\"select\"] > div "
                 f"{{ border-color: {self.resolved_accent}; }}"]
        if self.background_image_data_uri:
            extra.append(
                ".stApp, [data-testid=\"stAppViewContainer\"] "
                "{ background-image: url("
                f"{self.background_image_data_uri}); background-size: cover; "
                "background-position: center; background-attachment: fixed; }")
        return base.replace("</style>", "\n".join(extra) + "\n</style>")

    def to_export(self) -> dict:
        return asdict(self.validated())

    @classmethod
    def from_export(cls, data: dict | None) -> "DashboardCustomization":
        if not data:
            return cls()
        allowed = {k: v for k, v in data.items()
                   if k in cls.__dataclass_fields__}
        return cls(**allowed).validated()
