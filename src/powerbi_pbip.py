"""Experimental Power BI Project (PBIP) generator.

PBIP is Microsoft's folder-based project format (TMDL semantic model +
PBIR report definition) that Power BI Desktop can open, edit, save as
.pbix and publish. We generate:
  <Name>.pbip
  <Name>.SemanticModel/  (.platform, definition.pbism,
                          definition/model.tmdl, tables/Data.tmdl)
  <Name>.Report/         (.platform, definition.pbir,
                          definition/report.json, pages + visuals)

The cleaned data is embedded base64 in the M partition so the project
is self-contained (privacy: it embeds rows — share accordingly).

Honesty note: PBIP/PBIR schemas are versioned and Desktop is the only
true validator. This generator follows the documented structure and
is unit-tested for internal consistency, but it has NOT been verified
by opening it in Power BI Desktop in this environment. The plain
DAX + Power Query + CSV pack remains the guaranteed fallback.
"""
from __future__ import annotations

import base64
import io
import json
import re
import uuid
import zipfile

import pandas as pd

from src.analyzer import profile
from src.powerbi import (MAX_PACK_ROWS, powerbi_measures,
                         primary_category_column,
                         primary_measure_labels,
                         slicer_category_column)

_PLATFORM_SCHEMA = ("https://developer.microsoft.com/json-schemas/"
                    "fabric/gitIntegration/platformProperties/2.0.0/"
                    "schema.json")


def _platform(kind: str, name: str) -> str:
    return json.dumps({
        "$schema": _PLATFORM_SCHEMA,
        "metadata": {"type": kind, "displayName": name},
        "config": {"version": "2.0", "logicalId": str(uuid.uuid4())},
    }, indent=2)


def _tmdl_type(series: pd.Series, is_date: bool) -> str:
    if is_date or pd.api.types.is_datetime64_any_dtype(series):
        return "dateTime"
    if pd.api.types.is_integer_dtype(series):
        return "int64"
    if pd.api.types.is_float_dtype(series):
        return "double"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    return "string"


def _quote_tmdl(name: str) -> str:
    return "'" + str(name).replace("'", "''") + "'"


def semantic_model_tmdl(df: pd.DataFrame) -> tuple[str, str]:
    """Return (model.tmdl, tables/Data.tmdl)."""
    prof = profile(df)
    model = (
        "model Model\n"
        "\tculture: en-US\n"
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3\n"
        "\tsourceQueryCulture: en-US\n"
        "\tdataAccessOptions\n"
        "\t\tlegacyRedirects\n"
        "\t\treturnErrorValuesAsNull\n\n"
        "annotation PBI_QueryOrder = [\"Data\"]\n")
    data = df.head(MAX_PACK_ROWS)
    csv_b64 = base64.b64encode(
        data.to_csv(index=False).encode()).decode()
    # Wrap base64 so no single M line is enormous.
    chunks = [csv_b64[i:i + 100] for i in range(0, len(csv_b64), 100)]
    b64_expr = " &\n\t\t\t\t".join(f'"{c}"' for c in chunks)
    lines = ["table Data", ""]
    for col in df.columns:
        dtype = _tmdl_type(df[col], col in prof.date_cols)
        lines += [f"\tcolumn {_quote_tmdl(col)}",
                  f"\t\tdataType: {dtype}"]
        if col in prof.date_cols:
            lines.append("\t\tformatString: yyyy-mm-dd")
        if col not in prof.numeric_cols:
            # Categories/dates/IDs must not be implicitly summed
            # when dragged into a visual; measures carry aggregation.
            lines.append("\t\tsummarizeBy: none")
        lines += [f"\t\tsourceColumn: {_quote_tmdl(col)}", ""]
    # Measures in stakeholder-relevance order with format strings:
    # currency (only when the file states one), percent fractions
    # as 0.0%, units from the column name.  The DAX itself carries
    # the semantics (weighted call rates, latest close, ...).
    lines += ["\tmeasure Records = COUNTROWS('Data')",
              "\t\tformatString: #,##0"]
    for spec in powerbi_measures(df):
        lines.append(f"\tmeasure {_quote_tmdl(spec['label'])} = "
                     f"{spec['expression']}")
        lines.append(f"\t\tformatString: {spec['format_string']}")
    lines += [
        "",
        "\tpartition Data = m",
        "\t\tmode: import",
        "\t\tsource =",
        "\t\t\tlet",
        "\t\t\t\tCsvBytes = Binary.FromText(",
        f"\t\t\t\t{b64_expr},",
        "\t\t\t\t\tBinaryEncoding.Base64),",
        "\t\t\t\tSource = Csv.Document(CsvBytes, "
        "[Delimiter = \",\", Encoding = 65001, "
        "QuoteStyle = QuoteStyle.Csv]),",
        "\t\t\t\tPromoted = Table.PromoteHeaders(Source, "
        "[PromoteAllScalars = true])",
        "\t\t\tin",
        "\t\t\t\tPromoted",
        "",
        "\tannotation PBI_ResultType = Table",
        "",
    ]
    return model, "\n".join(lines)


def _visual(visual_type: str, x: int, y: int, w: int, h: int,
            projections: dict) -> dict:
    return {
        "$schema": ("https://developer.microsoft.com/json-schemas/"
                    "fabric/item/report/definition/visualContainer/"
                    "2.0.0/schema.json"),
        "name": uuid.uuid4().hex[:20],
        "position": {"x": x, "y": y, "z": 0, "width": w, "height": h,
                     "tabOrder": 0},
        "visual": {"visualType": visual_type,
                   "query": {"queryState": projections},
                   "drillFilterOtherVisuals": True},
    }


def _measure_ref(measure: str) -> dict:
    return {"projections": [{"field": {"Measure": {
        "Expression": {"SourceRef": {"Entity": "Data"}},
        "Property": measure}}, "queryRef": f"Data.{measure}"}]}


def _column_ref(column: str) -> dict:
    return {"projections": [{"field": {"Column": {
        "Expression": {"SourceRef": {"Entity": "Data"}},
        "Property": column}}, "queryRef": f"Data.{column}"}]}


def report_files(df: pd.DataFrame, name: str) -> dict:
    """PBIR report definition: one 1280x720 page.

    Cards, bar and line all use the primary (most relevant) measure
    — sales, not quantity; latest close, not average open; the call
    funnel, not a rate average.  The bar category is a meaningful
    low-cardinality column (category/region/symbol...), never a
    high-cardinality person column such as customer_name, and a
    slicer is added only when a safe low-cardinality category
    exists.  Every visual fits inside the page.
    """
    prof = profile(df)
    primary = primary_measure_labels(df, 4)
    # Call-funnel files: Incoming/Answered/Abandoned/Answer Rate are
    # the cards; a Records card would just repeat the row count.
    call_funnel = primary[:1] == ["Total Incoming Calls"]
    cards = primary[:4] if call_funnel else \
        (["Records"] + primary[:3])[:4]
    bar_cat = primary_category_column(df)
    slicer_cat = slicer_category_column(df, exclude=bar_cat)
    visuals = {}
    # With a slicer the four cards narrow so the slicer tile fits
    # on the same top row; without one cards keep full width.
    card_w = 220 if slicer_cat else 280
    card_step = 240 if slicer_cat else 300
    for i, measure in enumerate(cards):
        v = _visual("card", 20 + i * card_step, 20, card_w, 140,
                    {"Values": _measure_ref(measure)})
        visuals[v["name"]] = v
    if slicer_cat:
        v = _visual("slicer", 980, 20, 280, 140,
                    {"Values": _column_ref(slicer_cat)})
        visuals[v["name"]] = v
    if primary and bar_cat:
        v = _visual("barChart", 20, 190, 610, 460,
                    {"Category": _column_ref(bar_cat),
                     "Y": _measure_ref(primary[0])})
        visuals[v["name"]] = v
    if primary and prof.date_cols:
        # No bar category: the trend takes the full width instead
        # of leaving half the page empty.
        x, w = (650, 610) if bar_cat else (20, 1240)
        v = _visual("lineChart", x, 190, w, 460,
                    {"Category": _column_ref(prof.date_cols[0]),
                     "Y": _measure_ref(primary[0])})
        visuals[v["name"]] = v
    page_id = uuid.uuid4().hex[:20]
    files = {
        "definition/report.json": json.dumps({
            "$schema": ("https://developer.microsoft.com/json-schemas/"
                        "fabric/item/report/definition/report/2.0.0/"
                        "schema.json"),
            "themeCollection": {"baseTheme": {
                "name": "CY24SU10", "reportVersionAtImport": "5.63",
                "type": "SharedResources"}},
            "resourcePackages": [],
            "settings": {"useStylableVisualContainerHeader": True},
        }, indent=2),
        "definition/pages/pages.json": json.dumps({
            "$schema": ("https://developer.microsoft.com/json-schemas/"
                        "fabric/item/report/definition/pagesMetadata/"
                        "1.0.0/schema.json"),
            "pageOrder": [page_id], "activePageName": page_id,
        }, indent=2),
        f"definition/pages/{page_id}/page.json": json.dumps({
            "$schema": ("https://developer.microsoft.com/json-schemas/"
                        "fabric/item/report/definition/page/2.0.0/"
                        "schema.json"),
            "name": page_id, "displayName": "Dashboard",
            "displayOption": "FitToPage", "height": 720, "width": 1280,
        }, indent=2),
    }
    for vid, visual in visuals.items():
        files[f"definition/pages/{page_id}/visuals/{vid}/visual.json"] \
            = json.dumps(visual, indent=2)
    return files


def build_pbip_zip(df: pd.DataFrame, name: str = "AIDataAnalyst") -> bytes:
    """Zip of a PBIP project folder (experimental, see module note)."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "", name) or "AIDataAnalyst"
    model_tmdl, table_tmdl = semantic_model_tmdl(df)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{safe}/{safe}.pbip", json.dumps({
            "version": "1.0",
            "artifacts": [{"report": {"path": f"{safe}.Report"}}],
            "settings": {"enableAutoRecovery": True},
        }, indent=2))
        sm = f"{safe}/{safe}.SemanticModel"
        zf.writestr(f"{sm}/.platform",
                    _platform("SemanticModel", safe))
        zf.writestr(f"{sm}/definition.pbism", json.dumps({
            "$schema": ("https://developer.microsoft.com/json-schemas/"
                        "fabric/item/semanticModel/definitionProperties/"
                        "1.0.0/schema.json"),
            "version": "4.0", "settings": {},
        }, indent=2))
        zf.writestr(f"{sm}/definition/model.tmdl", model_tmdl)
        zf.writestr(f"{sm}/definition/tables/Data.tmdl", table_tmdl)
        rep = f"{safe}/{safe}.Report"
        zf.writestr(f"{rep}/.platform", _platform("Report", safe))
        zf.writestr(f"{rep}/definition.pbir", json.dumps({
            "$schema": ("https://developer.microsoft.com/json-schemas/"
                        "fabric/item/report/definitionProperties/1.0.0/"
                        "schema.json"),
            "version": "4.0",
            "datasetReference": {"byPath": {
                "path": f"../{safe}.SemanticModel"}},
        }, indent=2))
        for path, content in report_files(df, safe).items():
            zf.writestr(f"{rep}/{path}", content)
        zf.writestr(f"{safe}/README-PBIP.md", f"""# {safe} — Power BI Project (PBIP, experimental)

1. Unzip this folder.
2. Open `{safe}.pbip` in Power BI Desktop (recent version with PBIP
   support enabled: File > Options > Preview features > Power BI
   Project (.pbip) save option).
3. Refresh if prompted — data is embedded in the semantic model.
4. The Dashboard page opens with KPI cards for the primary
   measures, a bar chart of the primary measure by the main
   low-cardinality category, a line chart over time and a slicer
   when a safe category exists. Measures carry format strings
   (currency only when your file states one, percent, units).
5. Edit visuals/measures, then Save As `.pbix` or Publish.

**Privacy:** the semantic model embeds the cleaned data rows. Share
only with people allowed to see that data.

**Verification status:** structure follows Microsoft's documented
PBIP/TMDL/PBIR layout and is unit-tested for internal consistency,
but it was not opened in Power BI Desktop by the generator. If your
Desktop version rejects it, use the fallback Power BI pack
(cleaned CSV + DAX + Power Query) from the same export section.
""")
    return buffer.getvalue()
