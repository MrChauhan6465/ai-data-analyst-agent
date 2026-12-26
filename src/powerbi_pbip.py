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

from src.analyzer import measure_kind, pretty_label, profile
from src.powerbi import MAX_PACK_ROWS, _dax_name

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
                  f"\t\tdataType: {dtype}",
                  f"\t\tsourceColumn: {col}", ""]
    lines.append("\tmeasure Records = COUNTROWS('Data')")
    for col in prof.numeric_cols[:15]:
        kind = measure_kind(df, col)
        name = _dax_name(col)
        if kind == "flow":
            expr = f"SUM('Data'[{col}])"
            label = f"Total {name}"
        elif kind == "cumulative" and prof.date_cols:
            d = prof.date_cols[0]
            expr = (f"CALCULATE(SUM('Data'[{col}]), FILTER('Data', "
                    f"'Data'[{d}] = MAX('Data'[{d}])))")
            label = f"Latest {name}"
        else:
            expr = f"AVERAGE('Data'[{col}])"
            label = f"Average {name}"
        lines.append(f"\tmeasure {_quote_tmdl(label)} = {expr}")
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
    """PBIR report definition: one page, KPI cards + breakdown chart."""
    prof = profile(df)
    measures = ["Records"]
    for col in prof.numeric_cols[:3]:
        kind = measure_kind(df, col)
        prefix = {"flow": "Total", "cumulative": "Latest"}.get(
            kind, "Average")
        measures.append(f"{prefix} {_dax_name(col)}")
    visuals = {}
    for i, measure in enumerate(measures[:4]):
        v = _visual("card", 20 + i * 300, 20, 280, 140,
                    {"Values": _measure_ref(measure)})
        visuals[v["name"]] = v
    cats = [c for c in prof.categorical_cols
            if c not in prof.id_cols][:1]
    if cats and len(measures) > 1:
        v = _visual("barChart", 20, 190, 700, 420,
                    {"Category": _column_ref(cats[0]),
                     "Y": _measure_ref(measures[1])})
        visuals[v["name"]] = v
    if prof.date_cols and len(measures) > 1:
        v = _visual("lineChart", 740, 190, 700, 420,
                    {"Category": _column_ref(prof.date_cols[0]),
                     "Y": _measure_ref(measures[1])})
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
4. Edit visuals/measures, then Save As `.pbix` or Publish.

**Privacy:** the semantic model embeds the cleaned data rows. Share
only with people allowed to see that data.

**Verification status:** structure follows Microsoft's documented
PBIP/TMDL/PBIR layout and is unit-tested for internal consistency,
but it was not opened in Power BI Desktop by the generator. If your
Desktop version rejects it, use the fallback Power BI pack
(cleaned CSV + DAX + Power Query) from the same export section.
""")
    return buffer.getvalue()
