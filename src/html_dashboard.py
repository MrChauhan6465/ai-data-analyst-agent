"""Single-file interactive HTML dashboard export (MAIN export format).

One .html file the user can open locally, email, or share — no server,
no internet, no CDN libraries. The data, filters and charts are all
embedded:

- Filter controls (category dropdowns + date range) are VISIBLE at the
  top, and a "Filters applied" banner always shows the current
  selections, so anyone receiving the file can see exactly how the
  data was filtered.
- Changing a filter instantly recomputes KPI cards and every chart.
- Filter state is written into the URL hash (#filters=...) so a copied
  link reopens with the same filters; "Copy share link" + "Download
  filtered CSV" buttons help distribution.
- Each chart starts in its best-fit type (donut for share, bar for
  ranking, line for time) and has a type switcher.
- Bullet insights (what is wrong / future / actions) are embedded.

Built in memory as bytes for download; nothing is written to disk by
the app. Note for sharing: the embedded rows travel with the file, so
share it only with people allowed to see that data.
"""
from __future__ import annotations

import html
import json
from datetime import date

import pandas as pd

from src.agent import is_id_like
from src.analyzer import (JUNK_CATEGORY_VALUES, currency_symbol,
                          data_definitions, measure_kind, pick_measure,
                          pretty_label, profile, _entity_col)
from src.dashboard import (bullet_insights, dashboard_charts,
                           dashboard_kpi_specs, dashboard_kpis)
from src.forecast import forecast as single_forecast
from src.cleaning import validate_data
from src.customer_analytics import industry_analytics

MAX_EMBED_ROWS = 20000


def _jsonable(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, float) and value in (float("inf"), float("-inf")):
        return None  # Infinity is invalid JSON and breaks the page
    if isinstance(value, (bytes, bytearray)):
        return f"<binary {len(value)} bytes>"
    if isinstance(value, bool):
        return str(value)  # filter options are "True"/"False" labels
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    if hasattr(value, "item"):
        return value.item()
    return value


def export_interactive_html(df: pd.DataFrame, title: str = "AI Data Analyst Dashboard",
                            initial_filters: dict | None = None,
                            chart_count: int | None = None,
                            horizon: int = 3,
                            measure: str | None = None,
                            custom_charts: list | None = None,
                            customization: dict | None = None) -> bytes:
    """Return the standalone interactive dashboard as HTML bytes."""
    prof = profile(df)
    if measure not in prof.numeric_cols:
        measure = pick_measure(df, prof)
    date_col = prof.date_cols[0] if prof.date_cols else None
    filter_cols = [c for c in prof.categorical_cols
                   if c not in prof.id_cols and not is_id_like(c)
                   and 1 < df[c].nunique() <= 50]
    _range_candidates = ([measure] if measure else []) + [
        c for c in prof.numeric_cols if c != measure]
    range_filter_cols = []
    for _c in _range_candidates:
        if _c in prof.id_cols or is_id_like(_c):
            continue
        _vals = pd.to_numeric(df[_c], errors="coerce").dropna()
        if len(_vals) and _vals.nunique() > 1:
            range_filter_cols.append({
                "col": _c, "label": pretty_label(_c),
                "min": float(_vals.min()),
                "max": float(_vals.max())})
        if len(range_filter_cols) >= 3:
            break
    charts = dashboard_charts(df, chart_count=chart_count)
    bullets = bullet_insights(df, horizon=horizon, measure=measure)
    fc = single_forecast(df, horizon=horizon, measure=measure)
    _price = next((c for c in prof.numeric_cols
                   if "price" in c.lower() and "cost" not in c.lower()), None)
    _qty = next((c for c in prof.numeric_cols
                 if any(h in c.lower() for h in ("quantity", "qty", "units"))), None)
    _order_id = next((c for c in prof.id_cols if "order" in c.lower()), None)

    _ind = industry_analytics(df)
    def _records(frame, limit=15):
        if frame is None or len(frame) == 0:
            return []
        return [{k: _jsonable(v) for k, v in row.items()}
                for row in frame.head(limit).to_dict("records")]
    industry = {
        "prioritySummary": _ind["priority"]["summary"],
        "priority": _records(_ind["priority"]["table"], 8),
        "validationSummary": validate_data(df)["summary"],
        "sections": [],
    }
    for _key, _title, _tbl in (
            ("rfm", "👥 Customer RFM segments",
             _ind["rfm"].get("segments")),
            ("cohort", "📅 Cohort retention %", _ind["cohort"].get("table")),
            ("churn", "⚠️ Churn risk — save list", _ind["churn"].get("table")),
            ("alerts", "🚨 Anomaly alerts", _ind["alerts"].get("table"))):
        _sec = _ind[_key]
        industry["sections"].append({
            "title": _title,
            "summary": _sec.get("summary") or _sec.get("reason") or "",
            "rows": _records(_tbl, 15)})
    _domain = _ind.get("domain") or {}
    if _domain.get("ok"):
        industry["sections"].append({
            "title": _domain.get("title", "Domain analytics"),
            "summary": _domain.get("summary", "") + " "
                       + _domain.get("limits", ""),
            "rows": _records(_domain.get("table"), 15)})
        _geo = _domain.get("geo")
        if _geo and _geo.get("ok"):
            industry["sections"].append({
                "title": _geo.get("title", "Geo"),
                "summary": _geo.get("summary", ""),
                "rows": _records(_geo.get("table"), 15)})
    _email = _ind["email_crm"]
    industry["sections"].append({
        "title": "📧 Email / CRM funnel",
        "summary": _email.get("summary") or _email.get("reason") or "",
        "rows": ([{"metric": k, "value": v}
                  for k, v in _email["kpis"].items()]
                 if _email.get("ok") else [])})
    if len(df) > MAX_EMBED_ROWS:
        # Systematic sample across the WHOLE file: head(20000) of a
        # sorted file silently drops every later category, and the
        # filtered KPIs then disagree with the Python totals.
        step = len(df) / MAX_EMBED_ROWS
        embedded = df.iloc[[int(i * step)
                            for i in range(MAX_EMBED_ROWS)]]
    else:
        embedded = df
    rows = [{col: _jsonable(row[col]) for col in df.columns}
            for row in embedded.to_dict("records")]
    config = {
        "title": title,
        "generated": str(date.today()),
        "measure": measure,
        "measureKind": measure_kind(df, measure) if measure else "flow",
        # Symbol only when the file states the currency (never assumed).
        "currencySymbol": currency_symbol(df),
        "entityCol": _entity_col(df, prof),
        "dateCol": date_col,
        "columns": list(df.columns),
        "numericCols": prof.numeric_cols,
        "filterCols": filter_cols,
        # Stakeholder labels for every control: snake_case column
        # names never reach the reader.
        "columnLabels": {c: pretty_label(c) for c in df.columns},
        "dateLabel": pretty_label(date_col) if date_col else "Date",
        "kpiSpecs": dashboard_kpi_specs(df),
        "filterOptions": {c: sorted({str(v) for v in df[c].dropna().unique()
                                     if str(v).strip().lower()
                                     not in JUNK_CATEGORY_VALUES})
                          for c in filter_cols},
        "rangeFilterCols": range_filter_cols,
        "initialFilters": initial_filters or {},
        "totalRows": len(df),
        "embeddedRows": len(embedded),
        "charts": [{"title": c["title"], "kind": c["kind"],
                    "purpose": c["purpose"], "defaultChart": c["default_chart"],
                    "subtitle": c.get("subtitle") or c["reason"],
                    "reason": c["reason"], "measure": c["measure"],
                    "groupBy": c["group_by"],
                    "aggregation": c.get("aggregation", "sum"),
                    "entity": c.get("entity"),
                    "seriesEntity": c.get("series_entity"),
                    "series": c["y"] if isinstance(c.get("y"), list)
                    else None,
                    "combine": c.get("combine", "mean"),
                    "denominator": c.get("denominator"),
                    "columns": c.get("columns"),
                    "valueFormat": c.get("value_format", "number"),
                    "valueScale": c.get("value_scale", 1.0),
                    "bandUnit": c.get("band_unit", ""),
                    "bandPrefix": c.get("band_prefix", ""),
                    "groupByLabel": ("Month" if c["group_by"] == "__month__"
                                     else "Band" if c["group_by"] in
                                     ("__distribution__", "band")
                                     else pretty_label(c["group_by"])
                                     if c["group_by"] else ""),
                    "axisLabel": c.get("axis_label", ""),
                    "order": [str(v) for v in c["data"][c["x"]].tolist()]
                    if c["x"] in c["data"].columns else []} for c in charts],
        "definitions": data_definitions(df),
        "forecast": ({"model": fc.get("model"), "method": fc.get("method"),
                      "limits": fc.get("limits"),
                      "benchmark": fc.get("benchmark"),
                      "measure": pretty_label(fc.get("measure")),
                      "periodLabel": fc.get("period_label"),
                      "aggregation": fc.get("aggregation"), "periodWord": fc.get("period_word"),
                      "currencySymbol": (currency_symbol(df) if any(
                          h in str(fc.get("measure") or "").lower()
                          for h in ("sales", "profit", "revenue",
                                    "amount", "price", "close", "open",
                                    "high", "low", "salary", "cost",
                                    "fees")) else ""),
                      "totalPredicted": fc.get("total_predicted"),
                      "totalLower": fc.get("total_lower"),
                      "totalUpper": fc.get("total_upper"),
                      "rows": fc["forecast"].to_dict("records")}
                     if fc.get("ok") else {"reason": fc.get("reason")}),
        "priceCol": _price, "qtyCol": _qty, "orderIdCol": _order_id,
        "derivedNote": ("* Sales/Profit calculated from price × quantity "
                        "(minus discount/cost) because the file had no "
                        "sales column."
                        if any("(derived)" in c for c in df.columns) else ""),
        "kpis": dashboard_kpis(df),
        "bullets": bullets,
        "industry": industry,
        "customCharts": custom_charts or [],
        "customization": customization or {},
    }
    payload = json.dumps({"config": config, "rows": rows},
                         ensure_ascii=False, default=str)
    # A literal "</script>" inside data must not break out of the tag.
    payload = payload.replace("</", "<\\/")

    safe_title = html.escape(title)
    page = _TEMPLATE.replace("__TITLE__", safe_title).replace(
        "__PAYLOAD__", payload)
    return page.encode("utf-8")


_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#eef2f6;--card:#ffffff;--surface:#f2f6fa;--ink:#14202e;
 --muted:#52657a;--accent:#2563eb;--accent-ink:#ffffff;--header:#1f4e79;
 --header-ink:#ffffff;--border:#d7e0ea;--grid:#dbe3ec}
*{box-sizing:border-box}
body{font-family:-apple-system,'Segoe UI',Roboto,Arial,sans-serif;margin:0;
 background:var(--bg);color:var(--ink);font-size:16px;line-height:1.5;
 font-variant-numeric:tabular-nums}
header{background:var(--header);color:var(--header-ink);padding:30px 36px}
header h1{margin:0;font-size:34px;line-height:1.15;font-weight:800;
 letter-spacing:-.02em;color:var(--header-ink)}
header p{margin:7px 0 0;opacity:.92;font-size:15px;color:var(--header-ink)}
main{max-width:1280px;margin:0 auto;padding:24px 24px 40px}
.card{background:var(--card);color:var(--ink);border:1px solid var(--border);
 border-radius:16px;padding:24px;margin:20px 0;
 box-shadow:0 2px 10px rgba(20,32,46,.06)}
.card h2{margin:0 0 16px;font-size:21px;font-weight:800;letter-spacing:-.01em;
 color:var(--ink)}
.card h3{margin:18px 0 8px;font-size:16px;font-weight:750;color:var(--ink)}
/* KPI hierarchy: the numbers are the headline, labels support them */
#kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));gap:14px}
.kpi{background:var(--surface);border:1px solid var(--border);
 border-top:4px solid var(--accent);border-radius:14px;padding:17px 19px;
 min-height:104px}
.kpi span{display:block;font-size:11.5px;font-weight:750;letter-spacing:.09em;
 text-transform:uppercase;color:var(--muted)}
.kpi b{display:block;font-size:clamp(28px,4vw,37px);overflow-wrap:anywhere;line-height:1.12;font-weight:850;
 letter-spacing:-.02em;color:var(--ink);margin:7px 0 3px;
 font-variant-numeric:tabular-nums}
.kpi small{display:block;font-size:12.5px;color:var(--muted);overflow-wrap:anywhere;
 font-variant-numeric:tabular-nums}
/* Controls stay compact so data dominates, not the form */
.filterCard{padding:16px 20px}
.filterCard h2{font-size:15px;margin-bottom:10px}
#filterSummary{font-size:15px;font-weight:800;cursor:pointer;margin-left:5px;
 padding:4px 0;list-style-position:outside}
#filterDetails:not([open]) #filterSummary{padding-bottom:2px}
#filters{margin-top:10px}
#filters{display:flex;flex-wrap:wrap;gap:10px;align-items:end}
#filters label{display:flex;flex-direction:column;gap:3px;font-size:11px;
 font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
select,input{height:36px;padding:6px 9px;border:1px solid var(--border);
 border-radius:8px;background:var(--card);color:var(--ink);font-size:13.5px}
button{padding:7px 13px;border:1px solid transparent;border-radius:8px;
 background:var(--accent);color:var(--accent-ink);cursor:pointer;
 font-size:13px;font-weight:650}
button.secondary{background:var(--surface);color:var(--ink);
 border-color:var(--border)}
.filterActions{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 0}
#filterBanner{background:var(--surface);border-left:4px solid var(--accent);
 border-radius:8px;padding:9px 13px;font-size:13.5px;margin:12px 0 0;color:var(--ink)}
details.shareNote{margin-top:10px;font-size:12.5px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:18px}
.grid .card{margin:0}
.chartHead{display:flex;justify-content:space-between;align-items:center;gap:10px}
.chartHead h3{margin:0;font-size:17px}
.chartHead select{height:32px;font-size:12.5px;padding:4px 7px}
.reason{color:var(--muted);font-size:12.5px;line-height:1.5}
canvas{width:100%;height:320px}
#tableWrap,.tableWrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;
 font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;text-align:left;border-bottom:1px solid var(--border);
 vertical-align:top;color:var(--ink)}
th{background:var(--surface);color:var(--muted);font-size:11.5px;font-weight:750;
 letter-spacing:.06em;text-transform:uppercase;white-space:nowrap}
tbody tr:nth-child(even) td{background:var(--surface)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
ul{margin:6px 0;padding-left:20px} li{margin:8px 0;font-size:15px;line-height:1.55}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}
.cols .card{margin:0;border-top:5px solid var(--accent)}
.cols .card:nth-child(1){border-top-color:#c0392b}
.cols .card:nth-child(2){border-top-color:#7d3c98}
.cols .card:nth-child(3){border-top-color:#2e7d32}
.callout{background:var(--surface);border-left:5px solid var(--accent);
 border-radius:10px;padding:15px 17px;font-size:16px;line-height:1.6;
 font-weight:600;color:var(--ink)}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;
 font-weight:800;letter-spacing:.03em;white-space:nowrap}
.pill-p1,.pill-high{background:#fde8e8;color:#991b1b;border:1px solid #f3b4b4}
.pill-p2,.pill-medium{background:#fef3d8;color:#92400e;border:1px solid #f0d48a}
.pill-p3,.pill-low{background:var(--surface);color:var(--muted);
 border:1px solid var(--border)}
@media(max-width:640px){main{padding:14px}header{padding:22px}
 header h1{font-size:27px}.card{padding:18px}
 #kpis{grid-template-columns:repeat(2,1fr);gap:10px}
 .kpi{padding:13px 14px;min-height:88px}
 .kpi span{font-size:10.5px}.kpi b{font-size:23px}
 .kpi small{font-size:11.5px}}
@media print{button,#filters,.filterCard{display:none}body{background:#fff}
 .card{box-shadow:none;break-inside:avoid}}
</style>
</head>
<body>
<header><img id="logo" alt="logo" style="display:none;max-height:64px;max-width:220px">
<h1>__TITLE__</h1><p id="customSubtitle"></p>
<p id="subtitle"></p></header>
<main>
 <section class="card filterCard">
  <details id="filterDetails" open>
  <summary id="filterSummary">🔎 Filters</summary>
  <div id="filters"></div>
  <p id="filterBanner"></p>
  <p class="filterActions"><button id="copyLink">🔗 Copy share link</button>
     <button id="downloadCsv" class="secondary">⬇️ Download filtered CSV</button>
     <button id="resetFilters" class="secondary">Reset</button></p>
  <details class="shareNote"><summary>How sharing works</summary>
  <p>Send this single HTML file, or copy the share link after opening it
  from a hosted location. Filter selections are shown above and saved in
  the link. Data rows are embedded in this file — share only with people
  allowed to see them.</p></details>
  </details>
 </section>
 <section class="card"><h2>📊 Key numbers</h2><div id="kpis"></div>
  <details class="shareNote"><summary>📖 Definitions</summary>
  <ul id="definitions"></ul></details></section>
 <section class="card"><h2>🎯 Executive summary — prioritised insights</h2>
  <p id="prioritySummary" class="callout"></p>
  <div id="priorityTable" class="tableWrap"></div>
  <h3>🧹 Data validation</h3><p id="validationSummary"></p></section>
 <section class="grid" id="charts"></section>
 <p class="reason" id="insightNote">Insights, forecast and industry sections below describe ALL data
  (unfiltered). Key numbers, charts and the data preview update with filters.</p>
 <section class="cols">
  <div class="card"><h2>⚠️ What is wrong</h2><ul id="wrong"></ul></div>
  <div class="card"><h2>🔮 Future insights</h2><ul id="future"></ul></div>
  <div class="card"><h2>✅ What to do</h2><ul id="actions"></ul></div>
 </section>
 <section class="card"><h2>🔮 Forecast (single named model)</h2>
  <p id="forecastMeta" class="callout"></p><div id="forecastTable" class="tableWrap"></div></section>
 <section id="industrySections"></section>
 <section class="card"><h2>🛠️ Your custom dashboard (chart builder)</h2>
  <div id="customCharts"></div></section>
 <section class="card"><h2>Filtered data preview</h2>
  <p id="rowCount" class="reason"></p><div id="tableWrap"></div></section>
</main>
<script>
const DATA = __PAYLOAD__;
const CFG = DATA.config, ROWS = DATA.rows;
const COLORS = ["#2563eb","#e67e22","#2e7d32","#8e44ad","#c0392b","#16a085",
                "#d4ac0d","#7d3c98","#2e86c1","#ba4a00"];
let state = {filters:{}, ranges:{}, dateFrom:"", dateTo:"", chartTypes:{}};
CFG.charts.forEach((c,i)=>state.chartTypes[i]=c.defaultChart);

function fmt(n){const v=Number(n||0);const dec=(Math.abs(v)<100&&!Number.isInteger(v))?2:0;return v.toLocaleString("en-IN",{minimumFractionDigits:dec,maximumFractionDigits:dec});}
function fmtCompact(n){const a=Math.abs(Number(n||0)),s=Number(n)<0?"-":"";
 if(a>=1e7)return s+(a/1e7).toFixed(2)+" Cr";
 if(a>=1e5)return s+(a/1e5).toFixed(2)+" L"; return fmt(n);}
function colorFor(label){let h=0;const t=String(label);
 for(let i=0;i<t.length;i++)h=(h*31+t.charCodeAt(i))>>>0;
 return COLORS[h%COLORS.length];}
function prettyCol(c){return (CFG.columnLabels&&CFG.columnLabels[c])
  || String(c==null?"":c).replace(/_/g," ")
     .replace(/\\b\\w/g,ch=>ch.toUpperCase());}
function esc(s){return String(s==null?"":s).replace(/[&<>"']/g,
  c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}

function loadInitialState(){
  // URL hash wins (shared link), then filters baked in at export time.
  let initial = CFG.initialFilters || {};
  if(location.hash.startsWith("#filters=")){
    try{ initial = JSON.parse(decodeURIComponent(location.hash.slice(9))); }
    catch(e){}
  }
  CFG.filterCols.forEach(c=>{
    const v = initial[c];
    state.filters[c] = Array.isArray(v) ? v.map(String)
      : (v ? [String(v)] : []);
  });
  (CFG.rangeFilterCols||[]).forEach(({col})=>{
    const v=(initial.ranges||{})[col]||{};
    state.ranges[col]={min:v.min==null?"":String(v.min),
                       max:v.max==null?"":String(v.max)};
  });
  state.dateFrom = initial.date_from || initial.dateFrom || "";
  state.dateTo = initial.date_to || initial.dateTo || "";
}
function activeFilterSummary(){
  const parts=[];
  CFG.filterCols.forEach(c=>{ if(state.filters[c]&&state.filters[c].length)
    parts.push(prettyCol(c)+" = "+state.filters[c].join(", ")); });
  (CFG.rangeFilterCols||[]).forEach(({col})=>{const r=state.ranges[col]||{};
    if(r.min!==""&&r.min!=null)parts.push(prettyCol(col)+" >= "+r.min);
    if(r.max!==""&&r.max!=null)parts.push(prettyCol(col)+" <= "+r.max);});
  if(state.dateFrom) parts.push((CFG.dateLabel||"Date")+" from "+state.dateFrom);
  if(state.dateTo) parts.push((CFG.dateLabel||"Date")+" to "+state.dateTo);
  return parts;
}
function saveStateToHash(){
  const obj={};
  CFG.filterCols.forEach(c=>{ if(state.filters[c]&&state.filters[c].length)
    obj[c]=state.filters[c].length===1?state.filters[c][0]:state.filters[c]; });
  const ranges={};
  (CFG.rangeFilterCols||[]).forEach(({col})=>{const r=state.ranges[col]||{};
    if((r.min!==""&&r.min!=null)||(r.max!==""&&r.max!=null))
      ranges[col]={min:r.min===""?null:Number(r.min),
                   max:r.max===""?null:Number(r.max)};});
  if(Object.keys(ranges).length)obj.ranges=ranges;
  if(state.dateFrom) obj.date_from=state.dateFrom;
  if(state.dateTo) obj.date_to=state.dateTo;
  try{history.replaceState(null,"","#filters="+
   encodeURIComponent(JSON.stringify(obj)));}catch(e){
   // file:// in some browsers throws here; never let share-link
   // state block KPI/chart rendering.
   try{location.hash="filters="+encodeURIComponent(JSON.stringify(obj));}
   catch(e2){}}
}
function filteredRows(){
  return ROWS.filter(r=>{
    for(const c of CFG.filterCols){
      if(state.filters[c]&&state.filters[c].length&&
         !state.filters[c].includes(String(r[c]))) return false;
    }
    for(const {col} of (CFG.rangeFilterCols||[])){
      const range=state.ranges[col]||{}, v=Number(r[col]);
      if(range.min!==""&&range.min!=null&&!(v>=Number(range.min)))return false;
      if(range.max!==""&&range.max!=null&&!(v<=Number(range.max)))return false;
    }
  if(CFG.dateCol){
      const d=String(r[CFG.dateCol]||"").slice(0,10);
      if(state.dateFrom && d<state.dateFrom) return false;
      if(state.dateTo && d>state.dateTo) return false;
    }
    return true;
  });
}
function aggregate(rows, chart){
  if(chart.aggregation==="totals"&&chart.columns){
    return chart.columns.map((col,i)=>({label:(chart.order&&chart.order[i])||col,
      value:rows.reduce((sum,r)=>sum+(Number(r[col])||0),0)}));
  }
  if(chart.aggregation==="distribution"&&chart.measure){
    let vals=rows.map(r=>Number(r[chart.measure]))
      .filter(v=>isFinite(v));
    // Bands carry the measure scale (0-1 rate -> % bands); the bar
    // values themselves are record counts, never percent/currency.
    vals=vals.map(v=>v*Number(chart.valueScale||1));
    if(!vals.length) return [];
    const lo=Math.min(...vals), hi=Math.max(...vals), width=(hi-lo)/8||1;
    const counts=Array(8).fill(0);
    vals.forEach(v=>{let i=Math.floor((v-lo)/width); if(i>7)i=7; if(i<0)i=0; counts[i]++;});
    const f=v=>Math.abs(v)<100?v.toFixed(1):fmt(v);
    const pre=chart.bandPrefix||"", unit=chart.bandUnit||"";
    return counts.map((value,i)=>({label:pre+f(lo+i*width)+"–"
      +pre+f(lo+(i+1)*width)+unit,value}));
  }
  if(chart.seriesEntity){
    // One series per entity (close per symbol): never collapse to a
    // silent mean across entities.
    const sorted=[...rows].sort((a,b)=>String(a[CFG.dateCol]||"")
      .localeCompare(String(b[CFG.dateCol]||"")));
    const byMonth=new Map(); const entities=new Set();
    sorted.forEach(r=>{
      const month=CFG.dateCol?String(r[CFG.dateCol]||"").slice(0,7):"";
      const ent=r[chart.seriesEntity];
      if(!month||ent==null) return;
      entities.add(String(ent));
      if(!byMonth.has(month)) byMonth.set(month,{});
      const cell=byMonth.get(month)[String(ent)]||{sum:0,count:0,last:null,max:null,min:null};
      const mv=Number(r[chart.measure]||0);
      cell.sum+=mv; cell.count+=1; cell.last=mv;
      cell.max=cell.max==null?mv:Math.max(cell.max,mv);
      cell.min=cell.min==null?mv:Math.min(cell.min,mv);
      byMonth.get(month)[String(ent)]=cell;
    });
    const series=[...entities].sort();
    const entries=[...byMonth.keys()].sort().map(month=>{
      const values={};
      series.forEach(ent=>{
        const cell=byMonth.get(month)[ent];
        if(!cell){values[ent]=null;return;}
        values[ent]=chart.aggregation==="mean"?cell.sum/cell.count
          :chart.aggregation==="max"?cell.max
          :chart.aggregation==="min"?cell.min:cell.last;
      });
      return {label:month,values};
    });
    entries.series=series;
    return entries;
  }
  const groups=new Map();
  rows.forEach(r=>{
    let key;
    if(chart.groupBy==="__month__"){
      key=CFG.dateCol?String(r[CFG.dateCol]||"").slice(0,7):"";
    } else {
      const raw=r[chart.groupBy];
      if(raw==null||["unknown","not available","n/a",""].includes(
          String(raw).trim().toLowerCase())) return;
      key=String(raw);
    }
    if(!key) return;
    if(!groups.has(key)) groups.set(key,{sum:0,den:0,count:0,n:0,gross:0,discAmt:0,last:null,max:null,min:null,perEntity:{},distinct:new Set()});
    const g=groups.get(key);
    g.count+=1;
    // Null measure is missing, not zero: mean/max/min/last must
    // ignore it exactly like pandas does.
    const rawMv=chart.measure?r[chart.measure]:null;
    if(rawMv==null||rawMv===""||!isFinite(Number(rawMv))){
      if(chart.denominator&&r[chart.denominator]!=null)
        g.den+=Number(r[chart.denominator])||0;
      return;
    }
    const mv=Number(rawMv);
    g.n+=1; g.sum+=mv; g.last=mv;
    g.max=g.max==null?mv:Math.max(g.max,mv);
    g.min=g.min==null?mv:Math.min(g.min,mv);
    if(chart.entity&&r[chart.entity]!=null)
      g.perEntity[String(r[chart.entity])]=mv;
    g.den+=chart.denominator?Number(r[chart.denominator]||0):0;
    if(chart.measure)g.distinct.add(String(r[chart.measure]));
    if(CFG.priceCol&&CFG.qtyCol&&chart.measure){
      const gross=Number(r[CFG.priceCol]||0)*Number(r[CFG.qtyCol]||0);
      let frac=Number(r[chart.measure]||0); if(Math.abs(frac)>1)frac/=100;
      g.gross+=gross; g.discAmt+=gross*frac;
    }
  });
  let entries=[...groups.entries()].map(([label,g])=>{
    let value;
    if(chart.aggregation==="count") value=g.count;
    else if(chart.aggregation==="nunique") value=g.distinct.size;
    else if(chart.aggregation==="weighted_mean")
      value=g.gross?g.discAmt/g.gross*100:0;
    else if(chart.aggregation==="mean") value=g.n?g.sum/g.n:0;
    else if(chart.aggregation==="max") value=g.max==null?0:g.max;
    else if(chart.aggregation==="min") value=g.min==null?0:g.min;
    else if(chart.aggregation==="last"){
      const vals=Object.values(g.perEntity);
      value=vals.length?(chart.combine==="sum"
        ?vals.reduce((a,b)=>a+b,0)
        :vals.reduce((a,b)=>a+b,0)/vals.length)
        :(g.last==null?0:g.last);}
    else if(chart.aggregation==="ratio") value=g.den?g.sum/g.den*100:0;
    else value=g.sum;
    // Discount stored as fraction (0.03) displays as percent (3%).
    if(chart.valueFormat==="percent"&&chart.aggregation==="mean"
       &&Math.abs(value)<=1) value*=100;
    return {label,value};
  });
  if(chart.groupBy==="__month__"){
    entries.sort((a,b)=>a.label.localeCompare(b.label));
    return entries;
  }
  // Re-rank on the FILTERED rows: a frozen unfiltered order hid
  // groups that become top after filtering.
  entries.sort((a,b)=>b.value-a.value);
  const top=entries.slice(0,10);
  if(entries.length>10&&(chart.aggregation==="sum"
      ||chart.aggregation==="count")&&chart.purpose==="share"){
    const tail=entries.slice(10).reduce((s,e)=>s+e.value,0);
    const existing=top.find(e=>e.label==="Other");
    if(existing) existing.value+=tail;
    else top.push({label:"Other",value:tail});
  }
  return top;
}
function fmtValue(v, chart){
  if(chart&&["count","distribution","nunique"].includes(chart.aggregation))
    return fmt(v);  // record counts: never % or currency
  if(chart&&chart.valueFormat==="percent")
    return Number(v||0).toLocaleString("en-IN",{minimumFractionDigits:1,maximumFractionDigits:1})+"%";
  const money=chart&&CFG.currencySymbol&&/sales|profit|revenue|amount|price|salary|cost|fees|close|open|high|low/i.test(chart.measure||"")?CFG.currencySymbol:"";
  return money+fmtCompact(v);
}
function fmtAxis(v,chart){return fmtValue(v,chart);}

function fitLabel(ctx,label,maxWidth){
  // Ellipsis-truncate by measured pixels, never by a guessed char count.
  let t=String(label);
  if(ctx.measureText(t).width<=maxWidth) return t;
  while(t.length>1&&ctx.measureText(t+"…").width>maxWidth) t=t.slice(0,-1);
  return t+"…";
}
function wrapLabel(ctx,label,maxWidth){
  const words=String(label).split(/\\s+/).filter(Boolean);
  if(words.length<2) return null;
  const lines=[]; let line="";
  for(const word of words){
    const trial=line?line+" "+word:word;
    if(ctx.measureText(trial).width<=maxWidth) line=trial;
    else { if(line) lines.push(line); line=word; }
    if(lines.length>1) return null;
  }
  if(line) lines.push(line);
  return lines.length<=2&&lines.every(l=>ctx.measureText(l).width<=maxWidth)
    ? lines : null;
}
function xLabelStride(count){
  // More than 18 labels: show a subset (about 12) instead of an
  // unreadable wall of rotated text. Bars/points still show all.
  return count>18?Math.ceil(count/12):1;
}
function xLabelIndices(count,stride){
  if(stride<=1) return Array.from({length:count},(_,i)=>i);
  const idx=[];
  for(let i=0;i<count;i+=stride) idx.push(i);
  const last=count-1;
  if(idx[idx.length-1]!==last){
    // Always label the last point; replace the previous label when
    // it would sit too close to it.
    if(last-idx[idx.length-1]>=Math.ceil(stride/2)) idx.push(last);
    else idx[idx.length-1]=last;
  }
  return idx;
}
function xLabelLayout(ctx,labels,step){
  // Decide from measured widths of the labels actually shown:
  // horizontal if it fits, two wrapped lines for multi-word labels,
  // otherwise ROTATE the full label — long category names are never
  // ellipsis-truncated into meaninglessness. padB is derived from
  // the rotated label's vertical extent (width*sin(angle)) plus
  // clearance, so a rotated label can never run past the canvas
  // bottom; the canvas grows instead.
  ctx.font="12.5px Arial";
  const stride=xLabelStride(labels.length);
  const shown=xLabelIndices(labels.length,stride)
    .map(i=>labels[i]);
  const slot=Math.max(step*stride-6,20);
  const widths=shown.map(l=>ctx.measureText(String(l)).width);
  if(Math.max(...widths,0)<=slot)
    return {mode:"horizontal",padB:36,angle:0,stride};
  const wrapped=shown.map(l=>wrapLabel(ctx,l,slot));
  if(wrapped.every(Boolean))
    return {mode:"wrapped",padB:52,angle:0,wrapped,stride};
  const angle=-0.6;
  const extent=Math.max(...widths,0)*Math.sin(Math.abs(angle));
  return {mode:"rotated",padB:Math.ceil(extent)+30,angle,stride};
}
function drawXLabels(ctx,labels,centers,axisY,layout,canvasW){
  ctx.fillStyle=layout.ink; ctx.font="12.5px Arial";
  const indices=xLabelIndices(labels.length,layout.stride||1);
  indices.forEach((i,k)=>{
    const label=labels[i], x=centers[i];
    if(layout.mode==="wrapped"){
      ctx.textAlign="center";
      layout.wrapped[k].forEach((line,j)=>
        ctx.fillText(line,x,axisY+17+j*15));
    } else if(layout.mode==="rotated"){
      const shown=String(label);
      const reach=ctx.measureText(shown).width
        *Math.cos(Math.abs(layout.angle));
      // Keep the whole rotated label inside the canvas horizontally.
      const anchor=Math.min(Math.max(x,reach+4),canvasW-4);
      ctx.save(); ctx.translate(anchor,axisY+10);
      ctx.rotate(layout.angle); ctx.textAlign="right";
      ctx.fillText(shown,0,0); ctx.restore();
    } else {
      ctx.textAlign="center";
      ctx.fillText(String(label),x,axisY+19);
    }
  });
  ctx.textAlign="left";
}
function drawChart(canvas, entries, type, chart){
  const dpr=window.devicePixelRatio||1;
  const w=Math.max(canvas.clientWidth,280);
  let h=320;
  const css=getComputedStyle(document.documentElement);
  const INK=css.getPropertyValue("--ink").trim()||"#14202e";
  const MUTED=css.getPropertyValue("--muted").trim()||"#52657a";
  const GRID=css.getPropertyValue("--grid").trim()||"#dbe3ec";
  const CARD=css.getPropertyValue("--card").trim()||"#ffffff";
  canvas.width=w*dpr; canvas.height=h*dpr;
  const ctx=canvas.getContext("2d"); ctx.scale(dpr,dpr);
  ctx.clearRect(0,0,w,h); ctx.font="13px Arial"; ctx.fillStyle=INK;
  if(!entries.length){ctx.fillText("No data for these filters",20,40);return;}
  const allValues=entries.series
    ? entries.flatMap(e=>Object.values(e.values).filter(v=>v!=null))
    : entries.map(e=>e.value);
  const rawMax=Math.max(...allValues,1); const max=rawMax>0?rawMax*1.28:rawMax;
  const min=Math.min(...allValues,0);
  if((type==="Pie"||type==="Donut")&&entries.some(e=>e.value<0)){
    ctx.fillText("Pie/donut cannot show negative values — choose Bar.",20,40);
    return;
  }
  if(type==="Pie"||type==="Donut"){
    const total=entries.reduce((s,e)=>s+Math.max(e.value,0),0)||1;
    const narrow=w<560;
    const radius=narrow?Math.min(100,w/2-24):100;
    if(narrow){h=240+entries.length*20+16;
      canvas.style.height=h+"px";canvas.width=w*dpr;canvas.height=h*dpr;
      ctx.setTransform(dpr,0,0,dpr,0,0);}
    let angle=-Math.PI/2;
    const cx=narrow?w/2:Math.min(w/2-110,190), cy=narrow?118:h/2;
    entries.forEach((e,i)=>{
      const slice=Math.max(e.value,0)/total*Math.PI*2;
      ctx.beginPath(); ctx.moveTo(cx,cy);
      ctx.arc(cx,cy,radius,angle,angle+slice); ctx.closePath();
      ctx.fillStyle=colorFor(e.label); ctx.fill(); angle+=slice;
      ctx.fillStyle=INK;
      const lab=String(e.label);
      ctx.font="600 13px Arial";
      const legendX=narrow?Math.max(18,w/2-150):cx+radius+18;
      const legendY=narrow?cy+radius+30+i*20:42+i*20;
      ctx.fillText(fitLabel(ctx,lab+" "+fmtValue(e.value,chart)+" ("+
        (Math.max(e.value,0)/total*100).toFixed(1)+"%)",
        w-legendX-8),legendX,legendY);
      ctx.fillStyle=colorFor(e.label);
      ctx.fillRect(legendX-14,legendY-10,10,10);
    });
    if(type==="Donut"){ctx.beginPath();ctx.arc(cx,cy,52,0,Math.PI*2);
      ctx.fillStyle=CARD;ctx.fill();
      ctx.fillStyle=INK;ctx.textAlign="center";
      ctx.font="800 19px Arial";ctx.fillText(fmtValue(total,chart),cx,cy+2);
      ctx.font="11px Arial";ctx.fillStyle=MUTED;
      ctx.fillText("TOTAL",cx,cy+20);ctx.textAlign="left";}
    return;
  }
  // Left gutter measured from the widest axis label (₹1.97 Cr etc.)
  // so currency ticks never clip at the canvas edge.
  ctx.font="12px Arial";
  const axisW=Math.max(...[max,(max+min)/2,min].map(v=>
    ctx.measureText(fmtAxis(v,chart)).width),0);
  const padL=type==="Horizontal bar"
      ? Math.min(150,Math.max(84,w*0.34))
      : Math.min(130,Math.max(78,Math.ceil(axisW)+18)),padR=34,padT=34;
  const plotW=w-padL-padR;
  const xLayout=type==="Horizontal bar"?{mode:"horizontal",padB:36,angle:0}
    : xLabelLayout(ctx,entries.map(e=>e.label),
                   plotW/Math.max(entries.length,1));
  xLayout.ink=MUTED;
  const padB=xLayout.padB;
  // Grow the canvas by exactly the label space needed; plot height
  // stays constant instead of labels being squeezed/clipped.
  h=258+padB; canvas.style.height=h+"px";
  canvas.width=w*dpr; canvas.height=h*dpr;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  const plotH=h-padT-padB, axisY=padT+plotH;
  const y=v=>padT+plotH-(v-min)/(max-min||1)*plotH;
  // Light gridlines at 0/50/100% so values are easy to read.
  ctx.strokeStyle=GRID; ctx.lineWidth=1;
  [0,.5,1].forEach(f=>{const gy=padT+plotH*f;ctx.beginPath();
   ctx.moveTo(padL,gy);ctx.lineTo(padL+plotW,gy);ctx.stroke();});
  ctx.strokeStyle=MUTED; ctx.beginPath();
  ctx.moveTo(padL,padT); ctx.lineTo(padL,padT+plotH);
  ctx.lineTo(padL+plotW,padT+plotH); ctx.stroke();
  ctx.fillStyle=MUTED; ctx.font="12px Arial"; ctx.textAlign="right";
  ctx.fillText(fmtAxis(max,chart),padL-8,padT+4);
  ctx.fillText(fmtAxis((max+min)/2,chart),padL-8,padT+plotH/2+4);
  ctx.fillText(fmtAxis(min,chart),padL-8,padT+plotH);
  ctx.textAlign="left";
  if(entries.series){
    const stepS=plotW/Math.max(entries.length,1);
    // Legend: one colour per entity.
    let lx=padL;
    entries.series.forEach((ent,si)=>{
      ctx.fillStyle=COLORS[si%COLORS.length];
      ctx.fillRect(lx,10,14,4);
      ctx.fillStyle=INK; ctx.font="600 12px Arial";
      ctx.fillText(ent,lx+18,15);
      lx+=24+ctx.measureText(ent).width+14;
    });
    if(type==="Bar"){
      const bw=Math.min(stepS*0.8/entries.series.length,26);
      entries.forEach((e,i)=>{
        entries.series.forEach((ent,si)=>{
          const v=e.values[ent]; if(v==null) return;
          const x=padL+stepS*i+stepS*0.1+si*bw;
          ctx.fillStyle=COLORS[si%COLORS.length];
          ctx.fillRect(x,Math.min(y(v),y(0)),Math.max(bw-1,1),
                       Math.abs(y(0)-y(v)));
        });
      });
      drawXLabels(ctx,entries.map(e=>e.label),
        entries.map((e,i)=>padL+stepS*(i+0.5)),axisY,xLayout,w);
      return;
    }
    entries.series.forEach((ent,si)=>{
      ctx.beginPath(); let started=false;
      entries.forEach((e,i)=>{
        const v=e.values[ent]; if(v==null) return;
        const x=padL+stepS*(i+0.5), yy=y(v);
        started?ctx.lineTo(x,yy):ctx.moveTo(x,yy); started=true;
      });
      ctx.strokeStyle=COLORS[si%COLORS.length]; ctx.lineWidth=2.5;
      ctx.stroke();
      entries.forEach((e,i)=>{
        const v=e.values[ent]; if(v==null) return;
        ctx.beginPath();
        ctx.arc(padL+stepS*(i+0.5),y(v),3.5,0,Math.PI*2);
        ctx.fillStyle=COLORS[si%COLORS.length]; ctx.fill();
      });
    });
    drawXLabels(ctx,entries.map(e=>e.label),
      entries.map((e,i)=>padL+stepS*(i+0.5)),axisY,xLayout,w);
    return;
  }
  if(type==="Horizontal bar"){
    const bh=plotH/entries.length;
    ctx.font="700 13px Arial";
    const valueW=Math.max(...entries.map(e=>
      ctx.measureText(fmtValue(e.value,chart)).width),0);
    entries.forEach((e,i)=>{
      const bw=(e.value-min)/(max-min||1)*
        Math.max(plotW-valueW-14,30);
      ctx.fillStyle=colorFor(e.label);
      ctx.fillRect(padL,padT+i*bh+3,Math.max(bw,1),bh-7);
      ctx.fillStyle=INK; ctx.textAlign="right";
      ctx.font="13px Arial";
      const wrapped=wrapLabel(ctx,e.label,padL-14);
      if(wrapped&&bh>=30){
        wrapped.forEach((line,j)=>ctx.fillText(line,padL-8,
          padT+i*bh+bh/2+(j-(wrapped.length-1)/2)*15+4));
      } else {
        ctx.fillText(fitLabel(ctx,e.label,padL-14),padL-8,
                     padT+i*bh+bh/2+4);
      }
      ctx.textAlign="left";
      ctx.font="700 13px Arial";
      ctx.fillText(fmtValue(e.value,chart),padL+Math.max(bw,1)+6,padT+i*bh+bh/2+4);
    });
    return;
  }
  const step=plotW/Math.max(entries.length,1);
  if(type==="Line"||type==="Area"){
    ctx.beginPath();
    entries.forEach((e,i)=>{
      const x=padL+step*(i+0.5), yy=y(e.value);
      i?ctx.lineTo(x,yy):ctx.moveTo(x,yy);
    });
    ctx.strokeStyle=COLORS[0]; ctx.lineWidth=2.5; ctx.stroke();
    if(type==="Area"){
      ctx.lineTo(padL+step*(entries.length-0.5),padT+plotH);
      ctx.lineTo(padL+step*0.5,padT+plotH); ctx.closePath();
      ctx.fillStyle="rgba(37,99,235,.18)"; ctx.fill();
    }
    entries.forEach((e,i)=>{
      const x=padL+step*(i+0.5);
      ctx.beginPath();ctx.arc(x,y(e.value),3.5,0,Math.PI*2);
      ctx.fillStyle=COLORS[0];ctx.fill();
    });
    drawXLabels(ctx,entries.map(e=>e.label),
      entries.map((e,i)=>padL+step*(i+0.5)),axisY,xLayout,w);
    return;
  }
  // Bar (default)
  entries.forEach((e,i)=>{
    const bw=Math.min(step*0.62,54), x=padL+step*i+(step-bw)/2;
    ctx.fillStyle=colorFor(e.label);
    ctx.fillRect(x,Math.min(y(e.value),y(0)),bw,Math.abs(y(0)-y(e.value)));
    if(step>=36){
      ctx.fillStyle=INK; ctx.textAlign="center"; ctx.font="700 13px Arial";
      const _vt=fmtValue(e.value,chart), _vw=ctx.measureText(_vt).width/2;
      ctx.fillText(_vt,
        Math.min(Math.max(x+bw/2,_vw+2),w-_vw-2),
        Math.max(y(e.value)-6,13)); ctx.font="12.5px Arial";
    }
    ctx.textAlign="left";
  });
  drawXLabels(ctx,entries.map(e=>e.label),
    entries.map((e,i)=>padL+step*(i+0.5)),axisY,xLayout,w);
}
function renderFilters(){
  const wrap=document.getElementById("filters"); wrap.innerHTML="";
  CFG.filterCols.forEach(c=>{
    const label=document.createElement("label");
    label.textContent=prettyCol(c);
    const sel=document.createElement("select"); sel.dataset.col=c;
    const selected=state.filters[c]||[];
    sel.innerHTML='<option value="">All '+esc(prettyCol(c))+'</option>'+
      (selected.length>1?'<option value="__selected__">'+selected.length+
        ' selected in app</option>':"")+
      CFG.filterOptions[c].map(v=>'<option value="'+esc(v)+'">'+esc(v)+
      '</option>').join("");
    sel.value=selected.length>1?"__selected__":(selected[0]||"");
    sel.onchange=()=>{if(sel.value==="__selected__")return;
      state.filters[c]=sel.value?[sel.value]:[]; update();};
    label.appendChild(sel); wrap.appendChild(label);
  });
  (CFG.rangeFilterCols||[]).forEach(({col,label:rangeLabel,min,max})=>{
    [["min","Min "+(rangeLabel||prettyCol(col))],
     ["max","Max "+(rangeLabel||prettyCol(col))]].forEach(([key,text])=>{
      const label=document.createElement("label"); label.textContent=text;
      const input=document.createElement("input"); input.type="number";
      input.step="any"; input.placeholder=key==="min"?min:max;
      input.dataset.rangeCol=col; input.dataset.rangeKey=key;
      input.value=(state.ranges[col]||{})[key]||"";
      input.onchange=()=>{state.ranges[col][key]=input.value; update();};
      label.appendChild(input); wrap.appendChild(label);
    });
  });
  if(CFG.dateCol){
    [["dateFrom",(CFG.dateLabel||"Date")+" from"],
     ["dateTo",(CFG.dateLabel||"Date")+" to"]].forEach(([key,text])=>{
      const label=document.createElement("label"); label.textContent=text;
      const input=document.createElement("input"); input.type="date";
      input.value=state[key];
      input.onchange=()=>{state[key]=input.value; update();};
      label.appendChild(input); wrap.appendChild(label);
    });
  }
}
function kpiValues(rows,col){
  return rows.map(r=>r[col]).filter(v=>v!=null&&v!==""&&isFinite(Number(v)))
    .map(Number);
}
function kpiFormat(spec,value){
  if(value==null||!isFinite(value)) return "—";
  if(spec.format==="percent")
    return value.toLocaleString("en-IN",{minimumFractionDigits:1,
      maximumFractionDigits:1})+"%";
  const body=!spec.exactValue&&Math.abs(value)>=100000
    ?fmtCompact(value):fmt(value);
  return (spec.currency||"")+body+(spec.unit?" "+spec.unit:"");
}
function kpiExact(spec,value){
  if(value==null||!isFinite(value)) return "";
  const body=spec.format==="percent"
    ? value.toLocaleString("en-IN",{minimumFractionDigits:1,
        maximumFractionDigits:1})+"%"
    : (spec.currency||"")+fmt(value)+(spec.unit?" "+spec.unit:"");
  return "exact "+body;
}
function evalKpi(spec,rows){
  // Returns [label,value,detail] or null when the card has no data
  // under the current filters (e.g. a symbol filtered out).
  const col=spec.col, vals=col?kpiValues(rows,col):[];
  const sum=a=>a.reduce((s,v)=>s+v,0);
  const notes=[];
  if(spec.unitNote) notes.push(spec.unitNote);
  if(spec.money&&!spec.currency)
    notes.push("source units — currency not stated");
  const detail=(base)=>[base,...notes].filter(Boolean).join(" · ");
  switch(spec.op){
    case "count_rows":
      return [spec.label,fmt(rows.length),
        detail(fmt(rows.length)+" filtered rows")];
    case "distinct": {
      const seen=new Set(rows.map(r=>r[col]).filter(v=>v!=null&&v!==""));
      return [spec.label,fmt(seen.size),
        detail(fmt(rows.length)+" filtered rows")];
    }
    case "sum": case "sum_cols": case "diff_cols": {
      let total;
      if(spec.op==="sum"){ if(!vals.length&&rows.length) return null;
        total=sum(vals); }
      else {
        const totals=(spec.cols||[]).map(c=>sum(kpiValues(rows,c)));
        total=spec.op==="sum_cols"?sum(totals)
          : totals[0]-sum(totals.slice(1));
      }
      return [spec.label,kpiFormat(spec,total),
        detail(kpiExact(spec,total))];
    }
    case "mean": case "median": {
      if(!vals.length) return null;
      let value, weighted=false;
      if(spec.weightCol){
        let num=0,den=0;
        rows.forEach(r=>{const v=Number(r[col]),w=Number(r[spec.weightCol]);
          if(isFinite(v)&&isFinite(w)&&w>0){num+=v*w;den+=w;}});
        if(!den) return null;
        value=num/den; weighted=true;
      } else if(spec.op==="median"){
        const sorted=[...vals].sort((a,b)=>a-b), mid=sorted.length>>1;
        value=sorted.length%2?sorted[mid]
          :(sorted[mid-1]+sorted[mid])/2;
      } else value=sum(vals)/vals.length;
      value*=Number(spec.scale||1);
      const lo=Math.min(...vals)*Number(spec.scale||1),
            hi=Math.max(...vals)*Number(spec.scale||1);
      const binaryRate=spec.format==="percent"
        && vals.every(v=>v===0||v===1);
      const base=weighted
        ? "weighted by "+prettyCol(spec.weightCol)
        : binaryRate
          ? fmt(vals.filter(v=>v===1).length)+" of "
            +fmt(vals.length)+" records"
          : spec.detailMode==="per_record"
            ? "per record · exact "+kpiFormat(spec,value)
            : spec.detailMode==="median"
              ? "middle value · "+fmt(vals.length)+" records"
              : "range "+kpiFormat(spec,lo)+"–"+kpiFormat(spec,hi)
                +" · "+fmt(vals.length)+" records";
      return [spec.label,kpiFormat(spec,value),detail(base)];
    }
    case "mean_per_distinct": {
      if(!vals.length) return null;
      const entities=new Set(rows.map(r=>r[spec.entityCol])
        .filter(v=>v!=null&&v!=="")).size||1;
      const value=sum(vals)/entities;
      return [spec.label,kpiFormat(spec,value),
        detail("per order · "+fmt(entities)+" orders")];
    }
    case "ratio": {
      const den=sum(kpiValues(rows,spec.denominatorCol));
      if(!den) return null;
      const num=sum(vals), value=num/den*Number(spec.scale||100);
      return [spec.label,kpiFormat(spec,value),
        detail(fmt(num)+" of "+fmt(den)+" "
          +prettyCol(spec.denominatorCol))];
    }
    case "failures": {
      if(!vals.length) return null;
      const failures=vals.filter(v=>v===0).length;
      return [spec.label,fmt(failures),
        detail((failures/vals.length*100).toFixed(1)
          +"% did not meet it")];
    }
    case "discount": {
      if(!vals.length) return null;
      let value, weighted=false;
      if(spec.priceCol&&spec.qtyCol){
        let gross=0,amt=0;
        rows.forEach(r=>{
          const g=Number(r[spec.priceCol]||0)*Number(r[spec.qtyCol]||0);
          let f=Number(r[col]||0); if(Math.abs(f)>1)f/=100;
          gross+=g; amt+=g*f;});
        if(!gross) return null;
        value=amt/gross*100; weighted=true;
      } else {
        value=sum(vals)/vals.length;
        if(Math.abs(value)<=1) value*=100;
      }
      return [spec.label,kpiFormat(spec,value),
        detail(weighted?"gross-value weighted":"row average")];
    }
    case "category_share": {
      const present=rows.filter(r=>r[col]!=null&&r[col]!=="");
      if(!present.length) return null;
      const wanted=new Set((spec.values||[]).map(v=>String(v).toLowerCase()));
      const hit=present.filter(r=>
        wanted.has(String(r[col]).toLowerCase())).length;
      if(!hit) return null;
      return [spec.label,kpiFormat(spec,hit/present.length*100),
        detail(fmt(hit)+" of "+fmt(present.length)+" records")];
    }
    case "latest_for_entity": {
      const mine=rows.filter(r=>String(r[spec.entityCol])===
        String(spec.entityValue)&&r[col]!=null&&isFinite(Number(r[col])));
      if(!mine.length) return null;
      const sorted=[...mine].sort((a,b)=>String(
        spec.dateCol?a[spec.dateCol]:"").localeCompare(String(
        spec.dateCol?b[spec.dateCol]:"")));
      const last=sorted[sorted.length-1];
      return [spec.label,kpiFormat(spec,Number(last[col])),
        detail(spec.dateCol?"latest on "+String(last[spec.dateCol]).slice(0,10)
          :"latest value")];
    }
    case "latest_per_entity_list":
    case "latest_per_entity_sum": {
      const sorted=[...rows].sort((a,b)=>String(
        spec.dateCol?a[spec.dateCol]:"").localeCompare(String(
        spec.dateCol?b[spec.dateCol]:"")));
      const per=new Map();
      sorted.forEach(r=>{
        if(r[col]==null||!isFinite(Number(r[col]))) return;
        const key=spec.entityCol?String(r[spec.entityCol]):"all";
        per.set(key,Number(r[col]));});
      if(!per.size) return null;
      if(spec.op==="latest_per_entity_sum"){
        const total=sum([...per.values()]);
        return [spec.label,kpiFormat(spec,total),
          detail("latest per "+prettyCol(spec.entityCol)
            +", summed · "+fmt(per.size)+" entities")];
      }
      const entries=[...per.entries()].sort((a,b)=>a[0].localeCompare(b[0]));
      const shown=entries.slice(0,6).map(([k,v])=>
        k+" "+kpiFormat(spec,v)).join(" · ");
      return [spec.label,fmt(entries.length)+" "
          +prettyCol(spec.entityCol).toLowerCase()+"s",
        detail(shown+(entries.length>6
          ?" · +"+(entries.length-6)+" more":""))];
    }
    default: return null;
  }
}
function renderKpis(rows){
  // Specs are selected in Python (dashboard_kpi_specs) so filtered
  // cards stay domain-correct: units/currency only when stated,
  // call funnel + rates, latest close per symbol, secondary
  // measures — never Records + average + top-share filler.
  const cards=(CFG.kpiSpecs||[]).map(spec=>evalKpi(spec,rows))
    .filter(Boolean);
  document.getElementById("kpis").innerHTML=cards.map(
    ([label,value,exact])=>'<div class="kpi"><span>'+esc(label)+
    '</span><b>'+esc(value)+'</b><small>'+esc(exact||"")+
    '</small></div>').join("");
}
function renderCharts(rows){
  const wrap=document.getElementById("charts"); wrap.innerHTML="";
  CFG.charts.forEach((chart,i)=>{
    const card=document.createElement("section"); card.className="card";
    const options=chart.kind==="trend"?["Line","Area","Bar","Table"]
      :["Bar","Horizontal bar","Pie","Donut","Line","Area","Table"];
    card.innerHTML='<div class="chartHead"><h3>'+esc(chart.title)+'</h3>'+
      '<select data-chart="'+i+'">'+options.map(o=>'<option'+
      (o===state.chartTypes[i]?" selected":"")+'>'+o+'</option>').join("")+
      '</select></div><p class="reason">'+esc(chart.subtitle||chart.reason)+
      ' Default: '+esc(chart.defaultChart)+'.</p>';
    const entries=aggregate(rows,chart);
    if(state.chartTypes[i]==="Table"){
      const groupLabel=chart.groupByLabel||prettyCol(chart.groupBy);
      if(entries.series){
        card.innerHTML+="<table><tr><th>"+esc(groupLabel)+"</th>"+
          entries.series.map(s=>"<th>"+esc(s)+"</th>").join("")+
          "</tr>"+entries.map(e=>"<tr><td>"+esc(e.label)+"</td>"+
          entries.series.map(s=>"<td>"+
            (e.values[s]==null?"—":fmtValue(e.values[s],chart))+
            "</td>").join("")+"</tr>").join("")+"</table>";
      } else {
        card.innerHTML+="<table><tr><th>"+esc(groupLabel)+"</th><th>"+
          esc(chart.axisLabel||chart.measure||"rows")+"</th></tr>"+
          entries.map(e=>"<tr><td>"+esc(e.label)+"</td><td>"+
          fmtValue(e.value,chart)+"</td></tr>").join("")+"</table>";
      }
    } else {
      const canvas=document.createElement("canvas");
      card.appendChild(canvas);
      requestAnimationFrame(()=>drawChart(canvas,entries,state.chartTypes[i],chart));
    }
    card.querySelector("select").onchange=e=>{
      state.chartTypes[i]=e.target.value; update();};
    wrap.appendChild(card);
  });
}
function renderTable(rows){
  document.getElementById("rowCount").textContent=
    "Showing "+Math.min(rows.length,100)+" of "+fmt(rows.length)+
    " filtered rows ("+fmt(CFG.embeddedRows)+" embedded of "+
    fmt(CFG.totalRows)+" total).";
  const head="<tr>"+CFG.columns.map(c=>'<th class="'+(CFG.numericCols.includes(c)?"num":"")+'">'+esc(prettyCol(c))+"</th>").join("")+"</tr>";
  const body=rows.slice(0,100).map(r=>"<tr>"+CFG.columns.map(
    c=>'<td class="'+(typeof r[c]==="number"?"num":"")+'">'+fmtCell(r[c],c,r)+"</td>").join("")+"</tr>").join("");
  document.getElementById("tableWrap").innerHTML=
    "<table>"+head+body+"</table>";
}
function update(){
  const rows=filteredRows();
  const parts=activeFilterSummary();
  document.getElementById("filterBanner").innerHTML=
    "<b>Filters applied:</b> "+(parts.length?esc(parts.join(" · "))
    :"None — showing all data")+" &nbsp;|&nbsp; <b>"+fmt(rows.length)+
    "</b> of "+fmt(CFG.embeddedRows)+" rows";
  saveStateToHash();
  const summary=document.getElementById("filterSummary");
  if(summary) summary.textContent="🔎 Filters"
    +(parts.length?" — "+parts.length+" active":"");
  renderKpis(rows); renderCharts(rows); renderTable(rows);
}
document.getElementById("subtitle").textContent=
  "Generated "+CFG.generated+" · "+fmt(CFG.totalRows)+
  " rows analyzed · single-file interactive dashboard (works offline)"+
  (CFG.embeddedRows<CFG.totalRows
    ? " · WARNING: interactive filters/KPIs use a systematic sample of "
      +fmt(CFG.embeddedRows)+" of "+fmt(CFG.totalRows)
      +" rows, so filtered totals are sample totals, not full-file totals"
    : "")+
  (CFG.derivedNote?" · "+CFG.derivedNote:"");
["wrong","future","actions"].forEach(key=>{
  document.getElementById(key).innerHTML=
    (CFG.bullets[key]||[]).map(b=>"<li>"+esc(b)+"</li>").join("");
});
document.getElementById("resetFilters").onclick=()=>{
  CFG.filterCols.forEach(c=>state.filters[c]=[]);
  (CFG.rangeFilterCols||[]).forEach(({col})=>
    state.ranges[col]={min:"",max:""});
  state.dateFrom=""; state.dateTo=""; renderFilters(); update();};
document.getElementById("copyLink").onclick=async()=>{
  saveStateToHash();
  try{ await navigator.clipboard.writeText(location.href);
       alert("Share link copied — filters are saved in the link."); }
  catch(e){ prompt("Copy this share link (filters included):",location.href); }
};
document.getElementById("downloadCsv").onclick=()=>{
  const rows=filteredRows();
  const csv=[CFG.columns.join(",")].concat(rows.map(r=>CFG.columns.map(c=>{
    const v=String(r[c]==null?"":r[c]);
    return /[",\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;
  }).join(","))).join("\\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  a.download="filtered-data.csv"; a.click(); URL.revokeObjectURL(a.href);
};
document.getElementById("definitions").innerHTML=
  (CFG.definitions||[]).map(d=>"<li>"+esc(d)+"</li>").join("");
(function(){const f=CFG.forecast||{};
 if(f.rows){document.getElementById("forecastMeta").textContent=
   f.measure+" predicted "+(f.periodWord||(f.aggregation!=="sum"?"average":"total"))+
   " for "+f.periodLabel+": "+fmt(f.totalPredicted)+" (range "+
   fmt(f.totalLower)+"–"+fmt(f.totalUpper)+"). Model: "+f.model+
   " · "+(f.limits||"");
  document.getElementById("forecastTable").innerHTML=
   "<table><thead><tr><th>Month</th><th class='num'>Predicted</th><th class='num'>Lower</th><th class='num'>Upper</th></tr></thead><tbody>"+
   f.rows.map(r=>"<tr><td>"+esc(r.month)+"</td><td class='num'>"+(f.currencySymbol||"")+fmt(r.predicted)+
   "</td><td class='num'>"+(f.currencySymbol||"")+fmt(r.lower)+"</td><td class='num'>"+(f.currencySymbol||"")+fmt(r.upper)+"</td></tr>").join("")+
   "</tbody></table>";
 } else document.getElementById("forecastMeta").textContent=f.reason||"";
})();
function prettyHead(c){return String(c).replace(/_/g," ")
 .replace(/\\b\\w/g,ch=>ch.toUpperCase());}
function fmtCell(v,col,row){
 if(typeof v!=="number") return esc(v==null?"":v);
 if(!/rental[_ ]rate/i.test(col)&&/pct|percent|margin|rate|share/i.test(col))
  return v.toLocaleString("en-IN",{minimumFractionDigits:1,
   maximumFractionDigits:1})+"%";
 const measureMoney=row&&/sales|profit|revenue|amount|price|salary|cost|fees|close|open|high|low/i.test(String(row.measure||""));
 const money=CFG.currencySymbol&&(/sales|profit|revenue|amount|price|salary|cost|fees|close|open|high|low/i.test(col)||(measureMoney&&/^(actual|expected_median|predicted|lower|upper)$/i.test(col)))?CFG.currencySymbol:"";
 if(Math.abs(v)>=1000||Number.isInteger(v)) return money+fmt(v);
 return money+v.toLocaleString("en-IN",{minimumFractionDigits:2,maximumFractionDigits:2});}
function genericTable(rows){
 if(!rows||!rows.length)return "";
 const cols=Object.keys(rows[0]);
 const pillCols={priority:1,severity:1,risk_band:1};
 return "<table><thead><tr>"+cols.map(c=>{
   const numeric=rows.some(r=>typeof r[c]==="number");
   return '<th class="'+(numeric?"num":"")+'">'+esc(prettyHead(c))+"</th>";
  }).join("")+"</tr></thead><tbody>"+
  rows.map(r=>"<tr>"+cols.map(c=>{
   const v=r[c];
   if(pillCols[c]&&v!=null&&v!=="")
    return '<td><span class="pill pill-'+
     esc(String(v).toLowerCase())+'">'+esc(v)+"</span></td>";
   const numeric=typeof v==="number";
   return '<td class="'+(numeric?"num":"")+'">'+fmtCell(v,c,r)+"</td>";
  }).join("")+"</tr>").join("")+"</tbody></table>";
}
(function(){const ind=CFG.industry||{};
 document.getElementById("prioritySummary").textContent=ind.prioritySummary||"";
 document.getElementById("priorityTable").innerHTML=genericTable(ind.priority);
 document.getElementById("validationSummary").textContent=ind.validationSummary||"";
 document.getElementById("industrySections").innerHTML=(ind.sections||[]).map(sec=>
  '<section class="card"><h2>'+esc(sec.title)+'</h2><p>'+esc(sec.summary)+
  '</p><div style="overflow-x:auto">'+genericTable(sec.rows)+"</div></section>"
 ).join("");
})();
document.getElementById("customCharts").innerHTML=
 (CFG.customCharts||[]).length ? CFG.customCharts.map(c=>
  "<h3>"+esc(c.title)+"</h3><p class='reason'>"+
  esc(c.subtitle||(c.aggregation+" "+(c.measure||"count")+" by "+
  c.breakdown))+" · "+esc(c.chart_type)+
  (c.filters&&Object.keys(c.filters).length?
   " · filters "+esc(JSON.stringify(c.filters)):"")+"</p>"+
  genericTable(c.rows)).join("")
 : "<p>No custom charts were added in the app.</p>";
(function(){const c=CFG.customization||{};
 // Contrast-safe theming: a white font chosen for a dark app theme
 // must never land on white export cards (white-on-white headings /
 // KPI values). Every text color is checked against the surface it
 // actually sits on and replaced when it fails WCAG 4.5:1.
 const THEME_BG={Light:"#ffffff",Dark:"#0e1117","Ocean Blue":"#e8f3fb",
  "Forest Green":"#eef6ee",Sunset:"#fff3e6","Royal Purple":"#f1eafa",
  Charcoal:"#232323"};
 const THEME_ACCENT={Light:"#2563eb",Dark:"#4da3ff","Ocean Blue":"#0077b6",
  "Forest Green":"#2e7d32",Sunset:"#e65100","Royal Purple":"#6a1b9a",
  Charcoal:"#ffb300"};
 const FONT_STACK={"Default (sans)":"-apple-system,'Segoe UI',Roboto,Arial,sans-serif",
  Arial:"Arial,Helvetica,sans-serif",Verdana:"Verdana,Geneva,sans-serif",
  Trebuchet:"'Trebuchet MS',Helvetica,sans-serif",
  Georgia:"Georgia,'Times New Roman',serif",
  "Times New Roman":"'Times New Roman',Times,serif",
  "Courier New":"'Courier New',Courier,monospace"};
 function rgb(hex){const m=/^#([0-9a-f]{6})$/i.exec(hex||"");
  if(!m)return null;const n=parseInt(m[1],16);
  return [n>>16&255,n>>8&255,n&255];}
 function lum(hex){const v=rgb(hex);if(!v)return 1;
  const f=x=>{x/=255;return x<=0.03928?x/12.92:Math.pow((x+0.055)/1.055,2.4);};
  return .2126*f(v[0])+.7152*f(v[1])+.0722*f(v[2]);}
 function contrast(a,b){const x=lum(a),y=lum(b);
  return (Math.max(x,y)+.05)/(Math.min(x,y)+.05);}
 function bestInk(bg){return contrast("#111111",bg)>=contrast("#ffffff",bg)
  ?"#111111":"#ffffff";}
 function safe(color,bg,fallback){
  return (rgb(color)&&contrast(color,bg)>=4.5)?color:fallback;}
 const bg=(rgb(c.background_color)?c.background_color:
  THEME_BG[c.theme])||"#eef2f6";
 const dark=lum(bg)<0.18;
 const card=dark?"#1a1f2b":"#ffffff";
 const surface=dark?"#232b3a":"#f2f6fa";
 const ink=safe(c.font_color,card,bestInk(card));
 const muted=safe(dark?"#aeb9c6":"#52657a",card,ink);
 const accent=rgb(c.accent_color)?c.accent_color:
  (THEME_ACCENT[c.theme]||"#2563eb");
 const root=document.documentElement.style;
 root.setProperty("--bg",bg); root.setProperty("--card",card);
 root.setProperty("--surface",surface); root.setProperty("--ink",ink);
 root.setProperty("--muted",muted); root.setProperty("--accent",accent);
 root.setProperty("--accent-ink",bestInk(accent));
 root.setProperty("--header",accent);
 root.setProperty("--header-ink",bestInk(accent));
 root.setProperty("--border",dark?"#39445a":"#d7e0ea");
 root.setProperty("--grid",dark?"#39445a":"#dbe3ec");
 if(c.logo_data_uri){const img=document.getElementById("logo");
  img.src=c.logo_data_uri; img.style.display="block";}
 if(c.subtitle)document.getElementById("customSubtitle").textContent=c.subtitle;
 if(c.background_image_data_uri){
  document.body.style.backgroundImage="url("+c.background_image_data_uri+")";
  document.body.style.backgroundSize="cover";
  document.body.style.backgroundAttachment="fixed";}
 if(FONT_STACK[c.font])document.body.style.fontFamily=FONT_STACK[c.font];
 if(c.text_size)document.body.style.fontSize=
  Math.max(14,Math.min(19,Number(c.text_size)))+"px";
})();
loadInitialState(); renderFilters();
// Mobile: filters start collapsed so KPIs/charts are above the fold;
// the summary still shows how many filters are active.
if(window.matchMedia&&window.matchMedia("(max-width:640px)").matches){
  const details=document.getElementById("filterDetails");
  if(details) details.removeAttribute("open");}
update();
window.addEventListener("resize",update);
</script>
</body>
</html>
"""
