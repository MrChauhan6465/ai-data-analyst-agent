# AI Data Analyst Agent

**Any-domain Excel/CSV → KPIs, dashboard, insights, root-cause analysis, Q&A and backtested ML forecasts.**

Built for stakeholder trust, not demo data: flows are summed, levels/rates averaged, cumulative values taken latest-per-entity, stock symbols kept separate, partial months excluded from alerts, and forecasts with >100% backtest MAPE are refused instead of invented. Numbers always come from Pandas; the optional LLM only plans/translates and never receives data rows.

**Stack:** Python · Pandas · Streamlit · Plotly · Scikit-learn · XGBoost  
**Samples:** sales, customers/RFM, tickets/SLA, epidemic, stocks OHLCV, weather, survey (all synthetic)  
**Run:** `pip install -r requirements.txt` then `streamlit run app.py`  
**Tests:** `python -m pytest -q`

---
Upload an Excel/CSV file (only these two types), and the agent automatically
profiles the data, builds a dashboard with KPIs and charts, writes
plain-language insights, gives **actionable recommendations** (e.g. if sales
are dropping, the steps to stop the drop, each tied to a computed number),
shows a **future prediction** for ANY numeric measure you select
(sales, profit, quantity, sessions, temperature — whatever the file has)
for the next 1-12 months (12 = next year total) with a lower-upper
range and a backtest score, does **KPI drop root-cause analysis** for percent
metrics (e.g. ticket RCA accuracy 97% last month → 90% this month: which
category/team/type/priority segment caused the 7-point drop, reasons with
numbers, steps to prevent it next month), and answers questions in a Q&A
box — for example *"sales report for Rahul past 5 months"*,
*"profit next year"*, *"why is sales dropping, what should we do?"*,
or *"why did RCA drop?"*.

Run on your Windows desktop: see `RUN-ON-DESKTOP.md`.
Learning guide: see `ROADMAP.md` (7-day plan, interview Q&A, free resources)
and `ai-data-analyst-agent-learning-guide.pdf` in the zip.

## Real agent layer (planner -> tools -> trace -> memory)
Give the agent a GOAL, even multi-part: *"sales dropping why and predict
next 3 months and what to do"*. `src/planner.py` plans ordered steps,
chooses tools from a registry (profile, data_quality, kpi, chart, insight,
recommend, forecast, ml_forecast, anomaly, rca, qa), executes them step by
step, shows the thinking TRACE in the UI (tool, reason, status, ms), keeps
session MEMORY (last goal/measure/filters), and synthesizes one final answer
from every tool's evidence numbers. A failing tool is recorded in the trace
and the agent continues.

No API key is required: the default planner is free rule-based. Optional
LLM planner: set env `LLM_API_KEY` (or `OPENAI_API_KEY`), optional
`LLM_MODEL` / `LLM_BASE_URL`; the LLM only chooses tools (goal + column
names are sent, never data rows), its plan is validated against the
registry, and any error falls back to the rule planner.

Optional LLM free-form Q&A (`src/llm_qa.py`, same env key): ask in any
words. The LLM only translates the question into the same structured
Intent the rule parser produces; the Intent is validated against the
real columns/values and executed with Pandas, so every number comes
from your data, never the LLM. Only the question + column names/types
are sent, never data rows. No key / any error / invalid Intent -> the
free rule parser answers instead. The UI shows which path answered.

## Problem
Business users have data in Excel but building a dashboard needs an analyst.
This agent turns any tabular file into an instant dashboard + Q&A, so a
manager can ask questions directly instead of waiting for a report.

## Architecture
```
Upload Excel/CSV
      │
      ▼
src/analyzer.py   profile columns (numeric / category / date), clean,
                  auto KPIs, trend + category chart data, auto insights
      │
      ▼
src/recommend.py  evidence-based actions: drop/growth vs previous 3 months,
                  weakest segment, concentration risk, missing data, forecast plan
src/forecast.py   monthly trend (+seasonal if 24+ months) forecast with
                  prediction range + 3-month backtest MAE/MAPE
src/rca.py        KPI drop root-cause: latest vs previous month, exact
                  shift-share decomposition per dimension (rate effect +
                  mix effect); segment contributions sum to the overall
                  change, biggest contributor + reasons + prevention steps
src/agent.py      question → Intent(aggregation, measure, filters,
                  last_n_months, group_by, top_n, trend) → Pandas
                  execution → answer text + table + chart spec
src/llm_qa.py     optional LLM free-form Q&A: LLM fills the same Intent
                  (validated vs real columns/values), Pandas computes;
                  free rule fallback, question+column names only sent
src/planner.py    AGENT: goal → plan (rule or optional LLM) → tool registry
                  execution step by step → trace + session memory → synthesis
src/ml_models.py  parallel forecast leaderboard: baseline trend, Linear
                  Regression, Ridge, Random Forest, Gradient Boosting,
                  XGBoost, small MLP neural net — same 3-month backtest,
                  ranked by MAPE, agent forecasts with rank-1 winner;
                  XGBoost optional (xgboost-cpu), skipped honestly if
                  not installed. Driver columns (marketing/discount/
                  price/competitor/temperature/holiday...) auto-detected
                  and used LAGGED one month (no same-month leakage;
                  future drivers carried forward). + IsolationForest
                  anomaly detection
src/data_quality.py missing/duplicates/constant/outlier/date checks, 0-100 score
src/report.py     secondary PDF (reportlab) + Excel (openpyxl) report
src/html_dashboard.py MAIN export: single-file interactive HTML dashboard
                  (embedded data+JS, visible filters, share-link state)
src/dashboard.py  dashboard plan: KPIs, auto chart count/type, bullets
src/charts.py     chart-type switcher (bar/pie/donut/line/area/table)
src/ui_style.py   theme/background, font, font color, text-size customization
      │
      ▼
src/charts.py     chart-type switcher: same data as bar / horizontal bar /
                  pie / donut / line / area / table (options depend on
                  data kind; no pie for time series or negative values)
src/ui_style.py   UI customization: background themes, font name/color,
                  text size, WCAG contrast check
app.py            Streamlit dashboard (Plotly charts; table fallback if
                  Plotly is not installed)
```

## Features
- **Two-page flow**: Page 1 = agent information + how to upload +
  uploader + **Submit** only (no insights there). Submitting opens
  Page 2 automatically: 📊 Dashboard with KPI cards, bullet insights
  (⚠️ what is wrong · 🔮 future insights · ✅ what to do, including
  SLA improve/manage steps), auto-selected charts, recommendations,
  forecast, Q&A agent, and exports. Technical details (agent trace,
  data-quality, model leaderboard, anomalies) live in an Advanced
  expander at the bottom of Page 2
- Upload `.xlsx` / `.xls` / `.csv`, or use the built-in synthetic samples
  (sales, customers, ticket RCA, epidemic/COVID-like, stocks OHLCV,
  weather, survey — all synthetic, labelled as such)
- **Any-domain analytics** (`src/domain_analytics.py`): the file's
  structure is detected and stakeholder KPIs computed for epidemic
  time series (latest cumulative cases/deaths per region, case
  fatality, recovery %, peak 7-day average, positivity), personal
  finance (income vs spending separated, net savings, savings rate,
  top spending category, latest balance), stocks OHLCV (per-symbol
  return, CAGR, annualised volatility, max drawdown — descriptive,
  not investment advice), weather (average/range temperature, hottest
  record, humidity, rainfall, AQI), IoT sensors (error/warning rate,
  worst device, battery, silent devices), text/reviews (rating,
  sentiment share, keywords), survey (Likert averages, satisfied %,
  NPS) and geo (valid coordinates, centroid, revenue/footfall per
  place). Measure semantics everywhere: flows are summed, levels/
  rates averaged, cumulative/balance taken latest-per-entity — daily
  cumulative COVID rows, stock prices, temperatures and Likert scores
  are never summed into fake totals. Cohort dates (store open /
  joining / birth) never fake a measure trend or forecast.
  Domain-gap rules: anomaly alerts default to the flow measure
  (`new_cases`, not cumulative `total_cases` — cumulative alerts are
  refused with the suggested flow); a forecast whose best-model
  backtest MAPE exceeds 100% is **refused** with the leaderboard shown
  and no invented numbers; cumulative forecasts never fall below the
  latest cumulative level; the stock forecast defaults to **Close**
  (not Volume) and the deepest max-drawdown symbol gets its own
  insight/KPI; the custom chart builder defaults aggregation per
  measure (mean for temperature/satisfaction, latest for close/
  cumulative, total only for flows); weather units (°C/%, mm, km/h,
  hPa) come from column names and are never invented when unstated;
  survey NPS is explained as promoters − detractors on a −100 to
  +100 scale (passives excluded, not a percent or the 0–10 average);
  every chart carries a plain-English subtitle (total/share vs
  average/latest ranking) in the app and HTML export.
- **Messy real-world files**: padded/duplicate headers, ISO dates
  never swapped, ambiguous slash dates day-first, currency/comma/
  accounting-negative/percent/unit/lakh-crore/word numbers parsed,
  mixed percent scales fixed, case-variant categories merged, emails
  lower-cased, free text and latitude/longitude never charted as
  measures
- Auto KPI cards: rows/orders, total/average measure, total profit +
  margin, total quantity, date range
- Dashboard charts for **every** breakdown the data supports: monthly
  trend + sales by category/region/product/salesperson/payment method
  (any low-cardinality category column), plus profit-by-category,
  quantity-by-category and their monthly trends. Identifier columns
  (order_id) are never charted. The agent decides **how many charts**
  the data supports (Auto, typically 5-9; or pick 4-12 in Dashboard
  controls) and each chart **starts in its best-fit type** — donut for
  share of a whole with few groups (region, payment), bar for ranking
  (product, salesperson), line for time — with a **chart-type
  switcher** on every chart — category data: Bar / Horizontal bar / Pie /
  Donut / Line / Area / Table; trend & forecast: Line / Area / Bar /
  Table; RCA contribution: Bar / Horizontal bar / Table (pie is not
  offered where it would mislead: time series, negative points).
  Q&A answer charts are switchable too, and the answer stays on screen
  while switching
- **Dashboard controls (Page 2)**: theme, font, font color, text size and chart count. Background theme background theme (Light, Dark,
  Ocean Blue, Forest Green, Sunset, Royal Purple, Charcoal), font
  (Default/Arial/Verdana/Trebuchet/Georgia/Times/Courier), font color
  (Auto-match-theme, presets, or custom color picker, with a readability
  warning if contrast is too low), and a text-size slider (12-24px,
  headings and chart text scale too). Charts follow the theme/font
- Auto insights in simple language
- Actionable recommendations with evidence numbers and concrete steps
  (sales-drop recovery steps, weakest segment, concentration risk)
- Future prediction: ONE named winner-model forecast used everywhere
  (dashboard, bullets, Q&A, HTML/PDF/Excel) — measure selector offers
  Sales/Profit/Quantity first, then EVERY other numeric column in the
  file (any dataset); horizon 1-12 months with the period total (or
  average for rate/percent measures, which are averaged by month, never
  summed), interval band connected to actuals, backtest MAPE, and a
  seasonal-naive (same month last year) benchmark in the leaderboard;
  refuses to forecast with <6 months history instead of faking it.
  Q&A understands "profit next year", "quantity next 12 months",
  "agle saal munafa kitna hoga"
- What-if inputs (scenario only, uploaded data unchanged): hypothetical
  values for the coming month(s) treated as new actuals with the
  forecast re-run after them, and future driver overrides (marketing
  spend, discount, price...) applied lagged one month as trained;
  baseline vs what-if totals are shown side by side
- Stakeholder definitions on the dashboard/exports: row grain,
  derived Sales/Profit formulas, currency/units not assumed, and
  gross-value-weighted average discount. YoY growth is shown with
  category offsets (growth drivers vs declining categories), and
  margin/discount actions are materiality-gated so small gaps do not
  become headline recommendations. Charts use a zero value axis,
  stable category colors/order, Indian number formatting without
  false precision, and donut labels with absolute values + percent.
  KPI cards are compact (Cr/L) with exact values in help. Q&A examples
  are generated from the uploaded file's actual columns. Sentinel
  missing labels ("Not Available"/"unknown"/"N/A") count as missing,
  and anomalies list source IDs, why each row is unusual, and the
  verification action. All of this is generic logic, tested across
  orders, e-commerce, sales, ticket/SLA, HR-like and complex datasets
- KPI drop RCA (generic percent KPI: binary correct/pass column or a
  percent column like `rca_accuracy`/`sla_accuracy`): breakdown by every
  category/team/type/priority dimension, contribution of each segment in
  percentage points, extra failures vs last month's rate, prevention steps.
  Honest refusal if there is no KPI column or only one month of data
- Agent goal box with plan/trace/memory (multi-step goals in one run)
- Parallel forecast model leaderboard — 7 models + seasonal-naive benchmark, same 3-month backtest,
  ranked by MAPE (verified on synthetic sample): 1 Random Forest 7.07%,
  2 Gradient Boosting 7.20%, 3 XGBoost 9.95%, 4 Baseline trend 17.78%,
  5 Ridge 28.14%, 6 MLP neural net 30.12%, 7 Linear Regression 107.33%.
  MLP/Linear honestly lose on only 12 months; agent forecasts with the
  rank-1 winner (Random Forest). XGBoost row is marked skipped if the
  optional xgboost-cpu package is not installed; other models still run.
- Anomaly detection: IsolationForest (sample: 12 of 600 rows flagged)
- Data-quality score + issues (sample: 85.5/100, outlier rows flagged)
- **Main export: single-file interactive HTML dashboard** — open it
  locally, email it, or share the link. Filters are visible at the
  top, a "Filters applied" banner always shows the current selections
  (so receivers see how data was filtered), changing filters updates
  KPIs/charts/table instantly, filter state is saved in the URL hash
  for share links, and filtered data can be downloaded as CSV. Works
  offline, no CDN. Note: data rows are embedded in the file, so share
  only with people allowed to see them. PDF/Excel report export is
  secondary (presenting/printing), built in memory, not stored
- Privacy: uploads live in session memory only, never disk/database/logs;
  "Clear my data" button wipes the session (see Privacy section)
- Chart-type switcher on every chart + theme/font/color/text-size customization
- **Dashboard customization**: dashboard name/title + subtitle, logo
  upload, background image upload (PNG/JPG/WEBP/GIF, magic-byte checked,
  2 MB cap), theme, accent/background/font colors with readability
  warning, font and text size — applied live and included in
  HTML (logo/background/colors/font), PDF (logo/title/font/accent) and
  Excel (accent headers + Customization sheet) exports
- **Custom chart builder** (`src/chart_builder.py`): user picks
  measure, breakdown (incl. monthly date), aggregation
  (sum/mean/count/median/min/max), chart type, top-N and filters;
  add/remove/reorder charts, layout saved in session and included in
  HTML/PDF/Excel exports; invalid measure/breakdown refused with the
  available list; pie on time series auto-corrected to line
- **Industry analytics** (`src/customer_analytics.py`, auto-detected,
  honest refusal when columns are absent): customer **RFM segments**
  (Champions/Loyal/At Risk/Lost... with value share + action per
  segment), monthly **cohort retention %** (blank = too new, not 0%),
  transparent rule-based **churn-risk score** with save list and
  reasons (emails masked), monthly **anomaly alerts** (spike/drop vs
  trailing median, P1/P2 + action), generic **email/CRM funnel**
  (open/click/conversion/bounce/unsubscribe rates, campaign/channel/
  status breakdowns, threshold warnings), and **prioritised
  auto-insights** ranked P1/P2/P3 by impact. Planner tools: rfm,
  cohort, churn, alerts, email_crm, priority, cleaning
- **Data cleaning & validation — best practice, no random delete**
  (`src/cleaning.py`): per-column validation (inferred type vs current
  dtype, detected date format incl. ambiguous DD/MM vs MM/DD, missing,
  sentinel labels, duplicates, outliers, invalid values) with a
  **recommended missing strategy per column + reason** (ids/dates keep,
  skewed numeric median, symmetric mean, category mode/Unknown,
  >40% missing flag). Defaults delete NOTHING: duplicates
  keep/flag/drop-exact/keep-last, outliers keep/flag/cap/drop
  (IQR/MAD/z-score, winsorise bounds clamped to the valid domain —
  counts/percents never below 0, percent max 100), missing per column
  keep/median/mean/mode/Unknown/ffill/bfill/interpolate/flag/
  drop-rows/drop-column (drops only when explicitly chosen).
  Date parsing auto-detects ISO, DD/MM/YYYY, MM/DD/YYYY, Excel
  serials, epoch s/ms, mixed formats and timezones (explicit format +
  day-first/month-first override in UI), with optional date parts
  (year/month/day/weekday/quarter). Type fixes: boolean text,
  currency/percent/comma text, integer floats, whitespace, email
  lower-casing, label-case merges, sentinel to missing. Fully
  **reversible**: audit log + cell-level change log + dropped row ids
  + original snapshot; Undo in the app restores the exact original
- **Presentation exports**: HTML/PDF/Excel now lead with executive
  summary (prioritised insights), validation, RFM/cohort/churn/
  alerts/email-CRM sections; Excel sheets are print-ready (landscape,
  fit-to-width, frozen headers, filters), HTML is print-friendly
- Q&A examples that work today (English **and Hindi/Hinglish**):
  - `sales report for Rahul past 5 months`
  - `total sales by region`
  - `top 3 salesperson` (groups by salesperson, not first column)
  - `which product sold most and why?` — top by sales AND quantity,
    with evidence: orders, units, average price, share %, profit
  - `sabse zyada bikne wala product kaun sa hai aur kyun`
  - `sales gir raha hai, agle 3 mahine ka prediction batao, kya karna chahiye`
  - `average profit`
  - `monthly trend of sales`
  - `how many rows` / `maximum sales`
  - `predict sales for next 3 months` / `profit next year` /
    `predict quantity next 12 months` (any numeric measure)
  - `why is sales dropping, what should we do?`
  - `why did RCA drop from 97 to 90?` (on ticket data)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Tests (no Streamlit needed):
```bash
python -m pytest tests -q
```

## Sample data
`data/sample_sales.csv` / `.xlsx` — 600 rows, **synthetic** (seed=42,
`source = synthetic_sample`): date, salesperson, region, product,
quantity, sales, profit. Not real company data.

`data/sample_customers.csv` / `.xlsx` — 1,891 rows, 240 customers,
**synthetic** (seed=42, `source = synthetic_customer_sample`):
customer_id, customer_email, order_date, region, product, quantity,
sales over 18 months with planted Champions / Loyal / New / At Risk /
Lost / Big Spender behaviour. In the app, pick "Customer RFM/churn
sample" to test RFM segments, cohort retention and the churn-risk
save list (emails masked) with real signal.

`data/sample_tickets.csv` / `.xlsx` — 2,000 rows, **synthetic**
(seed=42, `source = synthetic_sample`): date, category, team, ticket_type,
priority, rca_correct (1/0). Planted story: RCA accuracy 97.2% (2026-11)
→ 90.1% (2026-12). Verified RCA output: biggest contributor
category = 'Billing', -5.91 of the -7.1 points (83.2% of the drop);
Billing itself fell 95.8% → 83.1% while its volume share rose
30.8% → 44.9% (about 57 extra failures vs last month's rate). Segment
contributions sum exactly to the overall change in every dimension
(checked in tests). In the app, pick "Ticket RCA sample" to see it.

`data/sample_complex_sales.csv` / `.xlsx` — 7,304 rows, **synthetic**
(seed=42, `source = synthetic_complex_sample`): 60 months daily x
4 regions with marketing/discount/price/competitor/temperature/holiday
drivers, nonlinear interactions (marketing saturation x discount,
diminishing discount, price elasticity depending on discount, competitor
threshold), growing + phase-shifting seasonality, trend breaks, shocks,
and AR(1) noise. Regenerate + retest anytime:
`python scripts/complex_model_test.py` (writes
`outputs/complex_leaderboard.csv` + `outputs/complex_rolling_backtest.csv`).

**Complex-data leaderboard (same 7 models, same last-3-months backtest,
now WITH lagged driver features):**
1 Gradient Boosting 3.50%, 2 Ridge 5.10%, 3 XGBoost 5.33%, 4 MLP
neural net 6.30%, 5 Random Forest 9.00%, 6 Baseline 17.46%, 7 Linear
21.62%. Before driver features the winner was Ridge at 8.99% — adding
lagged marketing/discount/price/competitor/temperature/holiday cut the
winner's error from 8.99% to 3.50%. Drivers are lagged one month only:
same-month drivers would leak (next month's campaign/discount is
unknown at forecast time), and future driver values are carried
forward from the last observed value, so a big future campaign/price
change will still be missed. On complex data the easy-sample winner
(Random Forest) still falls (5th): tree models plateau at past target
values and cannot extrapolate a rising seasonal peak. The MLP improves
from 30.12% (12 months) to 6.30% (60 months + drivers) — more data and
real drivers help the neural net most. One 3-month window can still
crown a fluke, so the script also runs a rolling-origin check
(5 windows cut at 48/51/54/57/60 months): mean MAPE MLP 7.65% (best,
most stable), XGBoost 8.17%, Gradient Boosting 8.55%, Random Forest
9.17%, Baseline 10.78%, Ridge 13.80%, Linear 32.15%. Honest reading:
no model always wins; the agent must compare on the user's own data
and pick the backtest winner. Remaining error comes from trend
breaks/phase shifts breaking past patterns and 3-step recursive
forecasting compounding error.

Verified demo output on the sales sample: total sales 158,944,365.65,
top salesperson Amit Verma, "Rahul past 5 months" → 12,914,574.74
across 53 rows with monthly breakdown (cross-checked in tests against
manual Pandas filtering).

## Resume bullets
- Built an AI Data Analyst Agent (Python, Streamlit, Pandas, Plotly, scikit-learn, XGBoost) that turns any uploaded Excel/CSV into KPIs, charts, plain-language insights, recommendations and a downloadable PDF/Excel report — no data stored after the session.
- Built a planner-executor agent with natural-language Q&A (English/Hindi/Hinglish) that answers with chart + table + evidence, and refuses clearly when the asked column/person is not in the file instead of guessing.
- Added forecasting for any numeric measure (sales, profit, quantity, sessions, rates) up to 12 months with a lower-upper range and what-if scenarios: 7 models compared in parallel on the same backtest, winner auto-selected (7.07% MAPE vs 17.78% baseline on the synthetic sample).
- Added customer RFM/cohort retention, churn-risk save list, anomaly alerts, email/CRM funnel KPIs, P1/P2/P3 prioritised insights, and user-controlled data cleaning (impute/drop/cap) with before/after audit log.
- Added KPI-drop root-cause analysis (exact shift-share: rate + mix) — e.g. RCA accuracy 97.2% to 90.1%, one segment explaining 83% of the drop — plus anomaly detection, data-quality scoring, chart-type switching and theme/font customization. Validated by the test suite in tests/.

## 30-second interview explanation (simple English)
"I built an AI data analyst agent. A user uploads an Excel or CSV file.
My app first understands the columns — which are numbers, which are
categories, which are dates. Then it automatically creates KPIs, charts,
and insights, like a dashboard. After that, the user can ask questions
in simple English, for example, 'sales for Rahul in the past five
months'. My agent understands the person, the time period, and the
measure, runs the calculation with Pandas, and shows the answer with a
chart and table. Right now the language understanding is rule-based, so
no API key is needed, and I designed it so an LLM can replace the parser
later using tool-calling."

## Privacy — uploaded data is session-only
- The uploaded Excel/CSV is parsed from bytes and kept **only in that
  session's memory** (`st.session_state`) while you analyze it. The app
  **never writes uploaded rows — or anything derived from them — to disk
  or a database, and never logs them**. There is no backend storage and
  no training on user data. (`src/privacy.py`; enforced by
  `tests/test_privacy.py`, which runs upload + report export in an empty
  folder and asserts zero files are created, and scans app code for
  disk-write/logging calls.)
- Insights and the PDF/Excel report are built in in-memory buffers
  (`io.BytesIO`) only so **you can download them**; the server keeps no
  copy after your session.
- **"🗑️ Clear my data"** (sidebar) wipes the uploaded file, agent
  memory, Q&A answers and prepared reports from the session immediately
  and resets the uploader. Uploading a different file automatically
  drops every result derived from the previous one. Closing the session
  also removes the data.
- Honest caveat: analysis runs in the app server's RAM for your session
  (that is how Streamlit works), and the hosting platform may keep its
  own operational logs outside this app's control. On a public deploy,
  only upload data you are comfortable processing on that host — never
  company-confidential data. Optional LLM planner (only if you set
  `LLM_API_KEY`): sends the goal + column names only, never data rows;
  with no key, nothing leaves the server at all.

## Honest limits
- Q&A understanding is rule-based by default: it handles
  total/average/count/max/min, top-N, group-by, known category values
  (person/region/product), and last-N-months windows. Unsupported questions (missing column/person/place) are refused
  clearly instead of substituting another answer.
  With an optional LLM key, free-form questions are translated to the
  same validated Intent and computed by Pandas (see above).
- Sample data is synthetic; numbers demonstrate the pipeline, not a real
  business.
- Very large files are loaded fully into memory (fine for typical
  Excel-sized data).
- Forecast assumes the past pattern continues; price changes, campaigns
  and one-time events are unknown to it. Sample-data backtest MAPE is
  about 17.8%, so always use the lower-upper range.
- KPI RCA shows WHERE the drop came from in the data (which segment),
  not the human/process cause inside that segment — that still needs
  checking failed cases with the team. It compares the latest two months
  present in the file.
- ML/DL honesty: the neural net is a small sklearn MLP (16,8), not large
  deep learning; on 12 months of data it loses to tree models (shown in
  the comparison table). Backtest is only 3 months, so the winning model
  is indicative, not proof. More history = more trustworthy ML.
- LLM Q&A/planning are optional and off without a key; with a key only
  the question/goal + column names leave the server, never data rows.
- Next upgrade: calendar features (days-in-month), stronger seasonal
  forecast model, saved dashboards.


## Stakeholder dashboard audit (2026-12-21)

Verified on a 9,994-row orders file with List Price / cost price /
Quantity / Discount Percent and no Sales column:

- Sales*/Profit* are calculated from price × quantity (minus
  discount/cost) and disclosed once; ID/postal columns are never
  treated as measures.
- KPI cards: Orders, Total Sales*, Total Profit*, Profit margin,
  Avg order value, Avg discount — Indian number grouping.
- Auto dashboard (8 charts, varied measures): monthly Sales* trend,
  Sales* by Category, Profit* by Category, Profit margin % by
  Category, Sales* by Region, Average discount % by Category,
  Top 10 Sub Category by Sales*, Orders by Segment. Operational
  breakdowns (Ship Mode etc.) appear only when more charts are asked.
- Q&A handles margin %, average discount, order counts, per-order /
  per-unit, year/month filters, year comparison, growth leaders,
  loss-making groups, top cities, and clarifies unknown questions
  instead of guessing a total.
- Interactive HTML export uses the same aggregations (sum / mean /
  margin ratio / count) when filters change; PDF/Excel reports use
  readable KPI labels and formatted tables.
