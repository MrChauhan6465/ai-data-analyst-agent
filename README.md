# AI Data Analyst Agent

### Upload Excel/CSV or query a read-only database. Get KPIs, a dashboard, insights, root-cause analysis, Q&A and a backtested forecast — without writing code.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-analytics-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

**Live demo:** https://ai-data-agent-pro.streamlit.app/  
**Repository:** https://github.com/MrChauhan6465/ai-data-analyst-agent  
**Built by:** [Vijaykumar Chauhan](https://www.linkedin.com/in/vijaykumarchauhan/) — Data Analyst & Data Science

> **Verified proof:** 436 automated tests · 22/22 dataset/domain audit ·
> exact call-center reconciliation (248,373 incoming = 221,234 answered
> + 27,139 abandoned) · large-data benchmark in
> `scripts/benchmark_large.py` · live demo verified end-to-end.

> **The differentiator:** this is not a chart generator that sums every numeric
> column. It detects what each measure *means* — flows are summed, rates and
> levels are averaged, cumulative values and balances are taken latest per
> entity, stock symbols stay separate, partial months are labelled, and a
> forecast that fails its backtest is refused instead of invented.

![Dashboard screenshot placeholder](docs/screenshots/01-dashboard-placeholder.svg)

<sub>Placeholder image. Replace it with a real dashboard screenshot —
see [`docs/screenshots/README.md`](docs/screenshots/README.md).</sub>

---

## Why I built this

Business users often have the data in Excel, but still wait for an analyst to
build a dashboard and answer follow-up questions. I built an agent that does
that first pass automatically:

1. **Understand the file** — profile columns, detect dates/categories/measures,
   validate quality and suggest safe cleaning.
2. **Build the dashboard** — stakeholder KPIs, charts, prioritised insights
   and evidence-based recommendations.
3. **Explain what changed** — KPI-drop root-cause analysis by segment.
4. **Answer questions** — English, Hindi and Hinglish Q&A with table + chart.
5. **Look ahead honestly** — compare forecast models on the same backtest,
   show a range, and refuse when the data cannot support a forecast.

Every number is computed from the uploaded data with Pandas. An optional LLM
can help plan or translate a question, but it **never computes numbers and
never receives data rows**.

## What it can analyse

Upload your own `.xlsx`, `.xls` or `.csv`, or try a built-in sample:

| Data kind | Example output |
|---|---|
| Sales / orders / e-commerce | Revenue, profit, margin, AOV, discount, region/product trends |
| Customers / CRM | RFM segments, cohort retention, churn-risk save list |
| Tickets / SLA / operations | Breach rate, CSAT/resolution KPIs, KPI-drop RCA |
| Call-center aggregates | Incoming/answered/abandoned reconciliation, answer & abandonment rates, service level, weighted answer-speed/talk/waiting durations |
| Epidemic time series | Latest cumulative cases, CFR, recovery, positivity, alerts |
| Stocks OHLCV | Per-symbol return, volatility, max drawdown, Close forecast |
| Weather / IoT | Temperature/rainfall/AQI or device error and battery KPIs |
| Survey / reviews | Likert averages, satisfied %, NPS, sentiment and keywords |
| Personal finance | Income vs spending, savings rate, latest balance |
| Messy real-world files | Currency/percent text, duplicate headers, mixed dates, sentinel missing values |

> **Synthetic-data label:** every built-in sample is synthetic and labelled
> as synthetic in the app. Sample numbers demonstrate the pipeline; they are
> not real company results. When you upload your own file, no synthetic label
> is added — the dashboard is built from your data.

## Screenshots

| Dashboard | Q&A + forecast | RCA + exports |
|---|---|---|
| ![Dashboard placeholder](docs/screenshots/01-dashboard-placeholder.svg) | ![Q&A and forecast placeholder](docs/screenshots/02-qa-forecast-placeholder.svg) | ![RCA and export placeholder](docs/screenshots/03-rca-export-placeholder.svg) |

<sub>These are clearly marked placeholders until real screenshots are captured.
Capture instructions: [`docs/screenshots/README.md`](docs/screenshots/README.md).</sub>


## Database, security and scale

- **Read-only database connector** — SQLite file or built-in demo,
  PostgreSQL and MySQL. Defence in depth: SELECT-only query
  validation, read-only transactions/authorizer, row cap (default
  100k, hard max 500k) with truncation flagged, statement timeout,
  and private/local hosts blocked on public deployments (SSRF guard;
  `ALLOW_PRIVATE_DB_HOSTS=1` for local development only). Credentials
  live in session memory only — never saved, logged or echoed. Use a
  dedicated read-only database user.
- **Optional reCAPTCHA anti-bot gate** — set `RECAPTCHA_SITE_KEY` and
  `RECAPTCHA_SECRET_KEY` in Streamlit secrets or environment to enable
  the checkbox on submit/analyze actions; verification is server-side
  and fails closed. With no keys configured the app runs exactly as
  before (local/demo friendly). reCAPTCHA stops bot abuse of the live
  app; it does not protect source code.
- **Privacy** — uploaded/queried data is session-only, never stored or
  logged; saved dashboard templates contain configuration only, never
  rows; the optional LLM receives question + column names only, never
  data rows; HTML exports embed rows so filters work offline and say
  so — share them only with people allowed to see that data.
- **Semantic correction** — confirm or fix detected column meanings
  (sum / average / latest / category / date / identifier / ignore).
- **Statistical evidence** — correlations, group-difference tests with
  95% confidence intervals and effect sizes, A/B proportion tests.
  Significance is labelled as association, never causal proof.
- **Power BI exports** — pack (cleaned CSV + DAX measures + Power
  Query M + schema + instructions) and an experimental Power BI
  Project (.pbip folder: TMDL semantic model + PBIR report) to open
  in Power BI Desktop, edit, save as .pbix or publish. Never a
  renamed fake .pbix; PBIP is not Desktop-verified by the generator.
- **Excel sheets & joins** — pick a sheet and header row; join a
  second table on a key with matched/unmatched reconciliation and
  duplicate-key growth warnings.
- **Large data** — `python scripts/benchmark_large.py` measures
  100k/500k/1M-row clean/profile/dashboard/insights/Q&A/forecast/
  export with exact-total checks. Detection is sampled, profiling is
  cached per dataset fingerprint, cleaning maps per distinct value,
  and anomaly scoring samples evenly above 50k rows (stated in UI).
  Measured 2026-12-26 (this repo, synthetic sales): 100k rows —
  clean 1.1s, dashboard plan 3.2s, insights 6.7s, Q&A 0.3s;
  500k — clean 5.4s, plan 7.7s, insights 9.4s, Q&A 0.6s, peak
  423MB; 1M — clean 11.0s, plan 13.2s, insights 14.2s, Q&A 0.9s,
  forecast 1.4s, peak 496MB, totals exact at every size. Exports are
  the slowest stage at 1M (HTML/Excel ~64-66s) because they rebuild
  report sections; dashboard use stays interactive.

## Key features

### Dashboard and insights
- Automatic KPI cards with correct aggregation per measure type
- 5–9 auto-selected charts, each with a bar / line / donut / area / table switcher
- Custom chart builder: measure, breakdown, aggregation, top-N and filters
- P1/P2/P3 prioritised insights: what is wrong, what may happen, what to do
- Evidence-based recommendations tied to computed numbers, not generic advice
- Dashboard name, subtitle, logo, background, theme, font and text-size controls
- Responsive phone layout: KPI cards and charts stack in one column, upload/submit controls are full-width, tables scroll inside their own box

### Agent Q&A
- Multi-part goals, for example:  
  *“Sales dropping why, predict next 3 months, and what should we do?”*
- Planner → tool registry → execution trace → session memory → final synthesis
- Questions such as `total sales by region`, `top 3 salesperson`,
  `which age group has highest satisfaction`, and
  `sales gir raha hai, agle 3 mahine ka prediction batao`
- Clear refusal when a column, person or place is not in the file — no guessing
- Optional LLM translation/planning with validated intent; free rule-based
  mode works with no API key

![Q&A and forecast screenshot placeholder](docs/screenshots/02-qa-forecast-placeholder.svg)

### Forecasting and ML
- Forecast any suitable numeric measure for 1–12 months
- Seven models compared on the same backtest: baseline trend, Linear
  Regression, Ridge, Random Forest, Gradient Boosting, XGBoost and a small
  MLP neural network, plus a seasonal-naive benchmark
- Winner selected by backtest MAPE; lower–upper range always shown
- Driver columns such as marketing, discount, price and holiday are lagged
  one month to avoid same-month leakage
- What-if scenarios without changing the uploaded data
- Honest refusal for too little history or backtest MAPE above 100%

### Root-cause analysis
- For a falling percent KPI, exact shift-share decomposition separates
  **rate effect** from **mix effect** for every segment
- Segment contributions sum to the overall KPI change
- Shows the biggest contributor, extra failures versus last month's rate,
  and prevention steps

![Root-cause and export screenshot placeholder](docs/screenshots/03-rca-export-placeholder.svg)

### Cleaning, quality and exports
- Data-quality score, validation report and per-column cleaning recommendations
- Missing values, duplicates and outliers are **never deleted by default**;
  every destructive choice is explicit, audited and reversible with Undo
- Interactive single-file HTML dashboard export with filters and share-link state
- Print-ready PDF report and Excel workbook export
- Uploaded data stays in session memory only; **Clear my data** wipes it

## How it works

```mermaid
flowchart TD
    A[Upload Excel / CSV<br/>or choose a synthetic sample] --> B[Profile + validate<br/>types, dates, quality, semantics]
    B --> C[Safe cleaning<br/>recommendations + audit + undo]
    C --> D[Dashboard<br/>KPIs, charts, insights, actions]
    D --> E[Ask the agent<br/>planner, tools, trace, memory]
    D --> F[Forecast<br/>7-model backtest leaderboard]
    D --> G[RCA<br/>rate effect + mix effect]
    E --> H[Answer with evidence<br/>text + table + chart]
    F --> I[HTML / PDF / Excel export]
    G --> I
    H --> I
```

### Correct-aggregation rules

| Measure type | Correct treatment | Example |
|---|---|---|
| Flow | Sum | Sales, quantity, new cases |
| Rate / level | Average | Margin %, temperature, satisfaction |
| Cumulative / balance | Latest per entity | Total cases, account balance |
| Price | Latest/average per symbol | Stock Close by symbol |
| Partial period | Label and handle separately | Month-to-date sales, partial Dec |

These rules are the core design decision. Summing cumulative COVID cases,
stock prices or Likert scores would create impressive-looking but false KPIs.

## Get started

### Prerequisites

- Python 3.11 or newer
- Git (only needed to clone the repository)

### 1. Clone

```bash
git clone https://github.com/MrChauhan6465/ai-data-analyst-agent.git
cd ai-data-analyst-agent
```

### 2. Create a virtual environment

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, usually <http://localhost:8501>.

### 5. Try it in two minutes

1. Choose a built-in sample, such as **Sales**, **Customer RFM/churn** or
   **Ticket RCA**. Notice the synthetic-data label.
2. Click **Submit** and explore KPIs, insights and charts.
3. Ask: `which region has the highest total sales and how much?`
4. Open the forecast section and compare the model leaderboard and range.
5. Export the HTML dashboard.
6. Upload your own Excel/CSV and repeat — your file is analysed in-session.

### Optional LLM mode

No API key is required. To enable optional LLM planning/Q&A translation:

```bash
# Windows PowerShell
$env:LLM_API_KEY = "your-key"

# macOS / Linux
export LLM_API_KEY="your-key"
```

Optional settings: `LLM_MODEL` and `LLM_BASE_URL`. Only the goal/question and
column names/types are sent; data rows are never sent, and Pandas still
computes every number. Any LLM error falls back to the rule-based path.

## Architecture

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit two-page UI: upload/submit, then dashboard |
| `src/analyzer.py` | Column profiling, KPIs, chart data, auto insights |
| `src/domain_analytics.py` | Epidemic, finance, stocks, weather, IoT, survey, text and geo KPIs |
| `src/cleaning.py` / `src/data_quality.py` | Validation, safe cleaning, audit log, undo, quality score |
| `src/dashboard.py` / `src/charts.py` | Dashboard plan, chart selection and chart-type switching |
| `src/chart_builder.py` | User-built charts with measure-aware defaults |
| `src/planner.py` | Goal planning, tool registry, trace and session memory |
| `src/agent.py` | Rule-based question → validated intent → Pandas execution |
| `src/llm_qa.py` | Optional LLM question translation into the same validated intent |
| `src/forecast.py` / `src/ml_models.py` | Forecast semantics, backtesting, 7-model leaderboard, anomalies |
| `src/rca.py` | KPI-drop shift-share root-cause analysis |
| `src/customer_analytics.py` | RFM, cohorts, churn risk, alerts and email/CRM analytics |
| `src/recommend.py` | Evidence-based stakeholder recommendations |
| `src/html_dashboard.py` / `src/report.py` | HTML, PDF and Excel exports |
| `src/privacy.py` | Session-only data handling guarantees |
| `tests/` | Regression tests across domains, messy files, Q&A, forecast and exports |

```text
ai-data-analyst-agent/
├── app.py
├── requirements.txt
├── data/                    # synthetic sample CSV/XLSX files
├── docs/screenshots/        # screenshot placeholders + capture checklist
├── scripts/                 # complex-data model benchmark
├── src/                     # analytics, agent, forecast, RCA, exports
└── tests/                   # automated regression suite
```

## Sample data

All samples are **synthetic**, generated for demonstration and testing:

- `data/sample_sales.csv` — sales, profit, region, product and salesperson
- `data/sample_customers.csv` — customer orders for RFM, cohorts and churn
- `data/sample_tickets.csv` — ticket RCA accuracy with a planted KPI drop
- `data/sample_complex_sales.csv` — 60 months with marketing, discount,
  price, competitor, temperature and holiday drivers

Additional epidemic, stocks, weather and survey samples are generated in the
app. Their synthetic label stays visible so sample output is never mistaken
for a real business result.

## Testing

```bash
python -m pytest tests -q
```

The suite covers any-domain aggregation, messy-file parsing, cleaning safety,
Q&A refusals, forecast semantics, RCA arithmetic, privacy, chart rendering
rules and HTML/PDF/Excel exports. The current build was validated against
sales, customer, ticket, epidemic, stocks, weather and survey samples.

## Privacy

- Uploads are parsed and kept only in the current Streamlit session memory.
- Uploaded rows are not written to disk or a database and are not logged.
- Reports are generated in memory for download; the server keeps no copy.
- **Clear my data** removes the upload, answers, memory and prepared exports.
- HTML exports embed data rows, so share them only with people allowed to
  see that data.
- On any public deployment, do not upload company-confidential data.

## Honest limits

- Rule-based Q&A covers common analytical intents; unsupported questions are
  refused clearly instead of guessed.
- The neural network is a small scikit-learn MLP, not large deep learning.
- Forecasts assume past patterns continue; future campaigns, price changes
  and one-off events are unknown unless supplied as drivers/what-if inputs.
- Stock and epidemic outputs are descriptive analytics, not investment or
  medical advice.
- Very large files are loaded into memory, so this is best for typical
  Excel/CSV-sized datasets.
- RCA identifies **where** a KPI drop came from in the data; the human or
  process cause inside that segment still needs investigation.

## Roadmap

- [ ] Add real screenshots and a short demo video/GIF
- [x] Deploy the live Streamlit demo
- [ ] Calendar features such as days-in-month for forecasting
- [ ] Stronger seasonal forecasting with longer histories
- [ ] Saved dashboard layouts and reusable analysis templates

See [`ROADMAP.md`](ROADMAP.md) for the learning plan and interview preparation,
[`DEPLOY.md`](DEPLOY.md) for deployment notes, and
[`RUN-ON-DESKTOP.md`](RUN-ON-DESKTOP.md) for Windows desktop instructions.

## 30-second interview explanation

> “I built an AI Data Analyst Agent. A user uploads an Excel or CSV file, and
> the app first understands which columns are measures, categories and dates —
> including whether a measure should be summed, averaged or taken as the
> latest value. It then builds KPIs, charts, insights and recommendations,
> explains KPI drops with root-cause analysis, answers questions in English
> or Hinglish, and compares seven forecast models on the same backtest before
> predicting. The key engineering choice is trust: numbers always come from
> Pandas, unreliable forecasts are refused, and uploaded data stays only in
> the session.”

## Author

**Vijaykumar Chauhan**  
Data Analyst & Data Science at Arcadia · Python · SQL · Machine Learning · Power BI  
[LinkedIn](https://www.linkedin.com/in/vijaykumarchauhan/) ·
[GitHub](https://github.com/MrChauhan6465)

---

<sub>Built with Python, Pandas, Streamlit, Plotly, scikit-learn and XGBoost.
Built-in samples are synthetic; uploaded files are analysed session-only.</sub>
