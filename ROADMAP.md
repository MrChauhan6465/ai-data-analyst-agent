# Product Roadmap — AI Data Analyst Agent

Trust-first analytics for single-table Excel/CSV and read-only database
queries: correct aggregation semantics, reconciled root-cause analysis,
questions answered without inventing columns, and forecasts only when
backtesting supports them.

## Shipped

- Any-domain Excel/CSV analysis (sales, customers, tickets/SLA,
  call-center, epidemic, stocks, weather/IoT, survey, finance, messy
  files) with measure-semantics-aware KPIs and charts.
- Excel sheet selection, header-row selection, and two-table joins
  with row-count reconciliation and duplicate-key warnings.
- Read-only database connector: SQLite file/demo, PostgreSQL, MySQL.
  SELECT-only validation, read-only transactions, row/time limits,
  session-only credentials, private-host blocking on public deploys.
- Semantic confirmation screen: users can correct detected column
  meanings (sum / average / latest / category / date / identifier).
- Statistical evidence layer: correlations, group-difference tests
  with confidence intervals and effect sizes, A/B proportion tests.
- Saved dashboard templates (configuration only — never raw data).
- Optional reCAPTCHA anti-bot gate (keys via secrets/env; disabled
  by default for local/demo use).
- Interactive HTML export with working filters, plus PDF/Excel.
- Large-data path: sampled detection, profile caching, unique-value
  cleaning maps, sampled anomaly scoring (see benchmark script).

## Next

- Google Sheets / REST API connectors with the same read-only model.
- Parquet/JSON input; multi-file union with schema reconciliation.
- Daily/weekly forecast frequencies, calendar/holiday features,
  rolling-origin backtests, WAPE alongside MAPE.
- Authentication and permissioned saved dashboards (product mode).
- CI workflow, container image, module refactoring for maintainability.

## Honest limits

- Heuristic column detection can still misread unusual schemas; the
  semantic confirmation screen exists for exactly that.
- Forecasting is monthly-first; prediction intervals are heuristic,
  not calibrated statistical intervals.
- RCA decomposition is exact accounting, not causal proof.
- Streamlit hosting sleeps and recomputes; very large files are
  capped/sampled in places, always stated in the UI/export.
- A public demo cannot reach private/VPN databases by design.
