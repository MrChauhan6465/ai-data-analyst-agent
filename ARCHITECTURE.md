# Architecture & Design Decisions

## Shape

```
Page 1 (collect)                 Page 2 (analyse)
Excel/CSV ─┐                     KPIs · charts · insights · RCA
SQLite ────┤  clean() ─► profile() ─► dashboard plan ─► Q&A agent
Postgres ──┤  (semantics)   │        forecast/ML · stats · exports
MySQL ─────┘                └─ semantic correction · templates
Optional reCAPTCHA gate on submit/analyze actions
```

`app.py` is composition only; all calculation lives in `src/` so it is
unit-testable without Streamlit. Every number is computed with Pandas;
an optional LLM only translates/plans questions (schema + question,
never rows) and its intent is validated against real columns.

## Key decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Measure semantics before KPIs (flow=sum, rate=weighted avg, cumulative=latest, duration≠date, ID≠measure) | Summing rates/balances is the classic silent analytics error | Heuristic detection can misread unusual schemas → semantic correction screen |
| Refuse absent measures/questions | A confident wrong answer destroys trust faster than "not in your data" | Some answerable-by-inference questions are declined |
| Rule-based planner by default, optional LLM | Free, deterministic, private, testable | Less flexible phrasing than a full LLM agent |
| Session-only data, no server storage | Privacy; nothing to leak or retain | No saved dashboards/history (templates store config only) |
| Read-only DB: SELECT validation + read-only transaction + row/time caps + private-host block | Defence in depth; public app must not be an SSRF probe or write path | Cannot reach VPN/private databases from public hosting |
| reCAPTCHA optional, keys via secrets/env, fail-closed when configured | Bot abuse protection without breaking local/demo | Operator must register keys; no protection until configured |
| Sampled detection + fingerprint caching for large data | Detection thresholds don't need 1M-row regex; exports reuse dashboard computation | Sampled anomaly scoring above 50k rows (stated in UI) |
| HTML export embeds capped rows | Filters work offline in one shareable file | File contains data — warned in UI and file |
| Power BI pack + experimental PBIP, never a renamed .pbix | .pbix is a Desktop artefact; faking it would break on open | PBIP not Desktop-verified by the generator; pack is the fallback |
| Forecast refuses on weak backtest | Honest uncertainty beats invented precision | Sometimes no forecast where a tool would happily draw one |

## Security model

- Credentials: session memory only, never saved/logged/echoed;
  cleared on wipe, new dataset, or explicit clear button.
- Queries: single SELECT/WITH statement, write/DDL/admin keywords
  blocked, identifier-validated table picks, database-enforced row
  cap (limit+1 truncation detection) and statement timeout.
- Network: private/loopback/link-local DB hosts blocked unless the
  operator opts in for local development.
- Secrets: environment/Streamlit secrets only; `secrets.toml`
  gitignored; reCAPTCHA secret never reaches the browser.
- Exports warn that embedded rows travel with the file.

## Performance model

Profile/dashboard/insights/ML results are cached per dataset
fingerprint (shape + columns + dtypes + numeric totals + head/tail
digest). Cleaning maps per distinct value. Detection shares are
estimated from an even sample. `scripts/benchmark_large.py` measures
100k/500k/1M rows with exact-total correctness checks.
