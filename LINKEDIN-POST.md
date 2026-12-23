# LinkedIn post — ready to publish

Most dashboards fail on real data, not demo data.

So I built an **AI Data Analyst Agent** and tested it the hard way: sales, customers, tickets/SLA, epidemic, stocks, weather and survey files — plus messy formats.

Upload Excel/CSV → it profiles and cleans the data, builds KPIs + charts, explains what is wrong, finds root cause, answers questions in plain English/Hinglish, and forecasts with a backtested model leaderboard.

The part I care about most: it knows what **not** to do.

• Cumulative cases are never summed like daily sales  
• Stock prices are shown per symbol, not collapsed into one fake average  
• Temperature/satisfaction are averaged, not totalled  
• Partial months do not trigger fake drop alerts  
• A forecast with >100% backtest error is refused, not dressed up  
• Every number comes from Pandas — the optional LLM only plans/translates, never invents values

Built with Python, Pandas, Streamlit, Plotly, Scikit-learn and XGBoost. Synthetic sample data only; uploaded data stays session-only.

I am a Data Analyst transitioning to Data Scientist, open to Data Scientist / ML / Analytics roles. Happy to walk through the architecture, trade-offs and failures in an interview.

GitHub: [ADD GITHUB LINK AFTER PUSH]  
Live demo: [ADD STREAMLIT LINK AFTER DEPLOY]

What would you test first with your own Excel file — dashboard, Q&A, root cause, or forecast?

#DataScience #MachineLearning #Python #DataAnalytics #AI #Streamlit #OpenToWork

## First comment (pin this)
Architecture: planner → tool registry → trace/memory → evidence synthesis. Tools include profiling, data quality, KPI/charts, RCA shift-share, anomaly alerts, forecast leaderboard and Q&A. No API key required; optional LLM receives only the question + column names/types, never data rows.

## Resume bullet
Built an industry-style AI Data Analyst Agent (Python, Streamlit, Pandas, Scikit-learn, XGBoost) that turns any-domain Excel/CSV into KPIs, dashboards, root-cause analysis, Q&A and backtested forecasts, with measure-semantics guardrails (flow vs level vs cumulative) and honest forecast refusal on high backtest error.

## LinkedIn project description
AI Data Analyst Agent — any-domain Excel/CSV analytics with automated cleaning, KPI/dashboard generation, plain-language insights, KPI-drop RCA, anomaly alerts, natural-language Q&A and a parallel ML forecast leaderboard. Designed around stakeholder trust: correct aggregation per measure type, per-entity views, partial-period handling, and refusal instead of invented numbers.
