# GitHub publish checklist (today)

Repository name: `ai-data-analyst-agent`
Description: `Any-domain Excel/CSV → KPIs, dashboard, RCA, Q&A and backtested ML forecasts. Correct aggregation, honest refusal, session-only data.`
Topics: `data-science`, `machine-learning`, `streamlit`, `pandas`, `data-analytics`, `ai-agent`, `forecasting`, `python`

## Push from Windows (in project folder)
```powershell
git init
git add .
git commit -m "AI Data Analyst Agent: any-domain analytics, RCA, Q&A and backtested forecasts"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/ai-data-analyst-agent.git
git push -u origin main
```

Create the empty public repo on GitHub first with the name above. Do not add a README/.gitignore on GitHub (this folder already has them), or the first push will conflict.

## After push
1. Pin the repo on your GitHub profile.
2. Replace `[ADD GITHUB LINK AFTER PUSH]` in `LINKEDIN-POST.md`.
3. Deploy free on Streamlit Community Cloud from the repo (`app.py`), then replace the live-demo placeholder.
4. Add repo + demo links to resume Projects and LinkedIn Featured/Projects.
5. Post `LINKEDIN-POST.md` with a dashboard screenshot/video; pin the first comment.

## Honesty guardrails for interviews
- Samples are synthetic; say so.
- MLP is a small neural-net demo, not large deep learning.
- Rule-based Q&A works without an API key; optional LLM never computes numbers and never receives data rows.
- Stock/epidemic outputs are descriptive analytics, not investment/medical advice.
