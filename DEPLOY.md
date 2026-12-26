# Deploy free on Streamlit Community Cloud — step by step

Your app is ready to deploy. No secrets / API keys are needed
(the agent's rule planner, ML models, anomaly detection and PDF/Excel
export all run free). Optional: to enable LLM planning + LLM free-form Q&A, add secret
`LLM_API_KEY` (optional `LLM_MODEL` / `LLM_BASE_URL`) in Streamlit Cloud
Advanced settings — never commit keys to GitHub. Only the question/goal +
column names are sent to the LLM, never data rows; without a key the free
rule planner/parser is used.
You only need your own free GitHub account and a free Streamlit account
(sign in with GitHub). Total time: about 10 minutes.

## Step 1 — Create a GitHub repo

1. Go to https://github.com and sign in (or create a free account).
2. Click the **+** (top right) → **New repository**.
3. Repository name: `ai-data-analyst-agent`
4. Keep it **Public** (free Streamlit Cloud needs a public repo,
   or you grant it access to a private one).
5. Do **not** tick "Add a README" (this project already has one).
6. Click **Create repository**.

## Step 2 — Push this project to GitHub

Unzip `ai-data-analyst-agent.zip`, open a terminal inside the unzipped
folder, then run (replace `YOUR-USERNAME` with your GitHub username):

```bash
git init
git add .
git commit -m "AI Data Analyst Agent"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ai-data-analyst-agent.git
git push -u origin main
```

No terminal? On the empty GitHub repo page click
**uploading an existing file**, drag in all files/folders from the
unzipped project (including `app.py`, `requirements.txt`, `src/`,
`data/`, `.streamlit/`), and click **Commit changes**.

Check on GitHub that these files are at the top level of the repo
(not inside an extra folder): `app.py`, `requirements.txt`, `src/`.

## Step 3 — Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io and click **Sign in** →
   **Continue with GitHub** → authorize.
2. Click **Create app** (or **New app**).
3. Choose **Deploy a public app from GitHub**.
4. Fill in:
   - Repository: `YOUR-USERNAME/ai-data-analyst-agent`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: pick something like `ai-data-analyst-agent`
     (your link becomes `https://ai-data-analyst-agent.streamlit.app`
     if that name is free).
5. Optional: **Advanced settings** → Python version **3.12**
   (3.11 also works). Leave Secrets empty — none are needed (or add `LLM_API_KEY` there for
optional LLM planning/Q&A).
6. Click **Deploy**. First build takes a few minutes while it
   installs `requirements.txt`.

## Step 4 — Check your live app

1. Open your app URL. You should see the synthetic sales sample
   dashboard with KPIs, charts, insights, recommendations,
   future prediction, and the Q&A box.
2. Switch the sample selector to
   **Ticket RCA sample (97% → 90% drop)** and check the
   KPI drop root-cause section.
3. Upload your own Excel/CSV and ask a question, e.g.
   `sales report for Rahul past 5 months` or
   `why did RCA drop from 97 to 90?`
4. Put the live URL on your resume and LinkedIn Projects section.

## Updating the app later

Push new code to GitHub (`git add . && git commit -m "update" && git push`)
and Streamlit Cloud redeploys automatically.

## Troubleshooting

- **ModuleNotFoundError**: check `requirements.txt` is at repo top
  level and lists streamlit, pandas, numpy, plotly, openpyxl, xlrd.
- **App file not found**: main file path must be exactly `app.py`,
  and `app.py` must not be inside a subfolder in the repo.
- **App sleeps after inactivity**: free tier apps sleep; anyone
  opening the link wakes it in ~30 seconds. Normal, not an error.
- **Uploaded data**: files you upload in the app are kept only in
  that session's memory — never written to disk/database, never logged,
  reports are generated in memory for download, and the sidebar
  "Clear my data" button wipes the session. Still, analysis runs in
  the host server's RAM, so do not upload company-confidential data
  to a public app.

## Run locally instead

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional: reCAPTCHA anti-bot gate

1. Create a reCAPTCHA v2 checkbox site at
   https://www.google.com/recaptcha/admin and add your app domain
   (e.g. `ai-data-agent-pro.streamlit.app`, plus `localhost` for dev).
2. In Streamlit Cloud → app → Settings → Secrets (or environment
   variables locally), set:

   ```toml
   RECAPTCHA_SITE_KEY = "your-site-key"
   RECAPTCHA_SECRET_KEY = "your-secret-key"
   ```

3. Redeploy/restart. The checkbox appears on Page 1 and submit /
   database-analyze actions verify server-side. Remove both keys to
   disable. Never commit keys; `.streamlit/secrets.toml` is gitignored.

## Optional: database connector

- SQLite: upload a `.db` file or use the synthetic demo database.
- PostgreSQL/MySQL: enter host/port/database and a **dedicated
  read-only user** (SELECT only on the needed schema). Credentials are
  session-only. Public deployments block private/local hosts; for a
  local database run the app locally with `ALLOW_PRIVATE_DB_HOSTS=1`.
- Corporate/VPN databases are unreachable from public hosting by
  design — use an IP-allowlisted read replica or run locally.
