# Run the AI Data Analyst Agent on your Windows desktop

Simple step-by-step. Total first-time setup: about 10-15 minutes
(mostly downloads). After that, starting the app takes under a minute.

You need: a Windows laptop/desktop and internet for the first install.
No paid account, no API key needed — everything works free.

---

## Step 1 — Install Python (one time only)

1. Open your browser and go to **https://www.python.org/downloads/**
2. Click the big **Download Python 3.12** button (any 3.11/3.12/3.13 is fine).
3. Run the downloaded installer.
4. **IMPORTANT:** on the first installer screen, tick the checkbox
   **"Add python.exe to PATH"** at the bottom. Then click
   **Install Now**.
5. When it finishes, click **Close**.

Check it worked: press **Windows key**, type `cmd`, press **Enter**.
In the black window type this and press Enter:

```
py --version
```

You should see something like `Python 3.12.x`. If you see an error,
Python was not added to PATH — reinstall and tick that checkbox in
step 4.

## Step 2 — Unzip the project

1. Download `ai-data-analyst-agent.zip` (from chat / your files).
2. Right-click the zip → **Extract All...** → choose a simple folder,
   for example `C:\Users\<your-name>\Documents\ai-data-analyst-agent`.
   Avoid very long paths and folders with spaces if possible.
3. Open that folder. You should see `app.py`, `requirements.txt`,
   `README.md`, and folders named `src`, `data`, `tests`.

## Step 3 — Open a terminal inside the project folder

1. Open the project folder in File Explorer.
2. Click in the **address bar** at the top, type `cmd`, press **Enter**.
   A black Command Prompt window opens, already inside the folder.

## Step 4 — Create a virtual environment (one time only)

A virtual environment keeps this project's packages separate from
everything else on your PC. In the black window, run:

```
py -m venv .venv
```

Wait for it to finish (no message = success). Then activate it:

```
.venv\Scripts\activate.bat
```

Your prompt now starts with `(.venv)`. That means it worked.
(You must run this activate command every time you open a new terminal
for this project.)

> Using PowerShell instead of cmd? The activate command is
> `.venv\Scripts\Activate.ps1`. If PowerShell blocks it with an
> "execution policy" error, run this once in that window, then retry:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
> (This only affects that one window, nothing permanent.)

## Step 5 — Install the packages (one time only)

With `(.venv)` showing, run:

```
pip install -r requirements.txt
```

This downloads Streamlit, Pandas, scikit-learn, XGBoost, Plotly etc.
It can take a few minutes. Wait until you see the prompt again with
no red errors.

## Step 6 — Start the app

```
streamlit run app.py
```

Your browser should open automatically at **http://localhost:8501**
If it does not open, copy that address into your browser yourself.

You will see the dashboard with sample data already loaded. Try:

- The **agent goal box** at the top — click **▶ Run agent** and watch
  the thinking trace (each tool step).
- **Ask the agent** box near the bottom, e.g.
  `sales report for Rahul past 5 months`, `total sales by region`,
  `predict next 3 months`, `why is sales dropping, what should we do?`
- The **forecast model leaderboard** — 7 models compared, winner picked.
- Sidebar **🎨 Customize** — background theme, font, font color,
  text size. Every chart has a chart-type switcher (bar/pie/line...).
- Switch the sample selector to the **ticket RCA sample** and ask
  `why did RCA drop?`
- Upload your own **Excel (.xlsx) or CSV** file with the uploader.
  Your file stays in the app's memory only — it is never saved to
  disk by the app. Use **🗑️ Clear my data** in the sidebar to wipe it.
- **Prepare PDF + Excel report** → download buttons appear.

## Step 7 — Stop the app

Go back to the black terminal window and press **Ctrl + C**.
Then you can close the window.

## Next time (after first setup)

1. Open the project folder → address bar → type `cmd` → Enter.
2. `.venv\Scripts\activate.bat`
3. `streamlit run app.py`

That is it — no reinstall needed.

---

## Optional: LLM free-form questions

Without any key, Q&A is rule-based and free. If you later get an
OpenAI-compatible API key and want free-form questions, set it in the
same terminal **before** starting the app:

```
set LLM_API_KEY=your-key-here
streamlit run app.py
```

(PowerShell: `$env:LLM_API_KEY="your-key-here"`)

The LLM only translates your question into a structured query —
Pandas still computes every number, and only your question + column
names are sent, never your data rows. Never share your key with
anyone or paste it into chat/code files. If the key is wrong or the
network fails, the app automatically falls back to the free parser.

## Troubleshooting

| Problem | Fix |
|---|---|
| `py` is not recognized | Python not on PATH. Reinstall Python and tick **Add python.exe to PATH** (Step 1). Or try `python --version`. |
| `pip` is not recognized | You forgot to activate: run `.venv\Scripts\activate.bat` first (prompt must show `(.venv)`). |
| PowerShell blocks Activate.ps1 | Use cmd instead, or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window first. |
| `streamlit` is not recognized | Activate the venv (above), or run `py -m streamlit run app.py`. |
| Port 8501 already in use | Another copy is running. Close it with Ctrl+C, or start on another port: `streamlit run app.py --server.port 8502` then open http://localhost:8502 |
| XGBoost install fails / very slow | Open `requirements.txt`, delete the `xgboost-cpu` line, run pip install again. The app still works — XGBoost row shows "skipped" in the leaderboard. |
| Browser shows blank / old page | Press **Ctrl + F5** to hard-refresh. Make sure the terminal still shows the app running (no error). |
| Upload rejected | Only `.csv`, `.xlsx`, `.xls` files are accepted. Check the file extension. |
| App feels slow first run | Normal — first start loads ML libraries. Later starts are faster. |

## Good to know

- The sample datasets are **synthetic** (made-up) — for learning/demo.
- Do not upload company-confidential data to any public deployment.
  Running it on your own desktop like this keeps data on your PC.
- Want it online free instead? See `DEPLOY.md` (Streamlit Community
  Cloud + your GitHub account).
- Want to learn how it works? See `ROADMAP.md` and the learning-guide
  PDF in the project folder.
