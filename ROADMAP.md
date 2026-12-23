# Learning Roadmap — AI Data Analyst Agent (simple English / Hinglish)

Goal: 7 din me project ko khud samajhna, chalana, aur interview me confidently samjhana.
Rule: har din sirf ek part. Pehle chalao, phir code padho, phir apne shabdon me bolo.

## Project me hota kya hai? (step by step)
1. User Excel (.xlsx) ya CSV upload karta hai — sirf ye do type accept hote hain.
2. `src/analyzer.py` columns ko pehchanta hai: number wale, category wale (naam/region), date wale.
3. Wahi file KPIs banati hai: total sales, average, rows, date range, missing cells.
4. Charts bante hain: monthly trend line + top category bar chart.
5. `src/recommend.py` numbers dekh ke action deta hai. Example: last 3 months sales 15% gir gayi to steps — kaunsa segment gira, top customers ko call karo, stock check karo, sirf usi segment par offer chalao.
6. `src/forecast.py` future prediction karta hai: purane monthly data par trend line fit karke agle 1–6 months ka estimate + lower–upper range. Saath me backtest (pichhle 3 months par test) taaki pata chale kitna bharosa karein.
7. `src/rca.py` KPI drop root-cause hai. Example: ticket RCA accuracy pichhle month 97%, is month 90% — 7 point gira. Ye har dimension (category/team/type/priority) me tod ke batata hai kaunsa segment kitne point ka zimmedar hai. Formula: contribution = rate effect (segment khud kitna bigda) + mix effect (us segment ka volume share badha/ghatta aur wo average se neeche/uper tha). Sab segments ke contribution jodo to exactly overall change aata hai — guess nahi, hisaab hai. Sample ticket data me Billing category -5.91 point (drop ka 83%) hai: Billing 95.8% → 83.1% gira aur uska share 30.8% → 44.9% badh gaya.
8. `src/agent.py` Q&A hai: question ko samajh ke (person, time period, total/average) Pandas se jawab + chart + table deta hai. "Predict next 3 months", "why is sales dropping" aur "why did RCA drop?" bhi yahi handle karta hai.
9. `src/planner.py` ASLI AGENT hai: goal lo (multi-part bhi, jaise "sales dropping why, predict next 3 months, what to do"), plan banao, tools choose karo (profile/data_quality/kpi/chart/insight/recommend/ml_forecast/anomaly/rca/qa), step by step chalao, TRACE dikhao (kaunsa tool, kyun, kitna time), session MEMORY rakho (last measure/filters), phir sab evidence jod ke final answer do. Default planner free rule-based hai; `LLM_API_KEY` env set karo to LLM sirf tools choose karega (data rows kabhi nahi bhejte, sirf goal + column names), plan validate hota hai, galti par rule planner fallback.
10. `src/ml_models.py` ML + chhota neural net: monthly data par lag features (lag1/2/3, rolling mean, month sin/cos) se 7 models ko PARALLEL chala ke leaderboard banata hai: baseline trend, Linear Regression, Ridge, Random Forest, Gradient Boosting, XGBoost aur MLP neural net (16,8 hidden layers, X aur y dono scaled) — SAME 3-month backtest, MAPE se rank. Sample par verified leaderboard: 1 Random Forest 7.07%, 2 Gradient Boosting 7.20%, 3 XGBoost 9.95%, 4 baseline 17.78%, 5 Ridge 28.14%, 6 MLP 30.12%, 7 Linear 107.33%. XGBoost na ho to row skipped likh ke baaki models chalte hain. Sach: 12 months par neural net haarta hai — ye chhota DL demo hai, bada deep learning nahi. Agent backtest winner ko choose karta hai. Saath me IsolationForest anomaly detection (sample me 600 me se 12 rows flagged).
11. `src/data_quality.py` quality score 0-100: missing, duplicates, constant columns, IQR outliers, bad dates — har issue ke peeche number. `src/report.py` poori report PDF + Excel download deta hai.
12. `app.py` Streamlit UI hai: upload box, sample choice (sales ya ticket RCA), KPIs, charts, KPI drop RCA breakdown, recommendations, forecast, Q&A — sab ek page par.

Important sach: default agent rule-based hai, LLM API key nahi chahiye. Optional LLM mode hai (`src/llm_qa.py`): `LLM_API_KEY` env set karo to LLM free-form question ko Intent me badalta hai, Intent real columns/values se validate hota hai, calculation Pandas hi karta hai — LLM number kabhi nahi banata, data rows kabhi nahi bhejte (sirf question + column names). Key na ho ya error ho to free rule parser fallback. Interview me yehi bolna — bina key ke LLM use nahi hota, ye sach hai.

## 7-day plan
### Day 1 — Python + Pandas basics
- Seekho: DataFrame, read_csv/read_excel, head, describe, groupby, sum/mean.
- Karo: sample_sales.csv kholo, total sales aur region-wise sales khud nikalo.
- Free: Kaggle Learn "Pandas" micro-course; pandas official docs "10 minutes to pandas".

### Day 2 — Data cleaning + column types
- Seekho: missing values, date parsing (pd.to_datetime), numeric vs categorical.
- Karo: `src/analyzer.py` me profile() aur clean() padho, apni ek Excel file upload karke dekho.
- Free: Kaggle Learn "Data Cleaning".

### Day 3 — KPIs + charts (Streamlit + Plotly)
- Seekho: st.metric, st.file_uploader, line/bar chart.
- Karo: `streamlit run app.py`, har section dekho, ek KPI ka naam badal ke dekho kya hota hai.
- Free: Streamlit official docs "Get started"; Plotly Python docs.

### Day 4 — Q&A agent (rule-based NLP)
- Seekho: regex basics, intent matlab question ka matlab structured form me.
- Karo: `src/agent.py` me parse_question padho. Naye sawal try karo: "top 3 salesperson", "average profit".
- Free: Python docs `re` module; regex101.com practice.

### Day 5 — Recommendations logic
- Seekho: last 3 vs previous 3 months comparison, percent change, segment analysis.
- Karo: `src/recommend.py` padho. Ek chhoti file banao jisme sales gir rahi ho, dekho recommendation badalta hai ya nahi.
- Free: koi course nahi — business thinking practice: "number gira to pehle kya check karoge?"

### Day 6 — Forecasting (time series basics)
- Seekho: trend, seasonality, train/test split time ke hisaab se (random split galat hota hai), MAE/MAPE, prediction range.
- Karo: `src/forecast.py` padho. Backtest MAPE dekho — sample data par lagbhag 17.8% hai, isliye range use karte hain, ek exact number nahi.
- Free: Kaggle Learn "Time Series" micro-course; StatQuest YouTube (linear regression, time series basics).

### Day 7 — Agent planner + ML/DL + interview practice
- Seekho: agent = planner + tools + executor + memory. Tool-calling matlab LLM sirf tool choose kare, calculation code kare.
- Karo: `src/planner.py` padho, goal "sales dropping why and predict next 3 months and what to do" chala ke trace dekho. `src/ml_models.py` me backtest table dekho — kyun Random Forest jeeta, MLP kyun haara (kam data, scaling).
- Free: scikit-learn docs (RandomForest, HistGradientBoosting, MLPRegressor, IsolationForest); StatQuest (random forest, gradient boosting).
- Interview practice:
- Project ko 30 second me bolna seekho (README me script hai).
- Neeche wale Q&A zor se bol ke practice karo.
- GitHub par project daalo, README saaf rakho, resume me 3 bullets jodo (README me diye hain).

## Interview Q&A (simple jawab)
Q: Ye project kya karta hai?
A: User Excel/CSV upload karta hai, agent auto dashboard, KPIs, charts, insights, recommendations aur future prediction deta hai, aur sawalon ke jawab chart ke saath deta hai.

Q: Agent kaise kaam karta hai, LLM use kiya?
A: Agent planner-executor hai: goal ko steps me todta hai, tool registry se tools choose karta hai (profile, quality, KPI, chart, recommend, ML forecast, anomaly, RCA), step by step chala ke trace dikhata hai, session memory rakhta hai, aur evidence jod ke final answer deta hai. Default planner free rule-based hai, API key nahi chahiye. Optional LLM planner env key se on hota hai — LLM sirf tools choose karta hai, data rows nahi bhejte, plan validate hota hai, galti par rule fallback.

Q: ML / deep learning kahan hai? Kitna accurate hai?
A: Forecast me 7 models parallel chalte hain — baseline, Linear, Ridge, Random Forest, Gradient Boosting, XGBoost, chhota MLP neural net — same 3-month backtest leaderboard, MAPE rank. Sample par Random Forest 7.07% jeeta, XGBoost 9.95%, baseline 17.78%, MLP 30.12%, Linear 107.33% — 12 months par neural net aur linear haarte hain, ye main honestly bolta hoon. Agent rank-1 winner choose karta hai. Anomaly ke liye IsolationForest hai.

Q: Complex data par kaun jeeta — deep learning ya XGBoost/Random Forest?
A: Maine 60 months ka complex synthetic data banaya (nonlinear interactions, trend breaks, shocks, seasonality shift) aur wahi 7 models chalaye (`python scripts/complex_model_test.py`). Pehle bina driver features ke Ridge 8.99% jeeta tha, Random Forest 12.84% chhatha tha — tree models past values se aage extrapolate nahi kar paate. Phir maine driver features add kiye (marketing/discount/price/competitor/temperature/holiday), lekin LAGGED one month — same-month driver use karna leakage hota kyunki forecast time par next month ka campaign/discount pata nahi hota; future driver last observed value carry-forward hota hai. Drivers ke saath Gradient Boosting 3.50% jeeta, Ridge 5.10%, XGBoost 5.33%, MLP 6.30%, Random Forest 9.00%. MLP 12 months par 30.12% tha, 60 months + drivers par 6.30% — zyada data aur real drivers neural net ko sabse zyada help karte hain. 5 rolling windows me MLP ka mean MAPE 7.65% sabse best/stable tha. Sach: koi model hamesha nahi jeetta, isliye agent har data par backtest karke winner choose karta hai.

Q: Forecast kaise kiya? Kitna accurate hai?
A: Monthly total par linear trend fit kiya, 24+ months ho to seasonal pattern bhi. Accuracy backtest se check ki: last 3 months par MAPE sample data me ~17.8%. Isliye main ek number nahi, lower–upper range deta hoon.

Q: Sales gir rahi ho to agent kya bolega?
A: Pehle evidence dega — last 3 vs previous 3 months kitna gira. Phir steps: kaunsa segment gira pehchano, top customers se reason puchho, stock/delivery check karo, sirf usi segment par offer chalao, 2 hafte me measure karo.

Q: RCA accuracy 97% se 90% gir gayi, agent kya karega?
A: Latest month vs previous month compare karega, phir category/team/type/priority har dimension me shift-share decomposition se batayega kaunsa segment kitne percentage point ka zimmedar hai. Sample me Billing -5.91 point hai, drop ka 83% — Billing khud 95.8% se 83.1% gira (rate effect -3.91) aur uska volume share bhi badha (mix effect -1.99). Phir steps: failed Billing cases tag karo, checklist fix karo, daily sample audit, weekly alert. Sach ye hai ki agent batata hai drop KAHAAN se aaya; segment ke andar asli human/process reason team ke saath failed cases dekh ke confirm karna padta hai.

Q: Data kahan se liya? Company data hai?
A: Nahi. Sales aur ticket dono sample data synthetic hain, seed fixed hai. Asli use me user apni file upload karta hai. Company ka data use nahi kiya — security reason.

Q: Sabse badi limit kya hai?
A: Q&A sirf known patterns samajhta hai (total, average, top-N, person, last N months, forecast, recommendation). Forecast past pattern assume karta hai — price change ya campaign use nahi pata. Ye limits README me likhi hain.

Q: Aage kya improve karoge?
A: Calendar features (days-in-month), better forecast model (seasonal), user login aur saved dashboards, badi files ke liye chunk processing. (LLM tool-calling Intent parser aur lagged driver features ab ho gaye hain.)

## Tools to learn (priority order)
1. Python + Pandas (sabse important)
2. Streamlit (UI) + Plotly (charts)
3. Regex basics (Q&A parser)
4. Time series basics: trend, seasonality, MAE/MAPE
5. Git + GitHub
6. scikit-learn: Random Forest, Gradient Boosting, MLP, IsolationForest, backtest/MAE/MAPE
7. Baad me: LLM APIs + tool-calling, FastAPI

## Free resources
- Kaggle Learn (kaggle.com/learn): Pandas, Data Cleaning, Time Series — free, certificate bhi.
- pandas docs: pandas.pydata.org "10 minutes to pandas"
- Streamlit docs: docs.streamlit.io
- StatQuest (YouTube): linear regression, time series simple language me
- Python docs: docs.python.org (re module)
- freeCodeCamp (YouTube): Python + Pandas full course
