"""Real agent layer: planner -> tools -> executor -> trace -> synthesis.

How it works (this is what makes it an AGENT, not just a dashboard):
1. PLANNER takes the user's GOAL (can be multi-part, e.g. "sales dropping
   why, predict next 3 months, what to do") and breaks it into ordered
   steps, choosing which TOOLS to run and why.
2. EXECUTOR runs each tool step by step on the data, recording a TRACE
   (tool, reason, status, summary, time taken) — shown in the UI as the
   agent's thinking steps. A failing tool is recorded and the agent
   continues with the next step instead of crashing.
3. MEMORY remembers context in the session (last goal, measure, filters,
   history), so follow-ups like "and predict it" reuse the same measure.
4. SYNTHESIS combines every tool's evidence-number summary into one answer.

Planner modes:
- Rule planner (default, FREE, no API key): keyword/intent rules below.
- Optional LLM planner: if env var LLM_API_KEY (or OPENAI_API_KEY) is set,
  an LLM is asked ONLY to choose tools from the registry (goal + column
  names are sent, never data rows). Its plan is validated against the
  registry; any error/invalid tool falls back to the rule planner.
  Env: LLM_API_KEY, LLM_MODEL (default gpt-4o-mini),
       LLM_BASE_URL (default https://api.openai.com/v1)
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field

import pandas as pd

from src.agent import (normalize_question, parse_question,
                       split_question_clauses)
from src.llm_qa import answer_question_smart, llm_settings
from src.analyzer import (category_data, format_number, insights, kpis,
                          pick_measure, pretty_label, profile, trend_data)
from src.data_quality import data_quality
from src.forecast import (forecast as trend_forecast,
                          is_forecast_question,
                          parse_forecast_horizon)
from src.ml_models import anomaly_detection, ml_forecast_comparison
from src.rca import kpi_drop_rca
from src.recommend import recommendations
from src.cleaning import validate_data
from src.customer_analytics import (anomaly_alerts, churn_risk,
                                    cohort_retention, email_crm_analysis,
                                    prioritized_insights, rfm_analysis)


@dataclass
class ToolResult:
    summary: str
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    chart: dict = field(default_factory=lambda: {"type": "none"})
    data: dict = field(default_factory=dict)


@dataclass
class PlanStep:
    tool: str
    reason: str
    params: dict = field(default_factory=dict)


@dataclass
class AgentMemory:
    """Session context the agent remembers between goals."""
    history: list = field(default_factory=list)      # [{goal, tools, answer}]
    last_measure: str | None = None
    last_filters: dict = field(default_factory=dict)

    def remember(self, goal: str, tools: list, answer: str):
        self.history.append({"goal": goal, "tools": tools, "answer": answer})


@dataclass
class AgentRun:
    goal: str
    planner: str                       # "rule" or "llm"
    plan: list                         # [PlanStep]
    trace: list                        # [{step, tool, reason, status, summary, ms}]
    results: dict                      # tool -> ToolResult
    final_answer: str
    final_bullets: list = field(default_factory=list)


# ---------------------------------------------------------------- tools
def _tool_profile(df, ctx):
    prof = profile(df)
    measure = pick_measure(df, prof)
    return ToolResult(
        summary=f"Data has {format_number(len(df))} rows, "
                f"{len(df.columns)} columns. Main measure: "
                f"{pretty_label(measure)}.",
        table=pd.DataFrame([{"column": c, "type": ("date" if c in prof.date_cols else
                                                    "numeric" if c in prof.numeric_cols
                                                    else "category"),
                             "missing": prof.missing[c]} for c in df.columns]),
        data={"measure": measure})


def _tool_data_quality(df, ctx):
    dq = data_quality(df)
    return ToolResult(summary=dq["summary"], table=dq["table"], data=dq)


def _tool_kpi(df, ctx):
    k = kpis(df)
    measure = k.get("measure")
    text = f"Records {format_number(k['rows'])}."
    if measure:
        text += (f" Total {pretty_label(measure)} "
                 f"{format_number(k[f'total_{measure}'])}, average "
                 f"{format_number(k[f'average_{measure}'])}.")
    if k.get("date_from"):
        text += f" Dates {k['date_from']} to {k['date_to']}."
    return ToolResult(summary=text,
                      table=pd.DataFrame([{"metric": key, "value": val}
                                          for key, val in k.items()]),
                      data=k)


def _tool_chart(df, ctx):
    cat = category_data(df, measure=ctx.get("measure"))
    trend = trend_data(df, measure=ctx.get("measure"))
    if not cat.empty:
        top = cat.iloc[0]
        return ToolResult(
            summary=f"Top {pretty_label(cat.columns[0])} is "
                    f"'{top[cat.columns[0]]}' with "
                    f"{format_number(top['value'])}. Category chart + "
                    "monthly trend prepared.",
            table=cat, chart={"type": "bar", "x": cat.columns[0], "y": "value",
                              "title": f"Top {cat.columns[0]}"},
            data={"trend": trend})
    return ToolResult(summary="No category column for a chart.", table=trend)


def _tool_insight(df, ctx):
    lines = insights(df)
    return ToolResult(summary=" ".join(lines),
                      table=pd.DataFrame({"insight": lines}))


def _tool_recommend(df, ctx):
    recs = recommendations(df)
    lines = [f"{r['title']}. Evidence: {r['evidence']} Steps: " +
             " ".join(f"{i+1}) {s}" for i, s in enumerate(r["steps"])) for r in recs]
    return ToolResult(summary=" ".join(lines),
                      table=pd.DataFrame([{"recommendation": r["title"],
                                           "evidence": r["evidence"]} for r in recs]),
                      data={"recommendations": recs})


def _tool_forecast(df, ctx, horizon=3, measure=None):
    fc = trend_forecast(df, horizon=horizon,
                        measure=measure or ctx.get("measure"))
    if not fc.get("ok") or fc.get("forecast") is None:
        return ToolResult(
            summary=fc.get("reason") or "Forecast is not possible on "
                    "this data.", data=fc)
    bt = fc.get("backtest") or {}
    _mape = bt.get("mape_pct")
    return ToolResult(
        summary=f"{pretty_label(fc.get('measure'))} predicted "
                f"{fc.get('period_word') or 'average'} "
                f"for {fc.get('period_label')}: "
                f"{format_number(fc.get('total_predicted'))} "
                f"(range {format_number(fc.get('total_lower'))}–"
                f"{format_number(fc.get('total_upper'))}), "
                f"monthly table below, " 
                f"with {fc.get('model') or fc.get('method') or 'trend model'} "
                "(single named model). Backtest MAPE "
                + (f"{_mape}%." if _mape is not None and _mape == _mape
                   else "not available.")
                + f" {fc.get('limits') or ''}",
        table=fc["forecast"],
        chart={"type": "line", "x": "month", "y": "predicted",
               "title": f"Forecast {fc['measure']}"}, data=fc)


def _tool_ml_forecast(df, ctx, horizon=3, measure=None):
    result = ml_forecast_comparison(df, horizon=horizon,
                                    measure=measure or ctx.get("measure"))
    if not result.get("ok") or result.get("forecast") is None:
        # Short history (6-8 months): fall back to trend forecast instead
        # of telling the user to use a forecast the agent did not run.
        fallback = _tool_forecast(df, ctx, horizon=horizon, measure=measure)
        if fallback.table is not None and not fallback.table.empty:
            return fallback
        return ToolResult(
            summary=result.get("reason") or "ML forecast is not "
                    "possible on this data.", data=result)
    return ToolResult(summary=result["summary"] + " " + result["limits"],
                      table=result["comparison"],
                      chart={"type": "line", "x": "month", "y": "predicted",
                             "title": f"ML forecast ({result['best_model']})"},
                      data=result)


def _tool_anomaly(df, ctx):
    result = anomaly_detection(df)
    if not result.get("ok"):
        return ToolResult(summary=result["reason"], data=result)
    return ToolResult(summary=result["summary"], table=result["table"], data=result)


def _tool_rca(df, ctx):
    rca = kpi_drop_rca(df)
    if not rca.get("ok"):
        return ToolResult(summary=rca["reason"], data=rca)
    top = rca["top_contributor"]
    table = rca["dimensions"][top["dimension"]] if top else pd.DataFrame()
    return ToolResult(
        summary=rca["summary"] + " Reasons: " + " ".join(rca["reasons"]) +
                " Steps: " + " ".join(rca["steps"]),
        table=table,
        chart={"type": "bar", "x": "segment", "y": "contribution_points",
               "title": f"Contribution to {rca['kpi']} change"} if top else {"type": "none"},
        data=rca)


def _tool_qa(df, ctx, question=""):
    ans = answer_question_smart(question, df)
    if ans.intent.measure:
        ctx["measure"] = ans.intent.measure
    if ans.intent.filters:
        ctx["filters"] = ans.intent.filters
    return ToolResult(summary=ans.text, table=ans.table, chart=ans.chart,
                      data={"intent": ans.intent})


def _tool_cleaning(df, ctx):
    result = validate_data(df)
    return ToolResult(summary=result["summary"], table=result["table"], data=result)

def _tool_rfm(df, ctx):
    result = rfm_analysis(df)
    if not result.get("ok"):
        return ToolResult(summary=result["reason"], data=result)
    return ToolResult(summary=result["summary"], table=result["segments"],
                      chart={"type": "bar", "x": "segment", "y": "monetary",
                             "title": "RFM segment value"}, data=result)

def _tool_cohort(df, ctx):
    result = cohort_retention(df)
    return ToolResult(summary=result.get("summary") or result["reason"],
                      table=result.get("table", pd.DataFrame()), data=result)

def _tool_churn(df, ctx):
    result = churn_risk(df)
    return ToolResult(summary=result.get("summary") or result["reason"],
                      table=result.get("table", pd.DataFrame()), data=result)

def _tool_alerts(df, ctx):
    result = anomaly_alerts(df)
    return ToolResult(summary=result.get("summary") or result["reason"],
                      table=result.get("table", pd.DataFrame()), data=result)

def _tool_email_crm(df, ctx):
    result = email_crm_analysis(df)
    if not result.get("ok"):
        return ToolResult(summary=result["reason"], data=result)
    table = next(iter(result["breakdowns"].values()), pd.DataFrame(
        [{"metric": k, "value": v} for k, v in result["kpis"].items()]))
    return ToolResult(summary=result["summary"], table=table, data=result)

def _tool_domain(df, ctx):
    from src.domain_analytics import domain_analysis
    result = domain_analysis(df)
    if not result.get("ok"):
        return ToolResult(summary=result.get("reason", "No domain detected."),
                          table=pd.DataFrame(), data=result)
    return ToolResult(summary=result["summary"] + " " + result.get("limits", ""),
                      table=result.get("table", pd.DataFrame()),
                      data=result)


def _tool_priority(df, ctx):
    result = prioritized_insights(df)
    return ToolResult(summary=result["summary"], table=result["table"], data=result)


TOOLS = {
    "profile": (_tool_profile, "Understand columns: numeric/category/date + main measure"),
    "data_quality": (_tool_data_quality, "Missing/duplicates/outliers score before trusting data"),
    "kpi": (_tool_kpi, "Total/average/max KPIs"),
    "chart": (_tool_chart, "Category + trend chart data"),
    "insight": (_tool_insight, "Plain-language auto insights"),
    "recommend": (_tool_recommend, "Evidence-based actions with steps"),
    "forecast": (_tool_forecast, "Single winner-model forecast with interval + seasonal-naive benchmark"),
    "ml_forecast": (_tool_ml_forecast, "Model leaderboard; winner is the single forecast"),
    "anomaly": (_tool_anomaly, "IsolationForest unusual rows"),
    "rca": (_tool_rca, "KPI drop root-cause by segment"),
    "cleaning": (_tool_cleaning, "Validate missing/duplicates/outliers/types before cleaning choices"),
    "rfm": (_tool_rfm, "Customer RFM segments if customer+date exist"),
    "cohort": (_tool_cohort, "Monthly cohort retention if customer+date exist"),
    "churn": (_tool_churn, "Transparent churn-risk score + save actions"),
    "alerts": (_tool_alerts, "Monthly spike/drop anomaly alerts"),
    "email_crm": (_tool_email_crm, "Email campaign / CRM funnel KPIs if detected"),
    "priority": (_tool_priority, "Auto-insights ranked P1/P2/P3 by impact"),
    "domain": (_tool_domain, "Domain KPIs: stocks/epidemic/finance/weather/IoT/text/survey/geo if detected"),
    "qa": (_tool_qa, "Direct question answering (person/filter/top-N/total)"),
}


# ---------------------------------------------------------------- planner
def _horizon(goal: str) -> int:
    """Goal horizon in months, capped at 12 ("next year" -> 12)."""
    return parse_forecast_horizon(normalize_question(goal))


def rule_plan(goal: str, df: pd.DataFrame) -> list[PlanStep]:
    """Free rule-based planner: goal -> ordered tool steps with reasons.

    Hindi/Hinglish goals are normalized first, so "sales gir raha hai,
    agle 3 mahine ka prediction batao, kya karna chahiye" plans the
    same tools as its English equivalent.
    """
    g = normalize_question(goal)
    steps: list[PlanStep] = [PlanStep("profile", "First understand the data structure")]
    added = {"profile"}

    def add(tool, reason, **params):
        if tool not in added:
            steps.append(PlanStep(tool, reason, params))
            added.add(tool)

    wants_rca = any(w in g for w in ["rca", "root cause", "accuracy drop", "kpi drop",
                                     "kyun gira", "gir gaya"])
    wants_drop = any(w in g for w in ["dropping", "drop", "dropped", "decline",
                                      "falling", "down why"])
    wants_forecast = is_forecast_question(g)
    wants_action = any(w in g for w in ["what to do", "what should", "recommend",
                                        "steps", "improve", "action", "kya kar"])
    wants_anomaly = any(w in g for w in ["anomaly", "anomalies", "outlier", "unusual",
                                         "fraud", "suspicious"])
    wants_quality = any(w in g for w in ["quality", "missing", "duplicate", "clean",
                                         "trust", "reliable"])
    wants_report = any(w in g for w in ["report", "dashboard", "overview", "summary",
                                        "analyze", "analyse", "full analysis"])
    wants_chart = any(w in g for w in ["chart", "graph", "plot", "visual"])
    wants_cleaning = any(w in g for w in ["clean", "missing", "duplicate",
                                          "validation", "validate", "outlier fix"])
    wants_rfm = any(w in g for w in ["rfm", "segment customer", "customer segment",
                                     "best customer", "loyal customer"])
    wants_cohort = any(w in g for w in ["cohort", "retention"])
    wants_churn = any(w in g for w in ["churn", "win back", "win-back",
                                       "leaving customer", "at risk customer"])
    wants_email = any(w in g for w in ["email", "campaign", "crm", "open rate",
                                       "click rate", "bounce", "lead funnel"])
    wants_priority = any(w in g for w in ["priority", "prioritise", "prioritize",
                                          "most important", "top insight"])
    wants_domain = any(w in g for w in [
        "stock", "share price", "volatility", "drawdown", "covid",
        "cases", "epidemic", "savings", "spending", "income", "weather",
        "temperature", "aqi", "device", "sensor", "review", "sentiment",
        "survey", "satisfaction", "nps", "location", "geo", "map"])
    wants_ml = any(w in g for w in ["ml", "machine learning", "model", "neural",
                                    "deep learning", "random forest", "gradient"])

    if wants_domain or wants_report:
        add("domain", "Domain-specific KPIs for this dataset type")
    if wants_report:
        add("data_quality", "Check data can be trusted before reporting")
        add("kpi", "Headline numbers for the report")
        add("chart", "Visual breakdown by category and time")
        add("insight", "Plain-language findings")
        add("priority", "Rank findings P1/P2/P3 for action")
    if wants_cleaning:
        add("cleaning", "Goal asks for cleaning/validation report")
    if wants_rfm:
        add("rfm", "Goal asks for customer segments/RFM")
    if wants_cohort:
        add("cohort", "Goal asks for cohort retention")
    if wants_churn:
        add("churn", "Goal asks for churn/win-back risk")
    if wants_email:
        add("email_crm", "Goal asks for email/CRM funnel")
    if wants_priority:
        add("priority", "Goal asks what matters most first")
    if wants_quality:
        add("data_quality", "Goal asks about data quality/trust")
    if wants_rca or (wants_drop and kpi_drop_rca(df).get("ok")):
        add("rca", "Percent KPI dropped: find which segment caused it")
    if wants_drop:
        add("insight", "Check trend direction and size of the drop")
        add("chart", "See which category is weakest/strongest")
        add("recommend", "Drop needs evidence-based recovery steps")
    if wants_anomaly:
        add("anomaly", "Goal asks for unusual/outlier rows")
    # Multi-part goal: a direct-question clause beside a forecast/
    # churn/action clause must still be answered ("which region has
    # highest sales and why, and predict next 3 months" used to plan
    # ONLY the forecast and silently drop the region part).
    _clauses = split_question_clauses(goal)
    if len(_clauses) > 1:
        _direct = [c for c in _clauses if not any(
            w in c for w in ("predict", "forecast", "churn", "win back"))]
        if _direct and not wants_report and not wants_drop and any(
                any(w in c for w in ("which", "top", "how many",
                                     "how much", "total", " by "))
                for c in _direct):
            add("qa", "Answer the direct-question part of the goal",
                question=" and ".join(_direct))
    if wants_forecast or wants_ml:
        add("ml_forecast", "Compare ML/neural-net vs baseline on backtest, winner predicts",
            horizon=_horizon(goal),
            measure=parse_question(goal, df).measure)
    if wants_action and "recommend" not in added:
        add("recommend", "Goal asks what to do: evidence-based steps")
    if wants_chart and "chart" not in added:
        add("chart", "Goal asks for a chart")
    if len(steps) == 1:
        # Plain question (person total, top-N, by-region...) -> QA tool,
        # plus insight so the answer has context.
        add("qa", "Direct question: parse person/filter/time and calculate",
            question=goal)
    return steps


def parse_llm_plan(text: str) -> list[PlanStep] | None:
    """Validate an LLM's JSON plan against the tool registry."""
    try:
        raw = json.loads(text)
        items = raw["steps"] if isinstance(raw, dict) else raw
        steps = []
        for item in items:
            tool = item["tool"] if isinstance(item, dict) else str(item)
            if tool not in TOOLS:
                return None  # unknown tool -> reject whole plan, use rules
            reason = item.get("reason", "LLM chose this tool") if isinstance(item, dict) \
                else "LLM chose this tool"
            steps.append(PlanStep(tool, str(reason)[:200]))
        return steps or None
    except (ValueError, KeyError, TypeError):
        return None


def llm_plan(goal: str, df: pd.DataFrame) -> list[PlanStep] | None:
    """Optional LLM planner. Only goal + column names leave the machine."""
    settings = llm_settings()
    if not settings:
        return None
    api_key, model, base = (settings["api_key"], settings["model"],
                            settings["base_url"])
    tool_list = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    prompt = (f"You are a data-analyst agent planner. Goal: {goal}\n"
              f"Data columns: {list(df.columns)}\nTools:\n{tool_list}\n"
              'Reply ONLY JSON: {"steps":[{"tool":"profile","reason":"..."},...]} '
              "Start with profile. Max 6 steps. Use only listed tools.")
    body = json.dumps({"model": model, "temperature": 0,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    request = urllib.request.Request(
        f"{base}/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read())
        return parse_llm_plan(payload["choices"][0]["message"]["content"])
    except Exception:
        return None  # any LLM failure -> free rule planner


# ---------------------------------------------------------------- executor
def run_agent(goal: str, df: pd.DataFrame,
              memory: AgentMemory | None = None) -> AgentRun:
    """Plan, execute tools step by step, remember context, synthesize."""
    memory = memory or AgentMemory()
    plan = llm_plan(goal, df)
    planner_name = "llm"
    if plan is None:
        plan, planner_name = rule_plan(goal, df), "rule (free, no API key)"
    # Forecast horizon from goal even for LLM plans
    for step in plan:
        if step.tool in ("forecast", "ml_forecast"):
            step.params.setdefault("horizon", _horizon(goal))
            step.params.setdefault("measure",
                                   parse_question(goal, df).measure)
        if step.tool == "qa" and "question" not in step.params:
            step.params["question"] = goal

    ctx: dict = {}
    if memory.last_measure:
        ctx["measure"] = memory.last_measure
    results: dict[str, ToolResult] = {}
    trace = []
    for i, step in enumerate(plan, 1):
        started = time.perf_counter()
        try:
            func, _ = TOOLS[step.tool]
            result = func(df, ctx, **step.params)
            status = "done"
        except Exception as exc:  # agent continues, trace shows failure honestly
            result = ToolResult(summary=f"Tool failed: {type(exc).__name__}: {exc}")
            status = "failed"
        ms = round((time.perf_counter() - started) * 1000)
        results[step.tool] = result
        trace.append({"step": i, "tool": step.tool, "reason": step.reason,
                      "status": status, "summary": result.summary, "ms": ms})
        if step.tool == "profile" and result.data.get("measure") and not ctx.get("measure"):
            ctx["measure"] = result.data["measure"]

    parts = []
    for entry in trace:
        if entry["tool"] == "profile" and len(trace) > 1:
            continue  # profile is setup; user wants the answer, not column lists
        parts.append(entry["summary"])
    final = " ".join(parts)
    final_bullets = parts
    if memory.history:
        final += (f" (Agent memory: {len(memory.history)} previous goal(s) in this "
                  f"session; measure context = {ctx.get('measure')}.)")
    memory.last_measure = ctx.get("measure") or memory.last_measure
    memory.last_filters = ctx.get("filters", memory.last_filters)
    memory.remember(goal, [s.tool for s in plan], final)
    return AgentRun(goal=goal, planner=planner_name, plan=plan, trace=trace,
                    results=results, final_answer=final,
                    final_bullets=final_bullets)
