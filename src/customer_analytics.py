"""Industry analytics layer: RFM, cohort retention, churn risk, alerts,
email/CRM funnels and prioritised auto-insights.

Generic by design: every function detects what the uploaded file
actually supports (customer + date, email/campaign columns, CRM
stage/status...) and returns an honest ``ok: False`` reason instead of
inventing a segment. Numbers always come from Pandas on the uploaded
rows; churn risk is a transparent rule score, not a black-box claim.
Email addresses are masked in every output table.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.analyzer import (currency_symbol, format_number, pick_measure,
                          pretty_label,
                          primary_category, profile)

_ENTITY_HINTS = ["customer", "client", "buyer", "member", "account",
                 "user", "subscriber", "contact", "lead", "patient",
                 "student", "employee", "email"]
_MONEY_HINTS = ["sales", "revenue", "amount", "value", "spend", "total",
                "price", "fees", "fee", "deal", "mrr", "arr"]


def _norm(col) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()


def mask_email(value) -> str:
    text = str(value)
    if "@" not in text:
        return text
    name, domain = text.split("@", 1)
    return (name[:2] + "***@" + domain) if len(name) > 2 else "***@" + domain


def detect_entity(df: pd.DataFrame) -> str | None:
    """Customer-like entity column with repeat behaviour, or None."""
    prof = profile(df)
    candidates = []
    for col in df.columns:
        name = _norm(col)
        if col in prof.date_cols or col in prof.numeric_cols:
            continue
        score = next((len(_ENTITY_HINTS) - i for i, h in
                      enumerate(_ENTITY_HINTS) if h in name), 0)
        if not score:
            continue
        # A salesperson/owner column is staff, not the customer.
        if any(w in name for w in ("salesperson", "sales person", "owner",
                                   "rep", "agent", "manager")):
            continue
        uniq = df[col].nunique(dropna=True)
        if uniq < 3 or uniq > max(len(df) * 0.98, 3) and len(df) > 20:
            # Still allow high-cardinality email/customer ids when repeats
            # exist at all; pure-unique columns carry no retention signal.
            if uniq >= len(df):
                continue
        candidates.append((score, -uniq, col))
    if not candidates:
        return None
    return sorted(candidates, reverse=True)[0][2]


def _date_col(df):
    prof = profile(df)
    return prof.date_cols[0] if prof.date_cols else None


def _money_col(df):
    prof = profile(df)
    for hint in _MONEY_HINTS:
        for col in prof.numeric_cols:
            if hint in _norm(col) and "discount" not in _norm(col):
                return col
    return pick_measure(df, prof)


def _quintile(series: pd.Series, higher_better=True) -> pd.Series:
    """1-5 score from rank percentile; robust to ties/small n."""
    if len(series) == 1:
        return pd.Series([3], index=series.index)
    pct = series.rank(pct=True, method="average")
    if not higher_better:
        pct = 1 - pct + 1 / len(series)
    return np.clip(np.ceil(pct * 5), 1, 5).astype(int)


def _segment(r, f, m) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r <= 2 and f <= 2:
        return "Lost / Hibernating"
    if m >= 4:
        return "Big Spenders"
    return "Needs Attention"


_SEGMENT_ACTION = {
    "Champions": "Protect + reward: early access, referral ask, VIP support.",
    "Loyal": "Upsell/cross-sell relevant add-ons; keep cadence steady.",
    "New / Promising": "Onboard fast: second purchase/use within 30 days.",
    "At Risk": "Win-back now: personal outreach + reason-to-return offer.",
    "Lost / Hibernating": "Low-cost reactivation only; suppress if no response.",
    "Big Spenders": "High value, low frequency: account review + bundle offer.",
    "Needs Attention": "Nurture with useful content; watch next 30-60 days.",
}


def rfm_analysis(df: pd.DataFrame, entity: str | None = None) -> dict:
    entity = entity or detect_entity(df)
    date = _date_col(df)
    money = _money_col(df)
    if not entity or not date:
        return {"ok": False, "reason":
                "RFM/cohort needs a customer-like column (customer, "
                "client, user, account, email...) AND a date column. "
                f"Found entity={entity or 'none'}, date={date or 'none'}."}
    work = df[[entity, date] + ([money] if money else [])].copy()
    work[date] = pd.to_datetime(work[date], errors="coerce")
    work = work.dropna(subset=[entity, date])
    if work[entity].nunique() < 3:
        return {"ok": False, "reason":
                "RFM needs at least 3 distinct customers with dates."}
    snapshot = work[date].max() + pd.Timedelta(days=1)
    grouped = work.groupby(entity).agg(
        last_date=(date, "max"), first_date=(date, "min"),
        frequency=(date, "nunique"), records=(date, "size"),
        **({"monetary": (money, "sum")} if money else {}))
    if not money:
        grouped["monetary"] = grouped["records"].astype(float)
    grouped["recency_days"] = (snapshot - grouped["last_date"]).dt.days
    grouped["r_score"] = _quintile(grouped["recency_days"], higher_better=False)
    grouped["f_score"] = _quintile(grouped["frequency"])
    grouped["m_score"] = _quintile(grouped["monetary"])
    grouped["rfm_score"] = (grouped["r_score"] + grouped["f_score"]
                            + grouped["m_score"])
    grouped["segment"] = [_segment(r, f, m) for r, f, m in zip(
        grouped["r_score"], grouped["f_score"], grouped["m_score"])]
    grouped["recommended_action"] = grouped["segment"].map(_SEGMENT_ACTION)
    table = grouped.reset_index().rename(columns={entity: "customer"})
    if "email" in _norm(entity) or table["customer"].astype(str).str.contains("@").any():
        table["customer"] = table["customer"].map(mask_email)
    table = table.sort_values(["rfm_score", "monetary"], ascending=False)
    total_money = float(table["monetary"].sum()) or 1.0
    segments = (table.groupby("segment")
                .agg(customers=("customer", "size"),
                     monetary=("monetary", "sum"),
                     avg_recency_days=("recency_days", "mean"),
                     avg_frequency=("frequency", "mean"))
                .reset_index())
    segments["customer_share_pct"] = (segments["customers"]
                                      / len(table) * 100).round(1)
    segments["monetary_share_pct"] = (segments["monetary"]
                                      / total_money * 100).round(1)
    segments["recommended_action"] = segments["segment"].map(_SEGMENT_ACTION)
    segments = segments.sort_values("monetary", ascending=False)
    top = segments.iloc[0]
    at_risk = segments[segments["segment"].isin(
        ["At Risk", "Lost / Hibernating"])]
    summary = (
        f"RFM on {format_number(len(table))} {pretty_label(entity)} values "
        f"(snapshot {snapshot.date()}, the day after the latest record): biggest value segment is "
        f"{top['segment']} — {format_number(top['customers'])} customers, "
        f"{top['monetary_share_pct']:.1f}% of {pretty_label(money) if money else 'records'}. "
        + (f"At-risk/lost customers hold "
           f"{at_risk['monetary_share_pct'].sum():.1f}% of value — "
           "win-back should start there." if len(at_risk) else
           "No at-risk/lost segment detected."))
    return {"ok": True, "entity": entity, "date": date, "money": money,
            "snapshot": str(snapshot.date()), "table": table,
            "segments": segments, "summary": summary,
            "limits": "RFM scores are relative quintiles inside THIS file, "
                      "not an external benchmark."}


def cohort_retention(df: pd.DataFrame, entity: str | None = None,
                     max_periods: int = 12) -> dict:
    entity = entity or detect_entity(df)
    date = _date_col(df)
    if not entity or not date:
        return {"ok": False, "reason":
                "Cohort retention needs a customer-like column + date column."}
    work = df[[entity, date]].copy()
    work[date] = pd.to_datetime(work[date], errors="coerce")
    work = work.dropna(subset=[entity, date])
    if work.empty:
        return {"ok": False, "reason": "No dated customer rows for cohorts."}
    work["month"] = work[date].dt.to_period("M")
    first = work.groupby(entity)["month"].min().rename("cohort")
    work = work.join(first, on=entity)
    work["period"] = [(m - c).n for m, c in zip(work["month"], work["cohort"])]
    work = work[work["period"] <= max_periods]
    sizes = first.value_counts().sort_index()
    active = (work.groupby(["cohort", "period"])[entity].nunique()
              .unstack(fill_value=0))
    for p in range(max_periods + 1):
        if p not in active.columns:
            active[p] = 0
    active = active[sorted(active.columns)]
    # Periods beyond the data window are unknown, not 0% retention.
    last_month = work["month"].max()
    retention = active.div(sizes, axis=0) * 100
    for cohort in retention.index:
        observable = (last_month - cohort).n
        retention.loc[cohort, retention.columns > observable] = np.nan
    table = retention.round(1).reset_index()
    table.columns = ["cohort"] + [f"month_{c}" for c in table.columns[1:]]
    table["cohort"] = table["cohort"].astype(str)
    table.insert(1, "customers", [int(sizes[c]) for c in retention.index])
    m1 = retention[1].dropna() if 1 in retention else pd.Series(dtype=float)
    summary = (f"{len(sizes)} monthly cohorts, "
               f"{format_number(int(sizes.sum()))} customers. "
               + (f"Average month-1 retention {m1.mean():.1f}% "
                  f"(best {m1.max():.1f}%, worst {m1.min():.1f}%)."
                  if len(m1) else
                  "Not enough history for month-1 retention yet."))
    return {"ok": True, "entity": entity, "table": table,
            "summary": summary,
            "limits": "Blank cells = cohort too new to observe that month, "
                      "not 0% retention."}


def churn_risk(df: pd.DataFrame, entity: str | None = None,
               top_n: int = 50) -> dict:
    """Transparent rule score: recency vs own gap + frequency + value trend."""
    rfm = rfm_analysis(df, entity=entity)
    if not rfm.get("ok"):
        return {"ok": False, "reason": rfm["reason"]}
    ent, date, money = rfm["entity"], rfm["date"], rfm["money"]
    work = df[[ent, date] + ([money] if money else [])].copy()
    work[date] = pd.to_datetime(work[date], errors="coerce")
    work = work.dropna(subset=[ent, date]).sort_values(date)
    snapshot = work[date].max() + pd.Timedelta(days=1)
    rows = []
    for cust, grp in work.groupby(ent):
        dates = grp[date].drop_duplicates().sort_values()
        gaps = dates.diff().dt.days.dropna()
        median_gap_observed = float(gaps.median()) if len(gaps) else None
        median_gap = median_gap_observed if median_gap_observed else 90.0
        recency = int((snapshot - dates.max()).days)
        ratio = recency / max(median_gap, 7)
        freq = len(dates)
        value = float(grp[money].sum()) if money else float(len(grp))
        # Value trend: second half of history vs first half.
        trend_pct = 0.0
        if money and len(grp) >= 4:
            mid = grp[date].median()
            early = float(grp.loc[grp[date] <= mid, money].sum())
            late = float(grp.loc[grp[date] > mid, money].sum())
            trend_pct = (late - early) / abs(early) * 100 if early else 0.0
        score = 0.0
        score += min(ratio, 4) / 4 * 55          # silence vs own rhythm
        score += 20 if freq == 1 else 10 if freq == 2 else 0
        score += 15 if trend_pct <= -30 else 7 if trend_pct < 0 else 0
        score += 10 if recency > 180 else 5 if recency > 90 else 0
        score = round(min(score, 100), 1)
        band = "High" if score >= 65 else "Medium" if score >= 40 else "Low"
        reasons = []
        if ratio >= 2:
            reasons.append(
                f"silent {recency}d = {ratio:.1f}x "
                + ("own median gap" if median_gap_observed
                   else "assumed 90d gap (only one visit, no median)"))
        if freq == 1:
            reasons.append("only one purchase/visit")
        if trend_pct <= -30:
            reasons.append(f"value down {abs(trend_pct):.0f}% in later half")
        if not reasons:
            reasons.append("recent and repeat activity")
        rows.append({"customer": mask_email(cust), "churn_risk_score": score,
                     "risk_band": band, "recency_days": recency,
                     "median_gap_days": (round(median_gap_observed)
                                         if median_gap_observed else None),
                     "median_gap_basis": (
                         "observed median gap"
                         if median_gap_observed else
                         "assumed 90d (one visit, no median)"),
                     "distinct_active_days": freq,
                     "frequency": freq, "monetary": round(value, 2),
                     "value_trend_pct": round(trend_pct, 1),
                     "reason": "; ".join(reasons),
                     "recommended_action":
                         "Personal win-back + save offer this week."
                         if band == "High" else
                         "Check-in / useful nudge; watch 30 days."
                         if band == "Medium" else "No action; keep cadence."})
    table = pd.DataFrame(rows).sort_values(
        ["churn_risk_score", "monetary"], ascending=False)
    high = table[table["risk_band"] == "High"]
    total_value = float(table["monetary"].sum()) or 1.0
    summary = (
        f"Churn-risk score (transparent rules, not a trained model): "
        f"{format_number(len(high))} of {format_number(len(table))} customers "
        f"are High risk, holding {high['monetary'].sum() / total_value * 100:.1f}% "
        f"of {pretty_label(money) if money else 'record'} value. "
        "Start save actions from the top of the list.")
    return {"ok": True, "entity": ent, "table": table.head(top_n),
            "all_customers": table, "summary": summary,
            "high_risk": int(len(high)),
            "high_risk_value_share_pct":
                round(float(high["monetary"].sum() / total_value * 100), 1),
            "limits": "Rule score from recency/frequency/value trend in this "
                      "file only; validate against real churn labels if available."}


def _alert_action(measure: str, direction: str) -> str:
    """Action wording that fits the measure's domain, not just sales."""
    name = _norm(measure)
    if any(h in name for h in ("cases", "deaths", "infections",
                               "positivity", "patients")):
        return ("Check testing/reporting changes and region mix before "
                "treating this as a real surge." if direction == "spike"
                else "Check testing volume and reporting delays — a "
                     "fall can be missing reports, not fewer cases.")
    if any(h in name for h in ("sales", "revenue", "orders", "profit",
                               "amount")):
        return ("Verify data/campaign cause before celebrating; "
                "check stock/capacity." if direction == "spike" else
                "Investigate same week: segment, channel, data gap, "
                "pricing/availability.")
    return ("Verify the source data and what changed that month "
            "before acting on this spike." if direction == "spike" else
            "Investigate same week: segment/place mix, data gap, or a "
            "real drop in the underlying activity.")


def anomaly_alerts(df: pd.DataFrame, measure: str | None = None) -> dict:
    """Time-series spike/drop alerts a manager can act on (not just rows).

    Cumulative measures (total_cases, balance) are REFUSED: a running
    total only grows, so every growth month looks like a 'spike' vs a
    trailing median — that alert is meaningless. Alert on the daily/
    monthly flow instead (new_cases), which is also the default
    measure picked here (never a cumulative 'total_*' column).
    """
    prof = profile(df)
    date = _date_col(df)
    measure = measure or pick_measure(df, prof)
    if not date or not measure:
        return {"ok": False, "reason":
                "Anomaly alerts need a date column + numeric measure."}
    from src.analyzer import (is_cohort_date, measure_kind,
                              monthly_measure_series)
    if measure_kind(df, measure) == "cumulative":
        flow = next((c for c in prof.numeric_cols
                     if measure_kind(df, c) == "flow"
                     and any(h in _norm(c) for h in
                             ("new", "daily", "cases", "deaths",
                              "infections"))), None) or pick_measure(df, prof)
        hint = (f" Alert on the flow measure "
                f"'{pretty_label(flow)}' instead — spikes/drops in new "
                f"events are the actionable signal."
                if flow and flow != measure else
                " Alert on a flow measure (new events per period) "
                "instead.")
        return {"ok": False, "measure": measure,
                "suggested_measure": flow if flow != measure else None,
                "reason":
                f"'{pretty_label(measure)}' is cumulative (a running "
                "total): it only grows, so spike/drop alerts vs a "
                "trailing median would fire on normal growth and mean "
                "nothing." + hint}
    if is_cohort_date(date):
        return {"ok": False, "reason":
                "Cohort date (open/joining) — monthly anomaly alerts "
                "need an event date."}
    monthly = monthly_measure_series(df, measure, freq="ME")
    monthly.index = pd.DatetimeIndex(monthly.index)
    if len(monthly) < 6:
        return {"ok": False, "reason":
                "Anomaly alerts need at least 6 months of history."}
    values = monthly.astype(float)
    # Partial first/last months (data starts/ends mid-month) are not
    # comparable with full months: exclude them from alerts/latest.
    _dates = pd.to_datetime(df[date], errors="coerce").dropna()
    partial_months = []
    if not _dates.empty:
        for _ts in (values.index[0], values.index[-1]):
            _period = pd.Period(_ts, freq="M")
            _in = _dates[pd.PeriodIndex(_dates, freq="M") == _period]
            _coverage = _in.dt.normalize().nunique() / _period.days_in_month
            # Only daily-ish data can prove partial coverage; sparse
            # monthly/order data is not judged by calendar days.
            if _coverage < 0.95 and _dates.dt.normalize().nunique() > 60:
                partial_months.append(str(_period))
    if partial_months:
        values = values[[str(pd.Period(ts, freq="M")) not in partial_months
                         for ts in values.index]]
    if len(values) < 6:
        return {"ok": False, "reason": "Anomaly alerts need at least 6 full months of history."}
    rolling_median = values.rolling(6, min_periods=3).median().shift(1)
    deviation = (values - rolling_median) / rolling_median.replace(0, np.nan) * 100
    # Raw monthly flags, then: collapse consecutive same-direction
    # months into ONE episode (a normal epidemic wave is one event,
    # not 4 separate P1s), and weight severity/priority by recency —
    # a historical wave peak must not outrank the latest actionable
    # month. Table is sorted latest-actionable first.
    raw = []
    last_pos = len(values) - 1
    for pos, (month, actual, expected, dev) in enumerate(zip(
            values.index, values, rolling_median, deviation)):
        if pd.isna(dev) or abs(dev) < 35:
            continue
        raw.append({"pos": pos, "month": month.strftime("%Y-%m"),
                    "actual": round(float(actual), 2),
                    "expected_median": round(float(expected), 2),
                    "deviation_pct": round(float(dev), 1),
                    "type": "spike" if dev > 0 else "drop"})
    episodes = []
    for item in raw:
        if episodes and episodes[-1][-1]["type"] == item["type"] \
                and item["pos"] == episodes[-1][-1]["pos"] + 1:
            episodes[-1].append(item)
        else:
            episodes.append([item])
    alerts = []
    for episode in episodes:
        peak = max(episode, key=lambda a: abs(a["deviation_pct"]))
        age = last_pos - episode[-1]["pos"]  # months since episode end
        dev = peak["deviation_pct"]
        # Severity: magnitude, downgraded with age. P1 is reserved
        # for recent large moves; old waves are context (P3).
        if abs(dev) >= 60 and age <= 3:
            severity = "P1"
        elif age >= 7:
            severity = "P3"
        elif abs(dev) >= 60 or age <= 1:
            severity = "P2"
        else:
            severity = "P3" if age >= 4 else "P2"
        # Priority score: capped magnitude x recency decay, so a
        # +428% wave a year ago — or a wave peak 2 months ago —
        # cannot beat the latest month's actionable move.
        score = round(min(abs(dev), 100) * (0.75 ** age), 1)
        action = _alert_action(measure, peak["type"])
        if age >= 7:
            action = ("Historical episode — context for the pattern, "
                      "not today's action. " + action)
        alerts.append({
            "month": peak["month"],
            "episode": (episode[0]["month"] if len(episode) == 1 else
                        f"{episode[0]['month']} to {episode[-1]['month']}"),
            "months_in_episode": len(episode),
            "measure": pretty_label(measure),
            "actual": peak["actual"],
            "expected_median": peak["expected_median"],
            "deviation_pct": dev, "type": peak["type"],
            "severity": severity, "age_months": int(age),
            "priority_score": score, "action": action})
    alerts.sort(key=lambda a: -a["priority_score"])
    table = pd.DataFrame(alerts)
    # Latest-month early warning even below the 35% alert line.
    latest_dev = float(deviation.dropna().iloc[-1]) if deviation.notna().any() else 0.0
    _partial_note = (f" Partial month(s) {', '.join(partial_months)} excluded "
                     "from alerts." if partial_months else "")
    _top_text = ""
    if alerts:
        _top_text = " Most actionable first: " + ", ".join(
            f"{a['month']} {a['deviation_pct']:+.1f}% ({a['severity']}"
            + (f", {a['age_months']} months ago" if a["age_months"] else
               ", latest month") + ")"
            for a in alerts[:3]) + "."
    summary = (f"{len(alerts)} {pretty_label(measure)} alert episode(s) "
               f"covering {len(raw)} month(s) (>=35% vs trailing "
               f"6-month median; consecutive wave months count as one "
               f"episode, historical episodes are lower priority). "
               f"Latest full month ({values.index[-1].strftime('%Y-%m')}) deviation {latest_dev:+.1f}% vs trailing 6-month median."
               f"{_top_text}{_partial_note}"
               if alerts else
               f"No monthly {pretty_label(measure)} alert >=35% vs trailing "
               f"median. Latest full-month deviation {latest_dev:+.1f}%."
               f"{_partial_note}")
    return {"ok": True, "measure": measure, "table": table,
            "summary": summary, "latest_deviation_pct": round(latest_dev, 1),
            "partial_months_excluded": partial_months,
            "alert_months": len(raw),
            "limits": "Median-deviation alerts flag where to look; they do "
                      "not prove the cause. Partial first/last months are "
                      "excluded because they are not comparable with full "
                      "months. Severity/priority decay with age: P1 is "
                      "only for recent large moves."}


def _find(df, hints, numeric=None):
    prof = profile(df)
    pool = prof.numeric_cols if numeric else list(df.columns)
    for hint in hints:
        for col in pool:
            if hint in _norm(col):
                return col
    return None


def _rate(numer, denom):
    return round(float(numer) / float(denom) * 100, 2) if denom else None


def email_crm_analysis(df: pd.DataFrame) -> dict:
    """Generic email-marketing + CRM funnel detection and KPIs."""
    prof = profile(df)
    email_col = _find(df, ["email"])
    campaign = _find(df, ["campaign", "subject", "newsletter", "journey"])
    channel = _find(df, ["channel", "source", "medium", "utm"])
    status = _find(df, ["status", "stage", "pipeline", "lifecycle"])
    sent = _find(df, ["sent", "delivered", "recipients"], numeric=True)
    opened = _find(df, ["open"], numeric=True)
    clicked = _find(df, ["click"], numeric=True)
    converted = _find(df, ["convert", "conversion", "purchase", "signup",
                           "sign up", "won"], numeric=True)
    bounced = _find(df, ["bounce"], numeric=True)
    unsub = _find(df, ["unsub"], numeric=True)
    deal_value = _find(df, ["deal value", "deal amount", "pipeline value",
                            "opportunity amount", "amount", "value"],
                       numeric=True)
    is_email = bool(campaign or (email_col and (opened or clicked or sent))
                    or (opened and clicked))
    is_crm = bool(status and (email_col or _find(df, ["lead", "contact",
                                                      "account", "deal",
                                                      "opportunity"])))
    if not is_email and not is_crm:
        return {"ok": False, "reason":
                "No email/CRM structure detected (campaign/open/click or "
                "lead/stage/status columns). Generic dashboard still applies."}
    kpis: dict = {"records": len(df)}
    if email_col:
        kpis["unique_emails"] = int(df[email_col].nunique(dropna=True))
    totals = {}
    for label, col in (("sent", sent), ("opened", opened),
                       ("clicked", clicked), ("converted", converted),
                       ("bounced", bounced), ("unsubscribed", unsub)):
        if col:
            totals[label] = float(pd.to_numeric(df[col], errors="coerce")
                                  .fillna(0).sum())
            kpis[f"total_{label}"] = totals[label]
    base = totals.get("sent") or len(df)
    if "opened" in totals:
        kpis["open_rate_pct"] = _rate(totals["opened"], base)
    if "clicked" in totals:
        kpis["click_rate_pct"] = _rate(totals["clicked"], base)
        if totals.get("opened"):
            kpis["click_to_open_pct"] = _rate(totals["clicked"],
                                              totals["opened"])
    if "converted" in totals:
        kpis["conversion_rate_pct"] = _rate(totals["converted"], base)
    if "bounced" in totals:
        kpis["bounce_rate_pct"] = _rate(totals["bounced"], base)
    if "unsubscribed" in totals:
        kpis["unsubscribe_rate_pct"] = _rate(totals["unsubscribed"], base)
    breakdowns = {}
    for label, col in (("campaign", campaign), ("channel", channel),
                       ("status", status)):
        if not col or not (2 <= df[col].nunique(dropna=True) <= 50):
            continue
        agg = {"records": (col, "size")}
        for name, c in (("sent", sent), ("opened", opened),
                        ("clicked", clicked), ("converted", converted),
                        ("value", deal_value)):
            if c:
                agg[name] = (c, "sum")
        table = df.groupby(col).agg(**agg).reset_index()
        denom = table["sent"] if "sent" in table else table["records"]
        for name in ("opened", "clicked", "converted"):
            if name in table:
                table[f"{name}_rate_pct"] = (table[name]
                                             / denom.replace(0, np.nan)
                                             * 100).round(2)
        sort_col = "value" if "value" in table else "records"
        breakdowns[label] = table.sort_values(sort_col, ascending=False)
    warnings = []
    if kpis.get("bounce_rate_pct") is not None and kpis["bounce_rate_pct"] > 2:
        warnings.append(f"Bounce rate {kpis['bounce_rate_pct']:.1f}% > 2%: "
                        "clean list, verify domains, slow sending.")
    if kpis.get("unsubscribe_rate_pct") is not None \
            and kpis["unsubscribe_rate_pct"] > 0.5:
        warnings.append(f"Unsubscribe rate {kpis['unsubscribe_rate_pct']:.2f}% "
                        "> 0.5%: relevance/frequency problem.")
    if kpis.get("open_rate_pct") is not None and kpis["open_rate_pct"] < 15:
        warnings.append(f"Open rate {kpis['open_rate_pct']:.1f}% is weak: "
                        "test subject/sender, segment inactive contacts.")
    kind = "email + CRM" if is_email and is_crm else "email" if is_email else "CRM"
    summary = (f"Detected {kind} data: {format_number(len(df))} records"
               + (f", {format_number(kpis['unique_emails'])} unique emails"
                  if "unique_emails" in kpis else "")
               + (f", open rate {kpis['open_rate_pct']:.1f}%"
                  if kpis.get("open_rate_pct") is not None else "")
               + (f", click rate {kpis['click_rate_pct']:.1f}%"
                  if kpis.get("click_rate_pct") is not None else "")
               + (f", conversion {kpis['conversion_rate_pct']:.1f}%"
                  if kpis.get("conversion_rate_pct") is not None else "")
               + ". " + (" ".join(warnings) if warnings else
                         "No funnel rate crossed the warning thresholds."))
    return {"ok": True, "kind": kind, "kpis": kpis, "breakdowns": breakdowns,
            "warnings": warnings, "summary": summary,
            "columns": {"email": email_col, "campaign": campaign,
                        "channel": channel, "status": status},
            "limits": "Rates use sent column when present, else record count; "
                      "check definitions before benchmarking."}


def prioritized_insights(df: pd.DataFrame, limit: int = 8, _pre: dict | None = None) -> dict:
    """Auto-insights ranked by impact x confidence, P1 first."""
    items = []

    def add(priority_score, title, evidence, action, confidence="High"):
        items.append({"score": round(float(priority_score), 1),
                      "insight": title, "evidence": evidence,
                      "action": action, "confidence": confidence})

    # KPI-drop RCA + duplicates are headline signals: without them
    # this panel said "No urgent signal" on the ticket sample while
    # the RCA section below showed a -7.1 point drop.
    try:
        from src.rca import kpi_drop_rca
        _rca = kpi_drop_rca(df)
    except Exception:
        _rca = {"ok": False}
    if _rca.get("ok") and _rca.get("change_points", 0) < -0.5:
        _top = _rca.get("top_contributor") or {}
        add(70 + min(abs(_rca["change_points"]) * 3, 25),
            f"KPI drop: {_rca['kpi']} {_rca['prev_value']:.1f}% → "
            f"{_rca['cur_value']:.1f}%",
            _rca["summary"],
            (_rca["steps"][0] if _rca.get("steps") else
             "Work the biggest contributor segment first."))
    try:
        from src.data_quality import data_quality
        _dq = data_quality(df)
    except Exception:
        _dq = {}
    if _dq.get("duplicate_rows"):
        _dup_pct = _dq["duplicate_rows"] / max(len(df), 1) * 100
        if _dup_pct >= 2:
            _detail = next((i["detail"] for i in _dq.get("issues", [])
                            if i["check"] == "duplicate_rows"), "")
            add(45 + min(_dup_pct, 30),
                f"{_dq['duplicate_rows']:,} repeated/duplicate rows "
                f"({_dup_pct:.1f}%)",
                _detail or "Totals include these rows.",
                "Confirm with a source ID before deleting; do not "
                "delete blindly.")
    try:
        from src.analyzer import call_center_metrics
        _ops = call_center_metrics(df)
    except Exception:
        _ops = {}
    if _ops.get("ok"):
        if _ops.get("abandonment_rate_pct") is not None and \
                _ops["abandonment_rate_pct"] >= 5:
            add(55 + min(_ops["abandonment_rate_pct"], 35),
                f"Abandonment {_ops['abandonment_rate_pct']:.1f}% of "
                "incoming calls",
                f"{format_number(_ops['abandoned'])} abandoned of "
                f"{format_number(_ops['incoming'])} incoming; answer "
                f"rate {_ops['answer_rate_pct']:.1f}%.",
                "Add peak capacity / callback and track abandonment "
                "with waiting time weekly.")
        if _ops.get("service_level_pct") is not None and \
                _ops["service_level_pct"] < 80:
            add(65, f"Service level {_ops['service_level_pct']:.1f}%",
                "Weighted by incoming calls; below an 80% "
                "operational review threshold.",
                "Staff the queue to the service-level target and "
                "review answer speed by interval.")
        if _ops.get("reconciliation_rows"):
            add(85, "Call counts do not reconcile",
                f"Incoming != Answered + Abandoned on "
                f"{_ops['reconciliation_rows']} row(s).",
                "Verify source counts before trusting rates.")
    alerts = (_pre or {}).get("alerts") or anomaly_alerts(df)
    if alerts.get("ok") and not alerts["table"].empty:
        # Table is sorted latest-actionable first (recency-weighted);
        # a historical wave peak must not become today's top priority.
        worst = alerts["table"].iloc[0]
        _score = float(worst.get("priority_score")
                       or min(abs(worst["deviation_pct"]), 100))
        # Priority band must match the alerts panel severity for the
        # same episode (P1/P2/P3), even though ordering is
        # recency-weighted.
        _score = max(_score, {"P1": 75, "P2": 45, "P3": 20}.get(
            str(worst.get("severity")), 0))
        _age = int(worst.get("age_months") or 0)
        _asym = currency_symbol(df) if any(
            h in str(worst["measure"]).lower() for h in
            ("sales", "profit", "revenue", "amount", "price", "close",
             "salary", "cost", "fees")) else ""
        add(min(_score, 100),
            f"{worst['measure']} {worst['type']} in {worst['month']}"
            + (f" ({_age} months ago)" if _age else " (latest month)"),
            f"Actual {_asym}{format_number(worst['actual'])} vs trailing median "
            f"{_asym}{format_number(worst['expected_median'])} "
            f"({worst['deviation_pct']:+.1f}%).", worst["action"])
    churn = (_pre or {}).get("churn") or churn_risk(df)
    if churn.get("ok") and churn["high_risk"]:
        share = churn["high_risk_value_share_pct"]
        add(45 + min(share, 50),
            f"{churn['high_risk']} customers at high churn risk",
            f"They hold {share:.1f}% of value; top names/reasons are in "
            "the churn table.", "Personal win-back this week, highest "
            "value first; track saves separately.")
    rfm = (_pre or {}).get("rfm") or rfm_analysis(df)
    if rfm.get("ok"):
        seg = rfm["segments"]
        champ = seg[seg["segment"] == "Champions"]
        if len(champ) and float(champ.iloc[0]["monetary_share_pct"]) >= 30:
            add(55, "Value concentrated in Champions",
                f"{champ.iloc[0]['customer_share_pct']:.1f}% of customers "
                f"drive {champ.iloc[0]['monetary_share_pct']:.1f}% of value.",
                "Protect this group first; grow Loyal into Champions.")
    email = (_pre or {}).get("email_crm") or email_crm_analysis(df)
    if email.get("ok"):
        for warning in email["warnings"]:
            add(70, "Email funnel warning", warning,
                "Fix list/subject/segmentation before scaling sends.")
        if not email["warnings"] and email["kpis"].get("open_rate_pct"):
            add(30, "Email funnel healthy on warning thresholds",
                email["summary"], "Scale the best campaign/channel carefully.",
                confidence="Medium")
    from src.analyzer import measure_kind
    prof = profile(df)
    measure = pick_measure(df, prof)
    cat = primary_category(df, prof)
    if measure and cat and measure_kind(df, measure) == "flow" \
            and df[measure].sum():
        grouped = df.groupby(cat)[measure].sum().sort_values(ascending=False)
        share = float(grouped.iloc[0] / df[measure].sum() * 100)
        if share >= 40:
            add(40 + share / 2, f"Concentration risk in {pretty_label(cat)}",
                f"'{grouped.index[0]}' is {share:.1f}% of "
                f"{pretty_label(measure)}.",
                "Grow the second segment; do not depend on one segment.")
    domain = (_pre or {}).get("domain")
    if domain is None:
        try:
            from src.domain_analytics import domain_analysis
            domain = domain_analysis(df)
        except Exception:
            domain = {"ok": False}
    if domain.get("ok"):
        for item in domain.get("insights", []):
            add(item["score"], item["insight"], item["evidence"],
                item["action"], confidence=item.get("confidence", "High"))
    missing_pct = float(df.isna().mean().mean() * 100) if len(df) else 0
    if missing_pct >= 5:
        add(35 + missing_pct, "Data completeness risk",
            f"{missing_pct:.1f}% of cells are missing.",
            "Fix capture at source before trusting segment decisions.",
            confidence="Medium")
    if not items:
        add(20, "No urgent anomaly, churn or concentration signal",
            "Checked KPI-drop RCA, duplicates, alerts, churn, RFM, "
            "email/CRM, concentration and "
            "missing data on this file.",
            "Use forecast + Q&A for planning; re-check after new data.",
            confidence="Medium")
    items.sort(key=lambda x: x["score"], reverse=True)
    table = pd.DataFrame(items[:limit])
    table.insert(0, "priority",
                 ["P1" if s >= 70 else "P2" if s >= 40 else "P3"
                  for s in table["score"]])
    summary = (f"Top priority ({table.iloc[0]['priority']}): {table.iloc[0]['insight']} — "
               f"{table.iloc[0]['evidence']} Action: {table.iloc[0]['action']}")
    return {"ok": True, "table": table, "summary": summary}


def industry_analytics(df: pd.DataFrame) -> dict:
    """One call for UI/exports: every industry section + honest reasons."""
    from src.domain_analytics import domain_analysis
    out = {"rfm": rfm_analysis(df), "cohort": cohort_retention(df),
           "churn": churn_risk(df), "alerts": anomaly_alerts(df),
           "email_crm": email_crm_analysis(df),
           "domain": domain_analysis(df)}
    out["priority"] = prioritized_insights(df, _pre=out)
    return out
