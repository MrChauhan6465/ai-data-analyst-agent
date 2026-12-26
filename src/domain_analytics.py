"""Domain analytics beyond sales: stocks, epidemic, finance, weather,
IoT, text reviews, survey, geo.

The generic dashboard must not treat every file like orders: summing
stock prices, cumulative cases, temperatures or Likert scores is
wrong. This module detects the domain from column structure and
computes the KPIs a stakeholder in that domain actually reads, each
tied to a computed number, with honest limits. Detection is
structural (OHLCV columns, lat/long, review text...), never a guess
from one ambiguous column.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from src.analyzer import (currency_symbol, format_number, is_geo_column,
                          latest_value,
                          measure_kind, measure_unit, pretty_label,
                          profile, _norm_name)


def _find(df, *hints, numeric=None):
    prof = profile(df)
    pool = prof.numeric_cols if numeric else list(df.columns)
    for hint in hints:
        for col in pool:
            if hint in _norm_name(col):
                return col
    return None


def _exact(df, *names):
    for name in names:
        for col in df.columns:
            if _norm_name(col) == name:
                return col
    return None


def _date_col(df):
    prof = profile(df)
    return prof.date_cols[0] if prof.date_cols else None


def _sorted(df):
    date = _date_col(df)
    out = df.copy()
    if date:
        out[date] = pd.to_datetime(out[date], errors="coerce")
        out = out.sort_values(date)
    return out, date


def _insight(score, title, evidence, action):
    return {"score": score, "insight": title, "evidence": evidence,
            "action": action, "confidence": "High"}


# ---------------------------------------------------------------- stocks
def _stocks(df):
    cols = {k: _exact(df, k) for k in
            ("open", "high", "low", "close", "volume")}
    if not (cols["close"] and cols["open"] and cols["high"]
            and cols["low"]):
        return None
    work, date = _sorted(df)
    symbol = _find(work, "symbol", "ticker", "stock", "company")
    close, volume = cols["close"], cols["volume"]
    groups = (work.groupby(symbol) if symbol
              else [("All", work)])
    rows = []
    for name, g in groups:
        g = g.dropna(subset=[close])
        if len(g) < 2:
            continue
        prices = pd.to_numeric(g[close], errors="coerce").dropna()
        returns = prices.pct_change().dropna()
        first, last = float(prices.iloc[0]), float(prices.iloc[-1])
        peak = prices.cummax()
        drawdown = float(((prices - peak) / peak).min() * 100)
        current_dd = float((last / float(peak.iloc[-1]) - 1) * 100) \
            if float(peak.iloc[-1]) else 0.0
        years = max((g[date].max() - g[date].min()).days / 365.25, 0.01) \
            if date else 1
        row = {
            "symbol": str(name),
            "latest_close": round(last, 2),
            "first_close": round(first, 2),
            "period_return_pct": round((last / first - 1) * 100, 2)
            if first else None,
            "cagr_pct": round(((last / first) ** (1 / years) - 1) * 100, 2)
            if first and last > 0 else None,
            "volatility_pct_annualised": round(
                float(returns.std() * np.sqrt(252) * 100), 2)
            if len(returns) > 1 else None,
            "max_drawdown_pct": round(drawdown, 2),
            "current_drawdown_pct": round(current_dd, 2),
            "period_high": round(float(pd.to_numeric(
                g[cols["high"]], errors="coerce").max()), 2),
            "period_low": round(float(pd.to_numeric(
                g[cols["low"]], errors="coerce").min()), 2),
            "trading_days": int(len(g)),
        }
        if volume:
            vols = pd.to_numeric(g[volume], errors="coerce")
            row["avg_volume"] = int(vols.mean())
            row["latest_volume"] = int(vols.iloc[-1])
            row["latest_vs_avg_volume_pct"] = round(
                float(vols.iloc[-1] / vols.mean() * 100), 1) \
                if vols.mean() else None
        rows.append(row)
    if not rows:
        return None
    table = pd.DataFrame(rows).sort_values(
        "period_return_pct", ascending=False).reset_index(drop=True)
    best, worst = table.iloc[0], table.iloc[-1]
    riskiest = table.loc[table["volatility_pct_annualised"].idxmax()]
    deepest = table.loc[table["max_drawdown_pct"].idxmin()]
    _dd = float(deepest["max_drawdown_pct"])
    _recovery = (1 / (1 + _dd / 100) - 1) * 100 if _dd > -100 else None
    summary = (
        f"OHLCV stock data: {len(table)} symbol(s), "
        f"{format_number(len(work))} trading rows. Best period return: "
        f"{best['symbol']} {best['period_return_pct']:+.1f}% "
        f"(latest close {currency_symbol(work)}"
        f"{format_number(best['latest_close'])}); "
        f"weakest: {worst['symbol']} {worst['period_return_pct']:+.1f}%. "
        f"Highest volatility: {riskiest['symbol']} "
        f"{riskiest['volatility_pct_annualised']:.1f}% annualised. "
        f"Deepest max drawdown: {deepest['symbol']} {_dd:.1f}% "
        f"peak-to-trough (currently "
        f"{float(deepest['current_drawdown_pct']):.1f}% below its peak). "
        "Prices are levels — latest/average, never summed.")
    insights = [
        _insight(55, f"{best['symbol']} led period return",
                 f"{best['period_return_pct']:+.1f}% over "
                 f"{int(best['trading_days'])} trading days, CAGR "
                 f"{best['cagr_pct']:+.1f}%.",
                 "Check whether return came with high volatility/"
                 "drawdown before comparing with other symbols."),
        _insight(60, f"{riskiest['symbol']} is the riskiest symbol",
                 f"Volatility {riskiest['volatility_pct_annualised']:.1f}% "
                 f"annualised, worst peak-to-trough fall "
                 f"{riskiest['max_drawdown_pct']:.1f}%.",
                 "Size any exposure to this volatility; past return "
                 "alone hides the ride."),
        _insight(40 + min(abs(_dd), 45),
                 f"{deepest['symbol']} deepest drawdown {_dd:.1f}%",
                 f"Worst peak-to-trough fall was {_dd:.1f}%; it is "
                 f"currently {float(deepest['current_drawdown_pct']):.1f}% "
                 "below its peak"
                 + (f", so it needs a {_recovery:.1f}% rise from the "
                    "trough just to return to that peak."
                    if _recovery is not None else "."),
                 "Judge this symbol on drawdown + volatility, not "
                 "period return alone; a deep fall needs a much "
                 "larger rise to recover."),
    ]
    return {"ok": True, "domain": "stocks",
            "title": "📈 Stocks / OHLCV performance",
            "summary": summary,
            "kpis": {"symbols": int(len(table)),
                     "best_symbol": str(best["symbol"]),
                     "best_return_pct": float(best["period_return_pct"]),
                     "deepest_drawdown_symbol": str(deepest["symbol"]),
                     "max_drawdown_pct": _dd,
                     "current_drawdown_pct": float(
                         deepest["current_drawdown_pct"]),
                     "weakest_symbol": str(worst["symbol"]),
                     "weakest_return_pct": float(
                         worst["period_return_pct"])},
            "table": table, "insights": insights,
            "limits": "Descriptive statistics on supplied prices only — "
                      "not investment advice. Dividends/splits only if "
                      "adj_close was supplied and used; past performance "
                      "does not predict future returns."}


# -------------------------------------------------------------- epidemic
def _epidemic(df):
    new_cases = _find(df, "new cases", "daily cases", "new infections",
                      numeric=True)
    total_cases = _find(df, "total cases", "cumulative cases",
                        numeric=True)
    if not (new_cases or total_cases):
        return None
    if not _find(df, "deaths", "recovered", "tests", "positivity"):
        return None
    work, date = _sorted(df)
    state = _find(work, "state", "region", "country", "district")
    deaths_new = _find(work, "new deaths", "daily deaths", numeric=True)
    deaths_total = _find(work, "total deaths", "cumulative deaths",
                         numeric=True)
    recovered = _find(work, "recovered", numeric=True)
    positivity = _find(work, "positivity", numeric=True)
    tests = _find(work, "tests", numeric=True)

    def total_of(new_col, cum_col):
        if cum_col:
            val = latest_value(work, cum_col, entity=state)
            if val is not None:
                return val
        if new_col:
            return float(pd.to_numeric(work[new_col],
                                       errors="coerce").sum())
        return None

    cases = total_of(new_cases, total_cases)
    deaths = total_of(deaths_new, deaths_total)
    kpis = {"total_cases_latest": cases, "total_deaths_latest": deaths}
    if cases and deaths is not None:
        kpis["case_fatality_pct"] = round(deaths / cases * 100, 2)
    if recovered and cases:
        rec = total_of(recovered if "new" in _norm_name(recovered)
                       or "daily" in _norm_name(recovered) else None,
                       recovered if "total" in _norm_name(recovered)
                       or "cumulative" in _norm_name(recovered) else None)
        if rec is None:
            rec = float(pd.to_numeric(work[recovered],
                                      errors="coerce").sum())
        kpis["recovered"] = rec
        kpis["recovery_pct_of_cases"] = round(rec / cases * 100, 1)
    peak_text = trend_text = ""
    if new_cases and date:
        daily = (work.groupby(date)[new_cases].sum().sort_index())
        rolling = daily.rolling(7, min_periods=1).mean()
        peak_date = rolling.idxmax()
        kpis["peak_7day_avg_new_cases"] = round(float(rolling.max()), 1)
        kpis["peak_date"] = str(pd.Timestamp(peak_date).date())
        peak_text = (f" Peak 7-day average was "
                     f"{format_number(rolling.max())} new cases/day "
                     f"around {kpis['peak_date']}.")
        if len(rolling) >= 14:
            recent = float(rolling.iloc[-7:].mean())
            prior = float(rolling.iloc[-14:-7].mean())
            kpis["latest_7day_avg_new_cases"] = round(recent, 1)
            if prior:
                change = (recent - prior) / prior * 100
                kpis["new_cases_7day_change_pct"] = round(change, 1)
                _end = pd.Timestamp(daily.index[-1]).date()
                _start = pd.Timestamp(daily.index[-7]).date()
                _prior_end = pd.Timestamp(daily.index[-8]).date()
                _prior_start = pd.Timestamp(daily.index[-14]).date()
                trend_text = (
                    f" Latest 7 recorded days ({_start} to {_end}) "
                    f"averaged {format_number(recent)}/day "
                    f"({change:+.1f}% vs prior 7 recorded days "
                    f"{_prior_start} to {_prior_end}).")
    if positivity:
        vals = pd.to_numeric(work[positivity], errors="coerce").dropna()
        if len(vals):
            kpis["avg_positivity_pct"] = round(float(vals.mean()), 2)
            kpis["latest_positivity_pct"] = round(float(vals.iloc[-1]), 2)
    if tests:
        kpis["total_tests"] = total_of(
            tests if "total" not in _norm_name(tests) else None,
            tests if "total" in _norm_name(tests) else None)
    table = pd.DataFrame()
    if state:
        rows = []
        for name, g in work.groupby(state):
            c = total_of(new_cases, total_cases)  # placeholder replaced
            sub = work[work[state] == name]
            c = (latest_value(sub, total_cases) if total_cases else
                 float(pd.to_numeric(sub[new_cases],
                                     errors="coerce").sum())
                 if new_cases else None)
            d = (latest_value(sub, deaths_total) if deaths_total else
                 float(pd.to_numeric(sub[deaths_new],
                                     errors="coerce").sum())
                 if deaths_new else None)
            rows.append({"region": str(name), "cases_latest": c,
                         "deaths_latest": d,
                         "case_fatality_pct": round(d / c * 100, 2)
                         if c and d is not None else None,
                         "share_of_cases_pct": round(c / cases * 100, 1)
                         if c and cases else None})
        table = pd.DataFrame(rows).sort_values(
            "cases_latest", ascending=False).reset_index(drop=True)
    summary = (
        f"Epidemic time series: latest cumulative cases "
        f"{format_number(cases)}"
        + (f", deaths {format_number(deaths)} "
           f"(case fatality {kpis.get('case_fatality_pct')}%)"
           if deaths is not None else "")
        + "." + peak_text + trend_text
        + " Cumulative columns use latest value per region — daily "
          "rows are never summed.")
    insights = []
    if kpis.get("new_cases_7day_change_pct") is not None:
        change = kpis["new_cases_7day_change_pct"]
        insights.append(_insight(
            65 if change > 20 else 45,
            f"New cases {'rising' if change > 0 else 'falling'} "
            f"{abs(change):.1f}% vs prior 7 recorded days",
            trend_text.strip(),
            "Check testing volume/positivity alongside cases — "
            "more testing alone can raise case counts."))
    if len(table):
        top = table.iloc[0]
        insights.append(_insight(
            50, f"{top['region']} carries the largest case share",
            f"{top['share_of_cases_pct']:.1f}% of latest cases, "
            f"case fatality {top['case_fatality_pct']}%.",
            "Compare per-population rates before ranking regions; "
            "raw counts favour larger populations."))
    return {"ok": True, "domain": "epidemic",
            "title": "🦠 Epidemic / public-health time series",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Reported counts depend on testing and reporting "
                      "delays/definitions in the source file; this is "
                      "descriptive analysis, not medical advice."}


# -------------------------------------------------------- personal finance
def _finance(df):
    amount = _find(df, "amount", numeric=True)
    if not amount:
        return None
    type_col = _find(df, "type", "direction", "credit debit",
                     "transaction type")
    category = _find(df, "category", "expense head", "head")
    balance = _find(df, "balance", numeric=True)
    work, date = _sorted(df)
    amounts = pd.to_numeric(work[amount], errors="coerce")
    income = spending = None
    spend_mask = None
    if type_col:
        kinds = work[type_col].astype(str).str.lower()
        credit = kinds.str.contains("credit|income|inflow|deposit")
        debit = kinds.str.contains("debit|expense|outflow|withdrawal|spend")
        if credit.any() and debit.any():
            income = float(amounts[credit].abs().sum())
            spending = float(amounts[debit].abs().sum())
            spend_mask = debit
    if income is None and (amounts < 0).any() and (amounts > 0).any() \
            and (balance or _find(df, "account", "bank", "wallet")):
        income = float(amounts[amounts > 0].sum())
        spending = float(-amounts[amounts < 0].sum())
        spend_mask = amounts < 0
    if income is None and category:
        cats = work[category].astype(str).str.lower()
        inc_mask = cats.str.contains("salary|income|interest|refund")
        if inc_mask.any() and (~inc_mask).any():
            income = float(amounts[inc_mask].abs().sum())
            spending = float(amounts[~inc_mask].abs().sum())
            spend_mask = ~inc_mask
    if income is None:
        return None
    net = income - spending
    kpis = {"income_total": round(income, 2),
            "spending_total": round(spending, 2),
            "net_savings": round(net, 2),
            "savings_rate_pct": round(net / income * 100, 1)
            if income else None}
    months = 1
    if date and work[date].notna().any():
        months = max(work[date].dt.to_period("M").nunique(), 1)
        kpis["months_covered"] = int(months)
        kpis["avg_monthly_spending"] = round(spending / months, 2)
        kpis["avg_monthly_income"] = round(income / months, 2)
    table = pd.DataFrame()
    top_text = ""
    if category and spend_mask is not None:
        grouped = (amounts[spend_mask].abs()
                   .groupby(work.loc[spend_mask, category]).sum()
                   .sort_values(ascending=False))
        table = grouped.rename("spending").reset_index().rename(
            columns={category: "category"})
        table["share_of_spending_pct"] = (
            table["spending"] / spending * 100).round(1) if spending else 0
        if len(table):
            top = table.iloc[0]
            kpis["top_spending_category"] = str(top["category"])
            kpis["top_spending_share_pct"] = float(
                top["share_of_spending_pct"])
            top_text = (f" Biggest spending head: {top['category']} "
                        f"{currency_symbol(work)}{format_number(top['spending'])} "
                        f"({top['share_of_spending_pct']:.1f}% of spending).")
    if balance:
        account = _find(work, "account", "bank", "wallet")
        latest = latest_value(work, balance, entity=account)
        if latest is not None:
            kpis["latest_balance"] = round(latest, 2)
    _sym = currency_symbol(work)
    summary = (
        f"Personal finance: income {_sym}{format_number(income)}, spending "
        f"{_sym}{format_number(spending)}, net savings {_sym}{format_number(net)} "
        f"({kpis['savings_rate_pct']}% savings rate) over "
        f"{months} month(s)." + top_text
        + " Income and spending are separated — adding them together "
          "as one 'total amount' would be meaningless.")
    insights = [_insight(
        60 if (kpis["savings_rate_pct"] or 0) < 10 else 40,
        f"Savings rate is {kpis['savings_rate_pct']}%",
        f"Net {_sym}{format_number(net)} on income {_sym}{format_number(income)}; "
        f"average monthly spending "
        f"{_sym}{format_number(kpis.get('avg_monthly_spending', spending))}.",
        "Automate a fixed transfer on income day; review the top "
        "spending head before cutting small items.")]
    if kpis.get("top_spending_share_pct", 0) >= 30:
        insights.append(_insight(
            55, f"{kpis['top_spending_category']} dominates spending",
            f"{kpis['top_spending_share_pct']:.1f}% of all spending.",
            "This one head decides the savings rate — renegotiate/"
            "reduce it first."))
    return {"ok": True, "domain": "personal_finance",
            "title": "💰 Personal finance / transactions",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Only transactions in this file are counted; "
                      "cash/unrecorded spending and transfers between "
                      "own accounts can distort income/spending."}


# ---------------------------------------------------------------- weather
def _weather(df):
    temp = _find(df, "temperature", "temp", numeric=True)
    others = [_find(df, h, numeric=True) for h in
              ("humidity", "rainfall", "aqi", "wind", "pressure")]
    if not temp or sum(o is not None for o in others) < 2:
        return None
    work, date = _sorted(df)
    city = _find(work, "city", "station", "location", "place")
    humidity, rainfall, aqi, wind, pressure = others
    temps = pd.to_numeric(work[temp], errors="coerce")
    # Units come from the column names (temperature_c, rainfall_mm,
    # wind_speed_kmh...); a bare `temperature` states none, so none
    # is invented — the summary says so.
    temp_unit = measure_unit(temp)
    rain_unit = measure_unit(rainfall) if rainfall else ""
    wind_unit = measure_unit(wind) if wind else ""
    pressure_unit = measure_unit(pressure) if pressure else ""
    kpis = {"avg_temperature": round(float(temps.mean()), 2),
            "max_temperature": round(float(temps.max()), 2),
            "min_temperature": round(float(temps.min()), 2),
            "temperature_unit": temp_unit or "unit not stated in file"}
    if date and temps.notna().any():
        kpis["hottest_at"] = str(work.loc[temps.idxmax(), date])
    if humidity:
        _hum = pd.to_numeric(work[humidity], errors="coerce")
        _scale = 100.0 if _hum.abs().max() <= 1 else 1.0
        kpis["avg_humidity_pct"] = round(float(_hum.mean() * _scale), 1)
    if rainfall:
        rain = pd.to_numeric(work[rainfall], errors="coerce")
        kpis["avg_rainfall_per_record"] = round(float(rain.mean()), 3)
        kpis["rainy_record_pct"] = round(float((rain > 0).mean() * 100), 1)
        kpis["max_rainfall_record"] = round(float(rain.max()), 2)
        kpis["rainfall_unit"] = rain_unit or "unit not stated in file"
    if aqi:
        aqi_vals = pd.to_numeric(work[aqi], errors="coerce")
        kpis["avg_aqi"] = round(float(aqi_vals.mean()), 1)
        kpis["max_aqi"] = round(float(aqi_vals.max()), 1)
        kpis["records_aqi_over_200_pct"] = round(
            float((aqi_vals > 200).mean() * 100), 1)
    if wind:
        kpis["avg_wind_speed"] = round(float(pd.to_numeric(
            work[wind], errors="coerce").mean()), 2)
        kpis["max_wind_speed"] = round(float(pd.to_numeric(
            work[wind], errors="coerce").max()), 2)
        kpis["wind_speed_unit"] = wind_unit or "unit not stated in file"
    if pressure:
        kpis["avg_pressure"] = round(float(pd.to_numeric(
            work[pressure], errors="coerce").mean()), 2)
        kpis["pressure_unit"] = pressure_unit or "unit not stated in file"
    table = pd.DataFrame()
    if city:
        agg = {temp: "mean"}
        for col in (humidity, rainfall, aqi, wind, pressure):
            if col:
                agg[col] = "mean"
        table = (work.groupby(city).agg(agg).round(2)
                 .reset_index().rename(columns={city: "place"}))
        # Stakeholder table headers carry units: Temperature (°C)…
        table = table.rename(columns={
            c: pretty_label(c) for c in table.columns if c != "place"})
    _tu = f" {temp_unit}" if temp_unit else " (unit not stated in file)"
    summary = (
        f"Weather data: average temperature "
        f"{kpis['avg_temperature']}{_tu} (range "
        f"{kpis['min_temperature']}–{kpis['max_temperature']}{_tu})"
        + (f", average humidity {kpis['avg_humidity_pct']}%"
           if humidity else "")
        + (f", average rainfall {kpis['avg_rainfall_per_record']}"
           f"{' ' + rain_unit if rain_unit else ''} per record, rain "
           f"in {kpis['rainy_record_pct']}% of records"
           if rainfall else "")
        + (f", average wind {kpis['avg_wind_speed']}"
           f"{' ' + wind_unit if wind_unit else ''} (max "
           f"{kpis['max_wind_speed']})" if wind else "")
        + (f", average AQI {kpis['avg_aqi']} (max {kpis['max_aqi']})"
           if aqi else "")
        + (f". Hottest record {kpis['max_temperature']}{_tu} at "
           f"{kpis['hottest_at']}" if kpis.get("hottest_at") else "")
        + ". Weather levels are averaged — temperatures/rainfall "
          "across cities and hours are never summed into one total.")
    insights = []
    if aqi and kpis.get("records_aqi_over_200_pct", 0) > 0:
        insights.append(_insight(
            60, "Poor-air records present",
            f"AQI above 200 in {kpis['records_aqi_over_200_pct']}% of "
            f"records, max {kpis['max_aqi']}.",
            "Check which place/month drives high AQI before outdoor "
            "planning; verify sensor/station quality."))
    _heat_threshold = 104 if temp_unit == "°F" else 40
    if kpis["max_temperature"] >= _heat_threshold:
        insights.append(_insight(
            55, "Extreme heat recorded",
            f"Maximum temperature {kpis['max_temperature']}{_tu} at "
            f"{kpis.get('hottest_at', 'unknown time')}.",
            "Plan heat precautions for similar periods; check if "
            "the spike is a sensor error first."))
    return {"ok": True, "domain": "weather",
            "title": "🌦️ Weather / environment",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Averages depend on station coverage and record "
                      "frequency in the file. Units are taken from "
                      "column names (e.g. temperature_c = °C, "
                      "rainfall_mm = mm, wind_speed_kmh = km/h, "
                      "pressure_hpa = hPa, humidity = %); where a "
                      "column name states no unit, none is assumed."}


# -------------------------------------------------------------------- iot
def _iot(df):
    device = _find(df, "device", "sensor id", "machine", "asset")
    reading = _find(df, "reading", "sensor value", "value", numeric=True)
    sensor = _find(df, "sensor type", "sensor", "metric")
    status = _find(df, "status", "state", "health")
    battery = _find(df, "battery", numeric=True)
    if not (device and (reading or status or battery)):
        return None
    if _exact(df, "open") and _exact(df, "close"):
        return None
    work, date = _sorted(df)
    kpis = {"devices": int(work[device].nunique()),
            "records": int(len(work))}
    if status:
        kinds = work[status].astype(str).str.lower()
        error = kinds.str.contains("error|fail|fault|critical|offline")
        warning = kinds.str.contains("warn|degraded")
        kpis["error_rate_pct"] = round(float(error.mean() * 100), 2)
        kpis["warning_rate_pct"] = round(float(warning.mean() * 100), 2)
        if error.any():
            by_device = (error.groupby(work[device]).mean() * 100)
            kpis["worst_device"] = str(by_device.idxmax())
            kpis["worst_device_error_pct"] = round(
                float(by_device.max()), 1)
    if battery:
        batt = pd.to_numeric(work[battery], errors="coerce")
        kpis["avg_battery_pct"] = round(float(batt.mean()), 1)
        latest_batt = batt.groupby(work[device]).last()
        kpis["devices_battery_under_20"] = int((latest_batt < 20).sum())
    if reading:
        vals = pd.to_numeric(work[reading], errors="coerce")
        kpis["avg_reading"] = round(float(vals.mean()), 2)
        kpis["reading_range"] = f"{vals.min():.1f}–{vals.max():.1f}"
    if date and work[date].notna().any():
        kpis["last_record_at"] = str(work[date].max())
        last_seen = work.groupby(device)[date].max()
        silent = int((last_seen < work[date].max()
                      - pd.Timedelta(days=1)).sum())
        kpis["devices_silent_over_1day"] = silent
    table = pd.DataFrame()
    if sensor and reading:
        table = (work.groupby(sensor)[reading]
                 .agg(["mean", "min", "max", "count"]).round(2)
                 .reset_index().rename(columns={sensor: "sensor_type"}))
    elif status:
        table = (work[status].value_counts(normalize=True).mul(100)
                 .round(1).rename("share_pct").reset_index()
                 .rename(columns={status: "status"}))
    summary = (
        f"IoT/sensor data: {kpis['devices']} device(s), "
        f"{format_number(kpis['records'])} records"
        + (f", error rate {kpis['error_rate_pct']}%"
           if status else "")
        + (f", average battery {kpis['avg_battery_pct']}% with "
           f"{kpis['devices_battery_under_20']} device(s) under 20%"
           if battery else "")
        + ". Readings are averaged per sensor type — adding readings "
          "from different sensors/devices is meaningless.")
    insights = []
    if kpis.get("error_rate_pct", 0) >= 1:
        insights.append(_insight(
            65, f"Device error rate {kpis['error_rate_pct']}%",
            f"Worst device {kpis.get('worst_device')} at "
            f"{kpis.get('worst_device_error_pct')}% errors.",
            "Inspect/replace the worst device first; check whether "
            "errors cluster by time or sensor type."))
    if kpis.get("devices_battery_under_20", 0):
        insights.append(_insight(
            55, f"{kpis['devices_battery_under_20']} device(s) low battery",
            "Latest battery reading under 20%.",
            "Schedule battery replacement before data gaps appear."))
    return {"ok": True, "domain": "iot",
            "title": "📡 IoT / sensor devices",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Reading units may differ by sensor type; "
                      "averages are per type in the table."}


# ------------------------------------------------------------------- text
_POS = {"great", "good", "excellent", "loved", "love", "happy", "fast",
        "best", "amazing", "perfect", "quality", "value", "recommend",
        "smooth", "helpful", "awesome", "superb", "nice", "easy"}
_NEG = {"bad", "terrible", "poor", "worst", "broke", "broken", "delay",
        "delayed", "disappointed", "waste", "refund", "slow", "useless",
        "horrible", "pathetic", "damaged", "late", "rude", "fail",
        "failed", "issue", "problem", "cheap", "defective"}
_STOP = {"the", "a", "an", "and", "or", "is", "was", "it", "in", "on",
         "for", "to", "of", "my", "i", "this", "that", "very", "with",
         "but", "not", "are", "be", "have", "has", "had", "me", "we",
         "you", "they", "will", "would", "can", "one", "day", "product"}


def _keywords(texts, limit=10):
    counter = Counter()
    for text in texts:
        words = {w for w in re.findall(r"[a-z]{3,}", str(text).lower())
                 if w not in _STOP}
        counter.update(words)
    total = max(len(list(texts)), 1)
    return counter.most_common(limit), total


def _text(df):
    prof = profile(df)
    if not prof.text_cols:
        return None
    text_col = prof.text_cols[0]
    rating = _find(df, "rating", "stars", "score", numeric=True)
    sentiment = _find(df, "sentiment", "label")
    work = df.copy()
    texts = work[text_col].dropna().astype(str)
    if len(texts) < 10:
        return None
    kpis = {"text_records": int(len(texts)),
            "avg_words_per_record": round(
                float(texts.str.split().str.len().mean()), 1)}
    ratings = None
    if rating:
        ratings = pd.to_numeric(work[rating], errors="coerce")
        kpis["avg_rating"] = round(float(ratings.mean()), 2)
        scale_max = float(ratings.max())
        if scale_max <= 5:
            kpis["pct_4_5_star"] = round(
                float((ratings >= 4).mean() * 100), 1)
            kpis["pct_1_2_star"] = round(
                float((ratings <= 2).mean() * 100), 1)
    if sentiment:
        shares = (work[sentiment].astype(str).str.lower()
                  .value_counts(normalize=True).mul(100).round(1))
        for label, share in shares.items():
            kpis[f"sentiment_{label}_pct"] = float(share)
    else:
        def score(text):
            words = set(re.findall(r"[a-z]+", text.lower()))
            return len(words & _POS) - len(words & _NEG)
        scores = texts.apply(score)
        kpis["lexicon_positive_pct"] = round(
            float((scores > 0).mean() * 100), 1)
        kpis["lexicon_negative_pct"] = round(
            float((scores < 0).mean() * 100), 1)
    top, _ = _keywords(texts, 12)
    table = pd.DataFrame(
        [{"keyword": w, "records_mentioning": c,
          "share_pct": round(c / len(texts) * 100, 1)} for w, c in top])
    praise = complaint = ""
    if ratings is not None:
        high = texts[ratings.loc[texts.index] >= 4]
        low = texts[ratings.loc[texts.index] <= 2]
        if len(high):
            praise = ", ".join(w for w, _ in _keywords(high, 5)[0])
        if len(low):
            complaint = ", ".join(w for w, _ in _keywords(low, 5)[0])
    summary = (
        f"Text/review data: {format_number(len(texts))} records in "
        f"'{pretty_label(text_col)}'"
        + (f", average rating {kpis['avg_rating']} "
           f"({kpis.get('pct_4_5_star')}% 4-5 star, "
           f"{kpis.get('pct_1_2_star')}% 1-2 star)" if rating else "")
        + (f". Praise words: {praise}. Complaint words: {complaint}."
           if praise or complaint else ".")
        + " Raw text is keyword/sentiment analysed, never charted "
          "sentence-by-sentence.")
    insights = []
    if kpis.get("pct_1_2_star", 0) >= 15:
        insights.append(_insight(
            60, f"{kpis['pct_1_2_star']}% low ratings",
            f"Complaint keywords: {complaint or 'see keyword table'}.",
            "Fix the top complaint theme first; reply to recent "
            "low-rating records."))
    if praise:
        insights.append(_insight(
            40, "What happy records praise", praise,
            "Protect these strengths in product/service changes."))
    return {"ok": True, "domain": "text",
            "title": "💬 Text / reviews",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Keyword counts are transparent word matching "
                      "(small built-in lexicon when no sentiment column "
                      "exists) — sarcasm/context can mislead; read "
                      "sample records before acting."}


# ----------------------------------------------------------------- survey
def _survey(df):
    prof = profile(df)
    likert = []
    for col in prof.numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) and vals.min() >= 0 and vals.max() <= 10 \
                and set(vals.unique()) <= set(range(0, 11)) \
                and any(h in _norm_name(col) for h in
                        ("satisfaction", "ease", "nps",
                         "likert", "recommend")):
            likert.append(col)
    recommend = _find(df, "would recommend", "recommend")
    if not likert and not (recommend and
                           df[recommend].nunique() <= 3):
        return None
    if not likert:
        return None
    work = df.copy()
    kpis = {"respondents": int(len(work))}
    table_rows = []
    for col in likert:
        vals = pd.to_numeric(work[col], errors="coerce").dropna()
        row = {"question": pretty_label(col),
               "average": round(float(vals.mean()), 2),
               "responses": int(len(vals))}
        if vals.max() <= 5:
            row["pct_satisfied_4_5"] = round(
                float((vals >= 4).mean() * 100), 1)
            row["pct_dissatisfied_1_2"] = round(
                float((vals <= 2).mean() * 100), 1)
        table_rows.append(row)
        kpis[f"avg_{col}"] = row["average"]
    nps_col = next((c for c in likert if "nps" in _norm_name(c)), None)
    if nps_col:
        vals = pd.to_numeric(work[nps_col], errors="coerce").dropna()
        promoters = float((vals >= 9).mean() * 100)
        detractors = float((vals <= 6).mean() * 100)
        passives = float(((vals >= 7) & (vals <= 8)).mean() * 100)
        kpis["nps"] = round(promoters - detractors, 1)
        kpis["nps_promoters_pct"] = round(promoters, 1)
        kpis["nps_passives_pct"] = round(passives, 1)
        kpis["nps_detractors_pct"] = round(detractors, 1)
        kpis["nps_scale"] = "-100 to +100"
    if recommend and recommend not in likert:
        vals = work[recommend].astype(str).str.lower()
        yes = vals.str.contains(r"^(?:yes|y|true|1)$")
        if yes.any():
            kpis["would_recommend_pct"] = round(
                float(yes.mean() * 100), 1)
    table = pd.DataFrame(table_rows)
    main = table.iloc[0] if len(table) else {}
    summary = (
        f"Survey data: {format_number(len(work))} respondents. "
        + (f"{main.get('question')} averages {main.get('average')} "
           f"({main.get('pct_satisfied_4_5')}% satisfied 4-5, "
           f"{main.get('pct_dissatisfied_1_2')}% dissatisfied 1-2). "
           if len(table) else "")
        + (f"NPS is {kpis['nps']} on a -100 to +100 scale "
           f"(promoters scoring 9–10: {kpis['nps_promoters_pct']}%, "
           f"passives 7–8: {kpis['nps_passives_pct']}% — excluded "
           f"from NPS, detractors 0–6: "
           f"{kpis['nps_detractors_pct']}%; NPS = promoters − "
           "detractors, so it is not a percent and not the average "
           "0–10 score). " if nps_col else "")
        + "Likert scores are averaged with satisfied/dissatisfied "
          "shares — never summed.")
    insights = []
    if len(table) and main.get("pct_dissatisfied_1_2", 0) >= 15:
        insights.append(_insight(
            60, f"{main['pct_dissatisfied_1_2']}% dissatisfied on "
                f"{main['question']}",
            f"Average {main['average']} hides a dissatisfied tail.",
            "Segment dissatisfied respondents (age/group) and read "
            "their comments before changing the average experience."))
    if nps_col and kpis["nps"] < 0:
        insights.append(_insight(
            65, f"Negative NPS ({kpis['nps']} on -100 to +100)",
            f"Detractors (0–6) {kpis['nps_detractors_pct']}% exceed "
            f"promoters (9–10) {kpis['nps_promoters_pct']}%; passives "
            f"(7–8) are {kpis['nps_passives_pct']}% and do not count "
            "in NPS.",
            "Interview detractors; fix the top detractor theme first. "
            "Moving passives to 9–10 also lifts NPS."))
    return {"ok": True, "domain": "survey",
            "title": "📋 Survey / Likert",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Averages assume equal spacing between Likert "
                      "points; shares (satisfied/dissatisfied) are the "
                      "safer read. NPS ranges -100 (all detractors) "
                      "to +100 (all promoters); 0 means promoters and "
                      "detractors balance. Sample bias is not "
                      "corrected."}


# -------------------------------------------------------------------- geo
def _geo(df):
    prof = profile(df)
    lat = next((c for c in prof.geo_cols
                if _norm_name(c) in ("lat", "latitude")
                or _norm_name(c).endswith(" latitude")), None)
    lon = next((c for c in prof.geo_cols
                if _norm_name(c) in ("lng", "lon", "long", "longitude")
                or _norm_name(c).endswith(" longitude")), None)
    if not (lat and lon):
        return None
    work = df.copy()
    lats = pd.to_numeric(work[lat], errors="coerce")
    lons = pd.to_numeric(work[lon], errors="coerce")
    valid = lats.between(-90, 90) & lons.between(-180, 180)
    city = _find(work, "city", "town")
    state = _find(work, "state", "region")
    revenue = _find(work, "revenue", "sales", "amount", numeric=True)
    footfall = _find(work, "footfall", "visitors", "customers",
                     numeric=True)
    kpis = {"locations": int(len(work)),
            "valid_coordinates": int(valid.sum()),
            "invalid_coordinates_pct": round(
                float((~valid).mean() * 100), 1),
            "centroid_lat": round(float(lats[valid].mean()), 4),
            "centroid_lon": round(float(lons[valid].mean()), 4),
            "lat_range": f"{lats[valid].min():.3f}–{lats[valid].max():.3f}",
            "lon_range": f"{lons[valid].min():.3f}–{lons[valid].max():.3f}"}
    if revenue:
        kpis["revenue_total"] = round(float(pd.to_numeric(
            work[revenue], errors="coerce").sum()), 2)
    if footfall:
        kpis["footfall_total"] = int(pd.to_numeric(
            work[footfall], errors="coerce").sum())
    if city:
        kpis["cities"] = int(work[city].nunique())
    if state:
        kpis["states_regions"] = int(work[state].nunique())
    table = pd.DataFrame()
    group = city or state
    if group:
        agg = {}
        if revenue:
            agg[revenue] = "sum"
        if footfall:
            agg[footfall] = "sum"
        if agg:
            table = (work.groupby(group).agg(agg).reset_index()
                     .rename(columns={group: "place"}))
            if revenue and footfall:
                table["revenue_per_footfall"] = (
                    table[revenue] / table[footfall].replace(0, np.nan)
                ).round(2)
            sort_col = revenue or footfall
            table = table.sort_values(sort_col, ascending=False) \
                .reset_index(drop=True)
            top = table.iloc[0]
            kpis["top_place"] = str(top["place"])
            if revenue:
                total = float(table[revenue].sum())
                kpis["top_place_revenue_share_pct"] = round(
                    float(top[revenue] / total * 100), 1) if total else None
    kpis = {k: kpis[k] for k in
            ("locations", "revenue_total", "footfall_total", "cities",
             "states_regions", "top_place",
             "top_place_revenue_share_pct", "invalid_coordinates_pct",
             "valid_coordinates", "centroid_lat", "centroid_lon",
             "lat_range", "lon_range") if k in kpis}
    summary = (
        f"Geo data: {format_number(kpis['locations'])} location(s)"
        + (f" across {kpis.get('cities')} cities" if city else "")
        + f", centroid ({kpis['centroid_lat']}, {kpis['centroid_lon']}), "
          f"{kpis['invalid_coordinates_pct']}% invalid coordinates"
        + (f". Top place by revenue: {kpis['top_place']} "
           f"({kpis.get('top_place_revenue_share_pct')}% share)."
           if revenue and group else ".")
        + " Coordinates locate records — latitude/longitude are "
          "never summed or charted as measures.")
    insights = []
    if kpis["invalid_coordinates_pct"] > 0:
        insights.append(_insight(
            55, "Invalid coordinates present",
            f"{kpis['invalid_coordinates_pct']}% of rows fall outside "
            "valid lat/long ranges.",
            "Fix swapped lat/long or missing coordinates at source; "
            "map views will drop these rows."))
    if kpis.get("top_place_revenue_share_pct", 0) >= 40:
        insights.append(_insight(
            50, f"Revenue concentrated in {kpis['top_place']}",
            f"{kpis['top_place_revenue_share_pct']}% of geo revenue.",
            "Check whether this is market size or underperformance "
            "elsewhere before expanding."))
    return {"ok": True, "domain": "geo",
            "title": "🗺️ Geo / locations",
            "summary": summary, "kpis": kpis, "table": table,
            "insights": insights,
            "limits": "Centroid/bounding box are descriptive; "
                      "distance/coverage analysis needs a map and "
                      "population data not in this file."}


_DETECTORS = (_stocks, _epidemic, _finance, _weather, _iot,
              _survey, _text, _geo)


_DOMAIN_CACHE: dict = {}


def _cache_key(df):
    try:
        numeric = df.select_dtypes(include="number")
        fingerprint = tuple(round(float(numeric[c].sum()), 3)
                            for c in numeric.columns)
    except Exception:
        fingerprint = ()
    return (len(df), tuple(map(str, df.columns)), fingerprint)


def domain_analysis(df: pd.DataFrame) -> dict:
    """Cached domain detection; see _domain_analysis_uncached().

    The cache is keyed by shape/columns/numeric totals because the
    dashboard, insights and Q&A all ask the same question per rerun.
    """
    key = _cache_key(df)
    if key in _DOMAIN_CACHE:
        return _DOMAIN_CACHE[key]
    result = _domain_analysis_uncached(df)
    if len(_DOMAIN_CACHE) > 8:
        _DOMAIN_CACHE.clear()
    _DOMAIN_CACHE[key] = result
    return result


def _domain_analysis_uncached(df: pd.DataFrame) -> dict:
    """Detect domain structurally and return its stakeholder KPIs.

    Geo can co-exist with IoT/stores; the first matching primary
    domain wins, geo is reported as a secondary section when present.
    """
    primary = None
    for detector in _DETECTORS:
        try:
            result = detector(df)
        except Exception:
            result = None
        if result:
            primary = result
            break
    geo = None
    if not primary or primary["domain"] != "geo":
        try:
            geo = _geo(df)
        except Exception:
            geo = None
    if primary is None and geo is None:
        return {"ok": False, "domain": None,
                "reason": "No specialised domain structure detected "
                          "(stocks/epidemic/finance/weather/IoT/text/"
                          "survey/geo); generic dashboard applies.",
                "summary": "", "kpis": {}, "table": pd.DataFrame(),
                "insights": [], "limits": "", "geo": None}
    if primary is None:
        primary = geo
        geo = None
    primary["geo"] = geo
    return primary


_DOMAIN_QUESTION_WORDS = (
    "volatility", "drawdown", "return", "cagr", "latest close",
    "case fatality", "fatality", "peak", "7-day", "positivity",
    "savings rate", "how much did i save", "spending", "income",
    "spend the most", "biggest expense", "top spending",
    "hottest", "coldest", "rainfall", "aqi", "humidity",
    "error rate", "battery", "silent device", "total amount", "sentiment",
    "complaint", "praise", "keyword", "nps", "promoter",
    "detractor", "satisfied", "dissatisfied", "centroid",
    "invalid coordinate", "top place", "revenue per footfall",
)


def domain_answer(question: str, df: pd.DataFrame):
    """Answer domain-specific questions from computed domain KPIs.

    Returns {"text", "table"} or None when the question is generic
    (generic Q&A then handles it) or no domain is detected.
    """
    q = str(question).lower()
    if not any(w in q for w in _DOMAIN_QUESTION_WORDS):
        return None
    # Specific aggregation/breakdown questions ("total rainfall",
    # "rainfall by city", "maximum aqi", "which city is hottest")
    # belong to generic Q&A, which computes that exact number.
    # The domain summary must not hijack them with averages.
    import re as _re
    _domain_phrase = any(p in q for p in (
        "latest close", "peak", "7-day", "7 day", "case fatality",
        "fatality", "drawdown", "volatility", "cagr", "savings rate",
        "error rate", "silent device", "sentiment", "nps",
        "revenue per footfall", "invalid coordinate"))
    if _re.search(r"\b(total|sum|by|maximum|minimum|max|min|which|"
                  r"top|highest|lowest|average|avg|median)\b", q) and \
            not _domain_phrase:
        return None
    result = domain_analysis(df)
    if not result.get("ok"):
        return None
    # Only answer when the words fit the detected domain, so a sales
    # file asking about "return" (returns/refunds) is not hijacked.
    domain_words = {
        "stocks": ("volatility", "drawdown", "return", "cagr",
                   "latest close"),
        "epidemic": ("case fatality", "fatality", "peak",
                     "positivity", "cases"),
        "personal_finance": ("savings rate", "how much did i save",
                             "spending", "income", "spend the most",
                             "biggest expense", "top spending",
                             "total amount"),
        "weather": ("hottest", "coldest", "rainfall", "aqi",
                    "humidity", "temperature"),
        "iot": ("error rate", "battery", "silent device", "total amount", "device"),
        "text": ("sentiment", "complaint", "praise", "keyword",
                 "rating"),
        "survey": ("nps", "promoter", "detractor", "satisfied",
                   "dissatisfied", "satisfaction"),
        "geo": ("centroid", "invalid coordinate", "top place",
                "revenue per footfall", "location"),
    }
    words = domain_words.get(result["domain"], ())
    geo = result.get("geo")
    if not any(w in q for w in words):
        if geo and geo.get("ok") and any(
                w in q for w in domain_words["geo"]):
            result = geo
        else:
            return None
    # Latest close is a per-symbol level: answer that exact question
    # with the ranked latest-close table, not period-return summary.
    if result["domain"] == "stocks" and "latest close" in q:
        table = result.get("table", pd.DataFrame())
        if table is not None and not table.empty and \
                {"symbol", "latest_close"} <= set(table.columns):
            ranked = table[["symbol", "latest_close"]].sort_values(
                "latest_close", ascending=False).reset_index(drop=True)
            top = ranked.iloc[0]
            from src.analyzer import currency_symbol
            sym = currency_symbol(df)
            listing = ", ".join(
                f"{r.symbol} {sym}{format_number(r.latest_close)}"
                for r in ranked.itertuples())
            if any(w in q for w in ("highest", "maximum", "max", "top", "largest")):
                text = (f"Highest latest close: {top['symbol']} at "
                        f"{sym}{format_number(top['latest_close'])}. "
                        f"Latest close by symbol: {listing}.")
            elif any(w in q for w in ("lowest", "minimum", "min", "smallest")):
                low = ranked.iloc[-1]
                text = (f"Lowest latest close: {low['symbol']} at "
                        f"{sym}{format_number(low['latest_close'])}. "
                        f"Latest close by symbol: {listing}.")
            else:
                text = f"Latest close by symbol: {listing}."
            return {"text": text, "table": ranked, "domain": "stocks"}
    text = result["summary"] + " Limit: " + result.get("limits", "")
    return {"text": text, "table": result.get("table", pd.DataFrame()),
            "domain": result["domain"]}
