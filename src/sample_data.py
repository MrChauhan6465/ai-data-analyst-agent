"""Generate clearly-labeled synthetic sample sales data (no real company data)."""
import numpy as np
import pandas as pd

PEOPLE = ["Rahul Sharma", "Priya Nair", "Amit Verma", "Sneha Reddy", "Kiran Patel"]
REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Laptop", "Phone", "Tablet", "Headphones", "Monitor"]


def _sample_end() -> pd.Timestamp:
    """Samples end TODAY, whenever they are opened.

    Ending at the current month-end put actuals in the future
    (orders dated 31 Dec viewed on 23 Dec); ending at a fixed past
    date made forecasts land in the past. Ending today means: no
    future actuals, the current month is partial and is labelled
    partial wherever periods are compared, and forecast months
    (starting next month) are genuinely in the future.
    """
    return pd.Timestamp.today().normalize()


def _last_complete_month_end() -> pd.Timestamp:
    """End of the last FULL calendar month (before this month)."""
    today = pd.Timestamp.today().normalize()
    return today.replace(day=1) - pd.Timedelta(days=1)


def make_sample_sales(rows: int = 600, seed: int = 42) -> pd.DataFrame:
    """Synthetic 12-month sales sample; labelled synthetic in the UI."""
    rng = np.random.default_rng(seed)
    _end = _sample_end()
    _start = (_end - pd.DateOffset(months=11)).replace(day=1)
    dates = pd.date_range(_start, _end, freq="D")
    df = pd.DataFrame({
        "date": rng.choice(dates, size=rows),
        "salesperson": rng.choice(PEOPLE, size=rows),
        "region": rng.choice(REGIONS, size=rows),
        "product": rng.choice(PRODUCTS, size=rows),
        "quantity": rng.integers(1, 20, size=rows),
    })
    base_price = {"Laptop": 55000, "Phone": 25000, "Tablet": 30000,
                  "Headphones": 4000, "Monitor": 15000}
    df["sales"] = [round(q * base_price[p] * rng.uniform(0.85, 1.15), 2)
                   for q, p in zip(df["quantity"], df["product"])]
    df["profit"] = (df["sales"] * rng.uniform(0.08, 0.25, size=rows)).round(2)
    # Sample money is explicitly INR (Indian prices above), stated in
    # the file so KPIs honestly show ₹ — user files are never assumed.
    df["currency"] = "INR"
    df["source"] = "synthetic_sample"
    return df.sort_values("date").reset_index(drop=True)




def make_sample_customers(customers: int = 240, seed: int = 42) -> pd.DataFrame:
    """Synthetic customer orders built to exercise RFM/cohort/churn.

    Planted behaviour groups over 18 months (no real data):
    Champions (frequent, recent, high value), Loyal, New/Promising
    (joined in the last 2 months), At Risk (used to buy, silent for
    months), Lost (one old order) and Big Spenders (rare, huge).
    Pick "Customer RFM/churn sample" in the app to see the segments,
    cohort retention and the churn-risk save list with real signal.
    """
    rng = np.random.default_rng(seed)
    end = _sample_end()  # today: recency is real, no future orders
    regions = ["North", "South", "East", "West"]
    products = ["Laptop", "Phone", "Tablet", "Headphones", "Monitor"]
    # (share, orders range, first-order months ago, last-order months
    #  ago, value multiplier)
    groups = [
        ("champion", 0.20, (14, 24), (15, 18), (0, 0), 2.2),
        ("loyal", 0.35, (7, 13), (10, 17), (0, 1), 1.0),
        ("new", 0.20, (1, 3), (0, 2), (0, 0), 0.9),
        ("at_risk", 0.10, (6, 12), (12, 18), (5, 9), 1.3),
        ("lost", 0.05, (1, 2), (10, 17), (9, 16), 0.7),
        ("big_spender", 0.10, (2, 4), (6, 15), (0, 2), 6.0),
    ]
    rows = []
    cid = 0
    for _name, share, orders, first_ago, last_ago, mult in groups:
        for _ in range(max(1, round(customers * share))):
            cid += 1
            n = int(rng.integers(orders[0], orders[1] + 1))
            start = end - pd.DateOffset(
                months=int(rng.integers(first_ago[0], first_ago[1] + 1)),
                days=int(rng.integers(0, 28)))
            # Recent groups last ordered within days, so the current
            # month has real volume (not a fake cohort-expiry crash).
            _stop_days = 7 if last_ago[1] <= 1 else 28
            stop = end - pd.DateOffset(
                months=int(rng.integers(last_ago[0], last_ago[1] + 1)),
                days=int(rng.integers(0, _stop_days)))
            if stop < start:
                stop = start
            span = max((stop - start).days, 0)
            offsets = np.sort(rng.integers(0, span + 1, size=n)) \
                if span else np.zeros(n, dtype=int)
            region = regions[cid % len(regions)]
            for off in offsets:
                qty = int(rng.integers(1, 6))
                rows.append({
                    "customer_id": f"C{cid:04d}",
                    "customer_email": f"customer{cid:04d}@example.com",
                    "order_date": start + pd.Timedelta(days=int(off)),
                    "region": region,
                    "product": rng.choice(products),
                    "quantity": qty,
                    "sales": round(float(qty * rng.uniform(800, 6000)
                                         * mult), 2),
                    "currency": "INR",  # stated, so KPIs show ₹
                    "source": "synthetic_customer_sample",
                })
    df = pd.DataFrame(rows)
    df["order_date"] = df["order_date"].clip(upper=end)
    return df.sort_values(["order_date", "customer_id"]).reset_index(drop=True)


def make_sample_tickets(rows_per_month: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Synthetic ticket-level RCA data: ~97% last month -> ~90% this month.

    The drop is planted mainly in category='Billing' (quality falls) whose
    volume share also rises, so the RCA breakdown has a clear answer.
    No real company data.
    """
    rng = np.random.default_rng(seed)
    frames = []
    # Previous FULL month vs current month to today (partial, and
    # labelled partial wherever compared). Current-month volume is
    # proportional to days elapsed, so volume/day stays comparable.
    today = _sample_end()
    cur_start = today.replace(day=1)
    prev_start = cur_start - pd.DateOffset(months=1)
    prev_days = (cur_start - prev_start).days
    cur_days = today.day
    cur_rows = max(100, round(rows_per_month * cur_days
                              / today.days_in_month))
    # (month start, days, rows, category mix, success prob by category)
    plan = [
        (prev_start, prev_days, rows_per_month,
         {"Billing": 0.30, "Meter Reading": 0.30, "Tariff": 0.20, "Account": 0.20},
         {"Billing": 0.97, "Meter Reading": 0.98, "Tariff": 0.96, "Account": 0.97}),
        (cur_start, cur_days, cur_rows,
         {"Billing": 0.45, "Meter Reading": 0.25, "Tariff": 0.15, "Account": 0.15},
         {"Billing": 0.82, "Meter Reading": 0.97, "Tariff": 0.95, "Account": 0.96}),
    ]
    for start, days, rows, mix, prob in plan:
        cats = rng.choice(list(mix), size=rows, p=list(mix.values()))
        frames.append(pd.DataFrame({
            "date": start + pd.to_timedelta(rng.integers(0, days, rows), unit="D"),
            "category": cats,
            "team": rng.choice(["Team Alpha", "Team Beta", "Team Gamma"],
                               size=rows, p=[0.4, 0.35, 0.25]),
            "ticket_type": rng.choice(["Correction", "Validation", "Escalation"],
                                      size=rows, p=[0.5, 0.35, 0.15]),
            "priority": rng.choice(["High", "Medium", "Low"],
                                   size=rows, p=[0.25, 0.5, 0.25]),
            "rca_correct": [int(rng.random() < prob[c]) for c in cats],
            "source": "synthetic_sample",
        }))
    return pd.concat(frames).sort_values("date").reset_index(drop=True)


def make_complex_sales(months: int = 60, seed: int = 42) -> pd.DataFrame:
    """Complex SYNTHETIC daily sales: 60 months x 4 regions (no real data).

    Deliberately harder than make_sample_sales (12 easy months):
    - piecewise trend with breaks (fast growth -> slow -> decline -> recovery)
    - seasonality whose amplitude grows and phase shifts after month 36,
      with a different phase/amplitude per region + a 2nd harmonic
    - multiple drivers with NONLINEAR effects and INTERACTIONS:
      marketing (tanh saturation, stronger when discount is high),
      discount (diminishing/reversing: +a*d - b*d^2), price (elasticity
      that itself depends on discount), competitor pressure (threshold
      sigmoid, only bites above ~0.65), temperature (inverted-U optimum)
    - shocks: a 3-month dip + recovery (months 29-31), a one-month spike
      (month 44), a high-competitor regime (months 40-45)
    - autocorrelated (AR(1)) noise, heteroscedastic (bigger on promo days)

    The forecast leaderboard still aggregates to monthly `sales` and uses
    only lag/month features (same as the easy sample) — the driver columns
    are in the file for inspection, but the current models do NOT read
    them. That is an honest limit: complexity shows up in the monthly
    pattern the models must extrapolate, not as extra input features.
    """
    rng = np.random.default_rng(seed)
    # Dynamic window: `months` FULL calendar months ending at the
    # last complete month. This is the forecast-benchmark sample; a
    # partial current month would corrupt the monthly pattern and
    # backtest it exists to exercise. Trend breaks / shocks stay at
    # the same month offsets; seasonality is by day-of-year, so the
    # calendar pattern is preserved.
    end = _last_complete_month_end()
    start = (end - pd.DateOffset(months=months - 1)).replace(day=1)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    month_idx = ((dates.year - start.year) * 12 + (dates.month - start.month)).to_numpy()
    doy = dates.day_of_year.to_numpy(dtype=float)
    weekend = np.asarray(dates.day_of_week >= 5)

    # Piecewise trend level per month (growth rate breaks).
    growth = np.select(
        [month_idx < 18, month_idx < 36, month_idx < 48],
        [0.008, 0.002, -0.003], default=0.011)
    monthly_growth = np.array([growth[month_idx == m][0] for m in range(months)])
    trend_level = np.exp(np.cumsum(np.concatenate([[0.0], monthly_growth[:-1]])))
    trend = trend_level[month_idx]

    # Shocks / regimes by month.
    shock = np.ones(n)
    for m, f in ((29, 0.72), (30, 0.82), (31, 0.93), (44, 1.25)):
        if m < months:
            shock[month_idx == m] = f
    competitor_regime = np.where((month_idx >= 40) & (month_idx <= 45), 0.25, 0.0)

    # Holiday windows (fixed day-of-year bands, synthetic).
    holiday = np.zeros(n, dtype=int)
    for lo, hi in ((1, 3), (100, 103), (195, 198), (295, 310), (358, 365)):
        holiday[(doy >= lo) & (doy <= hi)] = 1

    region_cfg = {  # base daily sales, seasonal amp, phase, price sensitivity
        "North": (420_000, 0.30, 0.0, 1.4),
        "South": (360_000, 0.22, 1.1, 1.9),
        "East": (300_000, 0.36, 2.2, 1.1),
        "West": (390_000, 0.26, 3.4, 1.7),
    }
    frames = []
    for region, (base, amp0, phase, price_sens) in region_cfg.items():
        # Drivers (each region has its own noisy driver paths).
        campaign = np.where(rng.random(months) < 0.15, 1.35, 1.0)[month_idx]
        marketing = (80_000 * campaign
                     * (1 + 0.35 * np.sin(2 * np.pi * doy / 365.25 + phase))
                     * np.exp(rng.normal(0, 0.12, n)))
        discount = np.clip(rng.normal(0.10 + 0.06 * np.sin(2 * np.pi * doy / 365.25),
                                      0.06, n)
                           + np.where(rng.random(n) < 0.06, 0.18, 0.0), 0, 0.40)
        price_index = np.exp(np.cumsum(rng.normal(0.00008, 0.004, n))
                             + rng.normal(0, 0.01))
        competitor = np.clip(0.45 + 0.20 * np.sin(2 * np.pi * doy / 365.25 + 2.0)
                             + competitor_regime + rng.normal(0, 0.08, n), 0, 1)
        temperature = (27 + 7 * np.sin(2 * np.pi * (doy - 100) / 365.25)
                       + rng.normal(0, 2.0, n))

        # Seasonality: amplitude grows over years, phase shifts after m36.
        amp = amp0 * (0.8 + 0.4 * month_idx / max(months - 1, 1))
        phase_shift = np.where(month_idx >= 36, 0.6, 0.0)
        season = (1 + amp * np.sin(2 * np.pi * doy / 365.25 + phase + phase_shift)
                  + 0.08 * np.cos(4 * np.pi * doy / 365.25 + phase))

        # Nonlinear driver effects + interactions.
        marketing_effect = 1 + 0.55 * np.tanh((marketing / 80_000 - 1) * 1.2) \
            * (1 + 1.5 * discount)
        discount_effect = 1 + 1.8 * discount - 2.2 * discount ** 2
        price_effect = price_index ** (-(price_sens + 0.8 * discount))
        competitor_effect = 1 - 0.28 / (1 + np.exp(-(competitor - 0.65) * 8))
        temp_effect = 0.85 + 0.30 * np.exp(-((temperature - 28) / 9) ** 2)
        calendar_effect = (1 + 0.10 * weekend) * (1 + 0.22 * holiday)

        # AR(1) noise, heteroscedastic on high-discount/marketing days.
        sigma = 0.035 + 0.07 * discount + 0.02 * (marketing > 120_000)
        eps = rng.normal(0, 1, n) * sigma
        ar = np.zeros(n)
        for i in range(1, n):
            ar[i] = 0.65 * ar[i - 1] + eps[i]

        sales = (base * trend * season * marketing_effect * discount_effect
                 * price_effect * competitor_effect * temp_effect
                 * calendar_effect * shock * np.exp(ar))
        margin = np.clip(0.22 - 0.35 * discount + 0.05 * (price_index - 1)
                         + rng.normal(0, 0.02, n), 0.02, 0.40)
        frames.append(pd.DataFrame({
            "date": dates,
            "region": region,
            "marketing_spend": marketing.round(2),
            "discount_pct": (discount * 100).round(2),
            "price_index": price_index.round(4),
            "competitor_pressure": competitor.round(4),
            "temperature": temperature.round(2),
            "holiday_flag": holiday,
            "sales": sales.round(2),
            "profit": (sales * margin).round(2),
            "currency": "INR",  # stated, so KPIs show ₹
            "source": "synthetic_complex_sample",
        }))
    return pd.concat(frames).sort_values(["date", "region"]).reset_index(drop=True)


if __name__ == "__main__":
    df = make_sample_sales()
    df.to_csv("data/sample_sales.csv", index=False)
    df.to_excel("data/sample_sales.xlsx", index=False)
    print(f"Wrote {len(df)} synthetic rows to data/sample_sales.csv/.xlsx")
    tickets = make_sample_tickets()
    tickets.to_csv("data/sample_tickets.csv", index=False)
    tickets.to_excel("data/sample_tickets.xlsx", index=False)
    print(f"Wrote {len(tickets)} synthetic rows to data/sample_tickets.csv/.xlsx")
    customers = make_sample_customers()
    customers.to_csv("data/sample_customers.csv", index=False)
    customers.to_excel("data/sample_customers.xlsx", index=False)
    print(f"Wrote {len(customers)} synthetic rows to "
          "data/sample_customers.csv/.xlsx")
    complex_df = make_complex_sales()
    complex_df.to_csv("data/sample_complex_sales.csv", index=False)
    complex_df.to_excel("data/sample_complex_sales.xlsx", index=False)
    print(f"Wrote {len(complex_df)} synthetic rows to data/sample_complex_sales.csv/.xlsx")


def make_sample_epidemic(days: int = 540, seed: int = 42) -> pd.DataFrame:
    """Synthetic COVID-like daily cases by state (no real data).

    Two waves over the window ending today, so the latest data is
    current (tail of the second wave) and forecasts are future.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=_sample_end(), periods=days, freq="D")
    frames = []
    for state, base in (("Maharashtra", 5000), ("Delhi", 3000),
                        ("Karnataka", 2000)):
        wave = base * (np.exp(-((np.arange(days) - 180) / 80) ** 2)
                       + 0.8 * np.exp(-((np.arange(days) - 420) / 60) ** 2)) + 80
        new = np.maximum(0, wave + rng.normal(0, base * 0.05, days)).round()
        deaths = np.maximum(0, new * 0.015 + rng.normal(0, 5, days)).round()
        frames.append(pd.DataFrame({
            "date": dates, "state": state, "new_cases": new,
            "new_deaths": deaths, "recovered": (new * 0.92).round(),
            "total_cases": np.cumsum(new),
            "total_deaths": np.cumsum(deaths),
            "tests_done": (new * 12 + 5000).round(),
            "positivity_rate_pct": np.clip(
                new / np.maximum(new * 12, 1) * 100, 0, 30).round(2),
            "source": "synthetic_sample"}))
    return pd.concat(frames).reset_index(drop=True)


def make_sample_stocks(days: int = 500, seed: int = 42) -> pd.DataFrame:
    """Synthetic OHLCV for three symbols (no real market data).

    Business days ending on the last business day up to today, so
    the latest close is current and forecasts are future.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=_sample_end(), periods=days)
    frames = []
    for symbol, start in (("ALPHA", 2400), ("BETA", 3600), ("GAMMA", 1500)):
        close = start * np.exp(np.cumsum(rng.normal(0.0004, 0.015, days)))
        open_ = close * (1 + rng.normal(0, 0.004, days))
        frames.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "open": open_.round(2),
            "high": (np.maximum(open_, close) * 1.008).round(2),
            "low": (np.minimum(open_, close) * 0.992).round(2),
            "close": close.round(2),
            "volume": rng.integers(100000, 5000000, days),
            "currency": "INR",  # stated sample price currency
            "source": "synthetic_sample"}))
    return pd.concat(frames).reset_index(drop=True)


def make_sample_weather(days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Synthetic daily weather for two cities (no real data).

    Ends today; seasonality follows day-of-year (hot ~Apr-May,
    cooler ~Dec-Jan) whatever date the sample is opened.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=_sample_end(), periods=days, freq="D")
    doy = dates.day_of_year.to_numpy(dtype=float)
    frames = []
    for city, base in (("Hyderabad", 29), ("Chennai", 31)):
        temp = base + 5 * np.sin(2 * np.pi * doy / 365) \
            + rng.normal(0, 1.8, days)
        frames.append(pd.DataFrame({
            "date": dates, "city": city,
            "temperature_c": temp.round(1),
            "humidity_pct": np.clip(80 - temp + rng.normal(0, 8, days),
                                    15, 95).round(1),
            "rainfall_mm": np.maximum(
                0, rng.gamma(0.4, 4, days) - 1).round(1),
            "wind_speed_kmh": np.abs(rng.normal(12, 6, days)).round(1),
            "pressure_hpa": (1010 + rng.normal(0, 6, days)).round(1),
            "aqi": np.clip(rng.normal(110, 45, days), 20, 380).round(0),
            "source": "synthetic_sample"}))
    return pd.concat(frames).reset_index(drop=True)


def make_sample_survey(rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Synthetic survey with Likert + NPS + comments (no real data)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "respondent_id": range(1, rows + 1),
        "age_group": rng.choice(["18-25", "26-35", "36-45", "46+"], rows),
        "gender": rng.choice(["Female", "Male", "Other"], rows,
                             p=[0.48, 0.50, 0.02]),
        "satisfaction": rng.choice([1, 2, 3, 4, 5], rows,
                                   p=[0.05, 0.10, 0.25, 0.35, 0.25]),
        "ease_of_use": rng.choice([1, 2, 3, 4, 5], rows,
                                  p=[0.08, 0.15, 0.30, 0.30, 0.17]),
        "would_recommend": rng.choice(["Yes", "No"], rows, p=[0.72, 0.28]),
        "nps_score": rng.integers(0, 11, rows),
        "comments": rng.choice(
            ["Good app, fast support", "Needs improvement, too slow",
             "Easy to use, loved it", "Poor experience, refund please",
             ""], rows),
        "source": "synthetic_sample"})
