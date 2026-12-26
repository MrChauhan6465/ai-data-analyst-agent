"""Statistical evidence layer: correlations, group-difference tests,
confidence intervals and A/B (two-proportion) tests.

Plain-language verdicts with honest caveats: a p-value is not proof of
cause, small samples are flagged, and effect size is always shown next
to significance so a trivial-but-significant difference on huge data is
not oversold. Pure numpy/pandas/scipy-free math (normal/t approximations
via math.erf and a t critical-value table) keeps dependencies unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.analyzer import format_number, pretty_label

# Two-sided 95% t critical values by degrees of freedom (df>120 -> 1.96).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
        20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000,
        80: 1.990, 100: 1.984, 120: 1.980}


def _t_crit(df: float) -> float:
    if df >= 120:
        return 1.96
    keys = sorted(_T95)
    for k in keys:
        if df <= k:
            return _T95[k]
    return 1.96


def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def correlation_table(df: pd.DataFrame, numeric_cols: list,
                      min_n: int = 30) -> pd.DataFrame:
    """Pairwise Pearson r with n and strength label, strongest first."""
    rows = []
    cols = [c for c in numeric_cols if c in df.columns][:12]
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pair = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            n = len(pair)
            if n < min_n or pair[a].std() == 0 or pair[b].std() == 0:
                continue
            r = float(pair[a].corr(pair[b]))
            strength = ("strong" if abs(r) >= 0.7 else
                        "moderate" if abs(r) >= 0.4 else
                        "weak" if abs(r) >= 0.2 else "negligible")
            rows.append({"column_a": a, "column_b": b, "r": round(r, 3),
                         "n": n, "strength": strength,
                         "direction": "together" if r > 0 else "opposite"})
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.reindex(out["r"].abs().sort_values(
            ascending=False).index).reset_index(drop=True)
    return out


def group_difference(df: pd.DataFrame, measure: str, group_col: str,
                     group_a=None, group_b=None) -> dict | None:
    """Welch two-sample comparison of a measure between two groups.

    Returns means, difference with 95% CI, Cohen's d, approximate
    p-value and a plain verdict. Defaults to the two largest groups.
    """
    if measure not in df.columns or group_col not in df.columns:
        return None
    work = pd.DataFrame({
        "g": df[group_col].astype(str),
        "v": pd.to_numeric(df[measure], errors="coerce")}).dropna()
    counts = work["g"].value_counts()
    if len(counts) < 2:
        return None
    group_a = str(group_a) if group_a is not None else counts.index[0]
    group_b = str(group_b) if group_b is not None else counts.index[1]
    a = work.loc[work["g"] == group_a, "v"].to_numpy(float)
    b = work.loc[work["g"] == group_b, "v"].to_numpy(float)
    if len(a) < 3 or len(b) < 3:
        return None
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return None
    diff = ma - mb
    dfree = (va / len(a) + vb / len(b)) ** 2 / (
        (va / len(a)) ** 2 / (len(a) - 1)
        + (vb / len(b)) ** 2 / (len(b) - 1))
    t_stat = diff / se
    p_value = 2 * (1 - _norm_cdf(abs(t_stat)))  # normal approx, labelled
    crit = _t_crit(dfree)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb)
                       / (len(a) + len(b) - 2)) or 1.0
    d = diff / pooled
    effect = ("large" if abs(d) >= 0.8 else "medium" if abs(d) >= 0.5
              else "small" if abs(d) >= 0.2 else "negligible")
    small = min(len(a), len(b)) < 30
    significant = p_value < 0.05
    verdict = (
        f"Average {pretty_label(measure)} by {pretty_label(group_col)}: "
        f"{group_a} averages {format_number(ma, 2)} vs {group_b} {format_number(mb, 2)} "
        f"(difference {diff:+,.2f}, 95% CI "
        f"{diff - crit * se:+,.2f} to {diff + crit * se:+,.2f}). "
        + ("Statistically significant" if significant
           else "Not statistically significant")
        + f" (p≈{p_value:.3g}), effect size {effect} (d={d:.2f})."
        + (" Small group size — treat as directional only." if small
           else "")
        + " Significance is not proof of cause.")
    return {"measure": measure, "group_col": group_col,
            "group_a": group_a, "group_b": group_b,
            "n_a": len(a), "n_b": len(b),
            "mean_a": round(float(ma), 4), "mean_b": round(float(mb), 4),
            "difference": round(float(diff), 4),
            "ci_low": round(float(diff - crit * se), 4),
            "ci_high": round(float(diff + crit * se), 4),
            "cohens_d": round(float(d), 3), "effect": effect,
            "p_value": float(p_value), "significant": bool(significant),
            "small_sample": bool(small), "verdict": verdict}


def ab_test(success_a: int, total_a: int, success_b: int,
            total_b: int) -> dict:
    """Two-proportion z-test for A/B conversion-style questions."""
    if min(total_a, total_b) <= 0:
        raise ValueError("Both groups need a positive total.")
    pa, pb = success_a / total_a, success_b / total_b
    pooled = (success_a + success_b) / (total_a + total_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / total_a + 1 / total_b))
    if se == 0:
        raise ValueError("No variation to test.")
    z = (pa - pb) / se
    p_value = 2 * (1 - _norm_cdf(abs(z)))
    diff = pa - pb
    se_diff = math.sqrt(pa * (1 - pa) / total_a
                        + pb * (1 - pb) / total_b)
    return {"rate_a": round(pa, 4), "rate_b": round(pb, 4),
            "difference_pp": round(diff * 100, 2),
            "ci_low_pp": round((diff - 1.96 * se_diff) * 100, 2),
            "ci_high_pp": round((diff + 1.96 * se_diff) * 100, 2),
            "z": round(z, 3), "p_value": float(p_value),
            "significant": bool(p_value < 0.05),
            "verdict": (f"A {pa:.1%} vs B {pb:.1%} "
                        f"({diff * 100:+.2f} pp, 95% CI "
                        f"{(diff - 1.96 * se_diff) * 100:+.2f} to "
                        f"{(diff + 1.96 * se_diff) * 100:+.2f} pp, "
                        f"p≈{p_value:.3g}) — "
                        + ("significant." if p_value < 0.05
                           else "not significant; collect more data "
                                "before deciding."))}


def stats_summary(df: pd.DataFrame, prof) -> dict:
    """Dashboard-ready bundle: correlations + top group difference."""
    corr = correlation_table(df, list(prof.numeric_cols))
    diff = None
    cats = [c for c in prof.categorical_cols
            if 2 <= df[c].nunique(dropna=True) <= 50]
    if prof.numeric_cols and cats:
        diff = group_difference(df, prof.numeric_cols[0], cats[0])
    return {"correlations": corr, "group_difference": diff}
