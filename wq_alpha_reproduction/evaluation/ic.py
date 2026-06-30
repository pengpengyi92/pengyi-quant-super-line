"""
IC / Rank IC / ICIR computation.

IC (Information Coefficient):
    Pearson correlation between factor values on date t and
    forward returns over the next `forward_period` trading days.

Rank IC:
    Spearman rank correlation — more robust to outliers, preferred
    in practice and by most buyside factor research.

ICIR (IC Information Ratio):
    IC_mean / IC_std — measures signal stability over time.
    ICIR > 0.5 is generally considered meaningful.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional


def compute_ic_series(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    forward_period: int = 1,
    method: str = "rank",
) -> pd.Series:
    """
    Compute daily IC between factor values and forward returns.

    Parameters
    ----------
    factor : DataFrame (dates × stocks) — alpha signal
    returns : DataFrame (dates × stocks) — daily log returns
    forward_period : int — holding period in trading days
    method : "rank" for Rank IC (Spearman), "pearson" for IC

    Returns
    -------
    pd.Series indexed by date, one IC value per date.
    """
    # Forward return: sum of returns over next `forward_period` days
    fwd_ret = returns.shift(-forward_period)
    if forward_period > 1:
        for lag in range(1, forward_period):
            fwd_ret = fwd_ret + returns.shift(-lag)

    # Align dates
    common_dates = factor.index.intersection(fwd_ret.index)
    f = factor.loc[common_dates]
    r = fwd_ret.loc[common_dates]

    ic_values = {}
    for date in common_dates:
        f_row = f.loc[date].dropna()
        r_row = r.loc[date].dropna()
        # Only use stocks with both factor and return values
        common_stocks = f_row.index.intersection(r_row.index)
        if len(common_stocks) < 10:  # require minimum coverage
            ic_values[date] = np.nan
            continue

        f_vals = f_row.loc[common_stocks].values
        r_vals = r_row.loc[common_stocks].values

        if method == "rank":
            corr, _ = stats.spearmanr(f_vals, r_vals)
        else:
            corr, _ = stats.pearsonr(f_vals, r_vals)

        ic_values[date] = corr

    return pd.Series(ic_values, name=f"ic_{method}_{forward_period}d")


def compute_ic_summary(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    forward_periods: list[int] = [1, 5, 10, 20],
    method: str = "rank",
) -> pd.DataFrame:
    """
    Compute IC summary statistics across multiple forward periods.

    Returns DataFrame with columns:
        forward_period, ic_mean, ic_std, icir, ic_positive_ratio, t_stat, p_value
    """
    rows = []
    for fp in forward_periods:
        ic_series = compute_ic_series(factor, returns, forward_period=fp, method=method)
        ic_clean = ic_series.dropna()

        if len(ic_clean) < 5:
            continue

        ic_mean = ic_clean.mean()
        ic_std  = ic_clean.std()
        icir    = ic_mean / ic_std if ic_std > 0 else np.nan
        pos_ratio = (ic_clean > 0).mean()

        # t-test: IC significantly different from 0?
        t_stat, p_value = stats.ttest_1samp(ic_clean, 0)

        rows.append({
            "forward_period":   fp,
            "ic_mean":          round(ic_mean, 4),
            "ic_std":           round(ic_std, 4),
            "icir":             round(icir, 4),
            "ic_positive_ratio": round(pos_ratio, 4),
            "t_stat":           round(t_stat, 3),
            "p_value":          round(p_value, 4),
            "n_obs":            len(ic_clean),
        })

    return pd.DataFrame(rows)


def compute_ic_decay(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    max_period: int = 20,
    method: str = "rank",
) -> pd.Series:
    """
    Compute IC for each forward period from 1 to max_period.
    Useful for visualizing how quickly a factor's predictive power decays.

    Returns pd.Series indexed by forward_period.
    """
    results = {}
    for fp in range(1, max_period + 1):
        ic_series = compute_ic_series(factor, returns, forward_period=fp, method=method)
        results[fp] = ic_series.dropna().mean()
    return pd.Series(results, name="ic_decay")


def compute_turnover(factor: pd.DataFrame, top_pct: float = 0.2) -> pd.Series:
    """
    Compute daily turnover of a long-only top-quantile portfolio.

    Turnover = fraction of holdings that change between consecutive days.
    High turnover means higher transaction costs and lower net alpha.

    Parameters
    ----------
    factor : DataFrame (dates × stocks)
    top_pct : fraction of stocks in the "long" portfolio (e.g. 0.2 = top 20%)

    Returns
    -------
    pd.Series of daily turnover values.
    """
    n_stocks = factor.shape[1]
    top_n = max(1, int(n_stocks * top_pct))

    def top_set(row):
        valid = row.dropna()
        if len(valid) < top_n:
            return frozenset()
        return frozenset(valid.nlargest(top_n).index)

    holdings = [top_set(factor.iloc[i]) for i in range(len(factor))]

    turnovers = []
    for i in range(1, len(holdings)):
        prev, curr = holdings[i - 1], holdings[i]
        if not prev or not curr:
            turnovers.append(np.nan)
            continue
        added   = len(curr - prev)
        removed = len(prev - curr)
        # Turnover = (added + removed) / (2 * portfolio_size)
        turnover = (added + removed) / (2 * top_n)
        turnovers.append(turnover)

    return pd.Series(turnovers, index=factor.index[1:], name="turnover")
