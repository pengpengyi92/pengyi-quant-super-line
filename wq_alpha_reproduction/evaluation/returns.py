"""
Factor return analysis: bucket returns, long-short portfolio, net value curve.

Standard workflow:
1. Divide stocks into N quantile buckets by factor value on each date
2. Compute equal-weight return of each bucket next period
3. Long top bucket, short bottom bucket → long-short spread
4. Cumulate to get net value curve
"""

import numpy as np
import pandas as pd
from typing import Optional


def compute_bucket_returns(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    n_buckets: int = 5,
    forward_period: int = 1,
) -> pd.DataFrame:
    """
    Compute equal-weight return for each quantile bucket.

    Parameters
    ----------
    factor  : DataFrame (dates × stocks)
    returns : DataFrame (dates × stocks) — daily returns
    n_buckets : number of quantile groups (default 5)
    forward_period : holding period in days

    Returns
    -------
    DataFrame (dates × n_buckets) with columns Q1..Q5 (Q1=lowest, Q5=highest factor).
    """
    # Forward return
    fwd_ret = returns.shift(-forward_period)
    if forward_period > 1:
        for lag in range(1, forward_period):
            fwd_ret = fwd_ret + returns.shift(-lag)

    common_dates = factor.index.intersection(fwd_ret.index)
    f = factor.loc[common_dates]
    r = fwd_ret.loc[common_dates]

    bucket_rets = {f"Q{i+1}": [] for i in range(n_buckets)}
    valid_dates = []

    for date in common_dates:
        f_row = f.loc[date].dropna()
        r_row = r.loc[date].dropna()
        common = f_row.index.intersection(r_row.index)

        if len(common) < n_buckets * 2:
            continue

        f_vals = f_row.loc[common]
        r_vals = r_row.loc[common]

        # Cut into quantile buckets (1=lowest alpha, N=highest alpha)
        labels = pd.qcut(f_vals, q=n_buckets, labels=False, duplicates="drop")

        date_rets = {}
        for b in range(n_buckets):
            bucket_stocks = labels[labels == b].index
            if len(bucket_stocks) == 0:
                date_rets[f"Q{b+1}"] = np.nan
            else:
                date_rets[f"Q{b+1}"] = r_vals.loc[bucket_stocks].mean()

        for k, v in date_rets.items():
            bucket_rets[k].append(v)
        valid_dates.append(date)

    return pd.DataFrame(bucket_rets, index=valid_dates)


def compute_long_short_returns(
    bucket_returns: pd.DataFrame,
    long_col: str = "Q5",
    short_col: str = "Q1",
) -> pd.Series:
    """
    Long-short spread: long top bucket, short bottom bucket.

    Returns daily long-short return series.
    """
    ls = bucket_returns[long_col] - bucket_returns[short_col]
    ls.name = "long_short"
    return ls


def compute_nav(
    returns_series: pd.Series,
    initial_nav: float = 1.0,
) -> pd.Series:
    """
    Convert daily return series to cumulative net asset value (NAV) curve.
    NAV(t) = initial_nav * prod(1 + r_i for i <= t)
    """
    nav = (1 + returns_series.fillna(0)).cumprod() * initial_nav
    nav.name = "nav"
    return nav


def compute_return_stats(returns_series: pd.Series,
                         periods_per_year: int = 252) -> dict:
    """
    Compute key return statistics for a daily P&L series.

    Returns dict with:
        annual_return, annual_vol, sharpe, max_drawdown,
        calmar, win_rate, avg_win, avg_loss, profit_factor
    """
    r = returns_series.dropna()
    if len(r) < 10:
        return {}

    annual_return = r.mean() * periods_per_year
    annual_vol    = r.std() * np.sqrt(periods_per_year)
    sharpe        = annual_return / annual_vol if annual_vol > 0 else np.nan

    # Max drawdown
    nav = compute_nav(r)
    rolling_max = nav.cummax()
    drawdown = (nav - rolling_max) / rolling_max
    max_dd = drawdown.min()

    calmar = annual_return / abs(max_dd) if max_dd != 0 else np.nan

    wins  = r[r > 0]
    losses = r[r < 0]
    win_rate     = len(wins) / len(r)
    avg_win      = wins.mean()  if len(wins) > 0  else 0.0
    avg_loss     = losses.mean() if len(losses) > 0 else 0.0
    profit_factor = (-wins.sum() / losses.sum()) if losses.sum() != 0 else np.nan

    return {
        "annual_return":  round(annual_return, 4),
        "annual_vol":     round(annual_vol, 4),
        "sharpe":         round(sharpe, 3),
        "max_drawdown":   round(max_dd, 4),
        "calmar":         round(calmar, 3),
        "win_rate":       round(win_rate, 4),
        "avg_win":        round(avg_win, 6),
        "avg_loss":       round(avg_loss, 6),
        "profit_factor":  round(profit_factor, 3),
        "n_days":         len(r),
    }


def compute_factor_return_summary(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    n_buckets: int = 5,
    forward_period: int = 1,
) -> dict:
    """
    Full factor return analysis pipeline.
    Returns dict with:
        bucket_returns   : DataFrame
        long_short_nav   : Series
        stats            : dict of L/S portfolio stats
        bucket_nav       : DataFrame of cumulative NAV per bucket
    """
    bucket_rets = compute_bucket_returns(factor, returns, n_buckets, forward_period)
    ls_rets     = compute_long_short_returns(bucket_rets)
    ls_nav      = compute_nav(ls_rets)
    ls_stats    = compute_return_stats(ls_rets)

    bucket_nav = pd.DataFrame({
        col: compute_nav(bucket_rets[col])
        for col in bucket_rets.columns
    })

    return {
        "bucket_returns": bucket_rets,
        "long_short_returns": ls_rets,
        "long_short_nav": ls_nav,
        "stats": ls_stats,
        "bucket_nav": bucket_nav,
    }
