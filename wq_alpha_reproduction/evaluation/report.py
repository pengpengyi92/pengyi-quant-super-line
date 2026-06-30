"""
Batch factor report generator.

Given a dict of {alpha_name: factor_matrix} and a returns matrix,
runs IC + return analysis on all factors and outputs:
  1. Summary table (one row per factor): IC, ICIR, Sharpe, max_drawdown ...
  2. Per-factor detail (IC decay, bucket NAV, turnover)
  3. Factor correlation matrix (identifies redundant factors)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from evaluation.ic import (
    compute_ic_series,
    compute_ic_summary,
    compute_ic_decay,
    compute_turnover,
)
from evaluation.returns import (
    compute_factor_return_summary,
    compute_return_stats,
)


def run_single_factor(
    name: str,
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    forward_period: int = 1,
    n_buckets: int = 5,
    verbose: bool = False,
) -> dict:
    """
    Run full evaluation pipeline for one factor.
    Returns a dict summarising all key metrics.
    """
    if verbose:
        print(f"  Evaluating {name} ...")

    # IC metrics
    ic_summary = compute_ic_summary(
        factor, returns,
        forward_periods=[forward_period],
        method="rank"
    )
    if ic_summary.empty:
        return {"name": name, "status": "insufficient_data"}

    row = ic_summary.iloc[0]
    ic_series = compute_ic_series(factor, returns, forward_period=forward_period, method="rank")

    # Turnover
    turnover = compute_turnover(factor, top_pct=0.2)
    avg_turnover = turnover.dropna().mean()

    # Long-short return stats
    ret_summary = compute_factor_return_summary(
        factor, returns, n_buckets=n_buckets, forward_period=forward_period
    )
    ls_stats = ret_summary["stats"]

    result = {
        "name":              name,
        "status":            "ok",
        # IC
        "ic_mean":           row["ic_mean"],
        "ic_std":            row["ic_std"],
        "icir":              row["icir"],
        "ic_positive_ratio": row["ic_positive_ratio"],
        "ic_t_stat":         row["t_stat"],
        "ic_p_value":        row["p_value"],
        "ic_n_obs":          row["n_obs"],
        # Turnover
        "avg_turnover":      round(avg_turnover, 4) if not np.isnan(avg_turnover) else np.nan,
        # Long-short portfolio
        "ls_annual_return":  ls_stats.get("annual_return", np.nan),
        "ls_sharpe":         ls_stats.get("sharpe", np.nan),
        "ls_max_drawdown":   ls_stats.get("max_drawdown", np.nan),
        "ls_calmar":         ls_stats.get("calmar", np.nan),
        "ls_win_rate":       ls_stats.get("win_rate", np.nan),
        # Stored for later analysis
        "_ic_series":        ic_series,
        "_bucket_nav":       ret_summary["bucket_nav"],
        "_ls_nav":           ret_summary["long_short_nav"],
    }
    return result


def run_batch_report(
    alphas: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    forward_period: int = 1,
    n_buckets: int = 5,
    save_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run evaluation on all factors and return a ranked summary DataFrame.

    Parameters
    ----------
    alphas   : {alpha_name: factor_matrix (dates × stocks)}
    returns  : returns matrix (dates × stocks)
    forward_period : holding period in days
    n_buckets : number of quantile buckets
    save_dir  : if provided, save summary CSV and per-factor parquets here
    verbose   : print progress

    Returns
    -------
    summary_df : DataFrame sorted by |ICIR|, one row per factor
    """
    n = len(alphas)
    results = []

    for i, (name, factor) in enumerate(alphas.items(), 1):
        if verbose:
            print(f"[{i:3d}/{n}] {name}", end=" ... ")
        try:
            result = run_single_factor(
                name, factor, returns,
                forward_period=forward_period,
                n_buckets=n_buckets,
                verbose=False,
            )
            results.append(result)
            if verbose:
                status = result.get("status", "?")
                if status == "ok":
                    print(f"IC={result['ic_mean']:+.4f}  ICIR={result['icir']:+.4f}  Sharpe={result['ls_sharpe']:+.3f}")
                else:
                    print(status)
        except Exception as e:
            results.append({"name": name, "status": f"error: {e}"})
            if verbose:
                print(f"ERROR: {e}")

    # Build summary table (exclude internal Series/DataFrames)
    summary_cols = [
        "name", "status",
        "ic_mean", "ic_std", "icir", "ic_positive_ratio",
        "ic_t_stat", "ic_p_value", "ic_n_obs",
        "avg_turnover",
        "ls_annual_return", "ls_sharpe", "ls_max_drawdown",
        "ls_calmar", "ls_win_rate",
    ]
    summary_rows = []
    for r in results:
        summary_rows.append({k: r.get(k, np.nan) for k in summary_cols})

    summary_df = pd.DataFrame(summary_rows)
    ok_mask = summary_df["status"] == "ok"

    # Sort by abs(ICIR) descending
    if ok_mask.any():
        summary_df.loc[ok_mask, "_abs_icir"] = summary_df.loc[ok_mask, "icir"].abs()
        summary_df = pd.concat([
            summary_df[ok_mask].sort_values("_abs_icir", ascending=False).drop(columns="_abs_icir"),
            summary_df[~ok_mask],
        ])

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save summary CSV
        summary_df.to_csv(save_dir / "factor_summary.csv", index=False)

        # Save per-factor detail
        detail_dir = save_dir / "factor_detail"
        detail_dir.mkdir(exist_ok=True)
        for r in results:
            if r.get("status") != "ok":
                continue
            name = r["name"]
            r["_ic_series"].to_frame().to_parquet(detail_dir / f"{name}_ic.parquet")
            r["_bucket_nav"].to_parquet(detail_dir / f"{name}_bucket_nav.parquet")
            r["_ls_nav"].to_frame().to_parquet(detail_dir / f"{name}_ls_nav.parquet")

        print(f"\nReport saved to {save_dir}")

    return summary_df


def compute_factor_correlation(
    alphas: dict[str, pd.DataFrame],
    method: str = "rank",
) -> pd.DataFrame:
    """
    Compute pairwise correlation between alpha factors.

    For each pair of factors, compute the average cross-sectional
    Spearman correlation (i.e., rank each factor's cross-section,
    then correlate the rank vectors across dates).

    High correlation (>0.7) suggests redundant factors.

    Returns correlation matrix DataFrame.
    """
    # Convert each factor to daily rank vector (cross-sectional)
    ranked = {}
    for name, factor in alphas.items():
        r = factor.rank(axis=1, pct=True, na_option="keep")
        ranked[name] = r

    names = list(ranked.keys())
    n = len(names)
    corr_matrix = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            a = ranked[names[i]]
            b = ranked[names[j]]

            common_dates = a.index.intersection(b.index)
            daily_corrs = []
            for date in common_dates:
                fa = a.loc[date].dropna()
                fb = b.loc[date].dropna()
                common_stocks = fa.index.intersection(fb.index)
                if len(common_stocks) < 10:
                    continue
                c = fa.loc[common_stocks].corr(fb.loc[common_stocks], method="spearman")
                if not np.isnan(c):
                    daily_corrs.append(c)

            avg_corr = np.mean(daily_corrs) if daily_corrs else np.nan
            corr_matrix[i, j] = avg_corr
            corr_matrix[j, i] = avg_corr

    return pd.DataFrame(corr_matrix, index=names, columns=names)


def print_top_factors(summary_df: pd.DataFrame, n: int = 20):
    """Print top N factors ranked by |ICIR|."""
    ok = summary_df[summary_df["status"] == "ok"].head(n)
    display_cols = ["name", "ic_mean", "icir", "ic_positive_ratio",
                    "avg_turnover", "ls_sharpe", "ls_max_drawdown"]
    print(f"\n{'='*70}")
    print(f"TOP {n} FACTORS BY |ICIR|")
    print(f"{'='*70}")
    print(ok[display_cols].to_string(index=False))
