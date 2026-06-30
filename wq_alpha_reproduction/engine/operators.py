"""
WQ Brain operator implementations.

All operators accept and return DataFrames of shape (dates, stocks).
This is the core execution primitive — the executor injects these into
the eval() namespace so WQ expression strings run without modification.

Operator categories:
  Cross-sectional : rank, indneutralize
  Time-series     : ts_sum, ts_mean, ts_std, ts_max, ts_min, ts_rank, ts_skewness, ts_kurtosis
  Difference      : delta, delay
  Decay           : decay_linear
  Correlation     : correlation, covariance
  Math            : log, abs, sign, signedpower, clip, min, max, scale
"""

import builtins
import numpy as np
import pandas as pd
from typing import Union

Matrix = pd.DataFrame   # type alias: shape (dates, stocks)
Scalar = Union[int, float]

# Keep references to Python builtins before any shadowing
_builtin_max = builtins.max
_builtin_min = builtins.min
_builtin_abs = builtins.abs


# ---------------------------------------------------------------------------
# Cross-sectional operators
# ---------------------------------------------------------------------------

def rank(x: Matrix) -> Matrix:
    """
    Cross-sectional percentile rank across stocks on each date.
    Output range: [0, 1], NaNs ignored.
    """
    return x.rank(axis=1, pct=True, na_option="keep")


def indneutralize(x: Matrix, groupby: Matrix) -> Matrix:
    """
    Industry-neutralize x: subtract the cross-sectional mean within each
    industry group on each date.

    groupby: string matrix of same shape as x, containing industry labels.
    """
    result = x.copy()
    for date in x.index:
        row = x.loc[date]
        grp = groupby.loc[date]
        neutralized = row.copy()
        for ind in grp.unique():
            mask = grp == ind
            group_vals = row[mask]
            group_mean = group_vals.mean()
            neutralized[mask] = group_vals - group_mean
        result.loc[date] = neutralized
    return result


def scale(x: Matrix, a: Scalar = 1) -> Matrix:
    """
    Cross-sectional rescale so that sum(abs(x)) = a on each date.
    Used to normalise a raw alpha to unit L1-norm.
    """
    abs_sum = x.abs().sum(axis=1).replace(0, np.nan)
    return x.div(abs_sum, axis=0) * a


# ---------------------------------------------------------------------------
# Time-series operators
# ---------------------------------------------------------------------------

def ts_sum(x: Matrix, d: int) -> Matrix:
    """Rolling sum over the past d periods (inclusive)."""
    return x.rolling(window=d, min_periods=_builtin_max(1, d // 2)).sum()


def ts_mean(x: Matrix, d: int) -> Matrix:
    """Rolling mean over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(1, d // 2)).mean()


def ts_std(x: Matrix, d: int) -> Matrix:
    """Rolling standard deviation over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(2, d // 2)).std()


def ts_max(x: Matrix, d: int) -> Matrix:
    """Rolling maximum over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(1, d // 2)).max()


def ts_min(x: Matrix, d: int) -> Matrix:
    """Rolling minimum over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(1, d // 2)).min()


def ts_rank(x: Matrix, d: int) -> Matrix:
    """
    Time-series rank of the current value within the past d periods.
    Output range: [0, 1].
    """
    def _rank_last(arr):
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return np.nan
        return (valid < valid[-1]).sum() / (len(valid) - 1) if len(valid) > 1 else 0.5

    return x.rolling(window=d, min_periods=_builtin_max(2, d // 2)).apply(
        _rank_last, raw=True
    )


def ts_skewness(x: Matrix, d: int) -> Matrix:
    """Rolling skewness over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(3, d // 2)).skew()


def ts_kurtosis(x: Matrix, d: int) -> Matrix:
    """Rolling excess kurtosis over the past d periods."""
    return x.rolling(window=d, min_periods=_builtin_max(4, d // 2)).kurt()


def ts_zscore(x: Matrix, d: int) -> Matrix:
    """Rolling z-score: (x - rolling_mean) / rolling_std."""
    mu = ts_mean(x, d)
    sigma = ts_std(x, d)
    return (x - mu) / sigma.replace(0, np.nan)


# ---------------------------------------------------------------------------
# Difference / lag operators
# ---------------------------------------------------------------------------

def delta(x: Matrix, d: int) -> Matrix:
    """
    First-order difference: x(t) - x(t - d).
    Equivalent to WQ Brain delta(x, d).
    """
    return x.diff(d)


def delay(x: Matrix, d: int) -> Matrix:
    """
    Lag operator: return value d periods ago.
    Equivalent to WQ Brain delay(x, d).
    """
    return x.shift(d)


# ---------------------------------------------------------------------------
# Decay operators
# ---------------------------------------------------------------------------

def decay_linear(x: Matrix, d: int) -> Matrix:
    """
    Linearly weighted moving average with weights [1, 2, ..., d] (oldest → newest).
    Normalised so weights sum to 1.
    """
    def _wma(arr):
        # arr length equals actual window size (may be < d for early rows)
        n = len(arr)
        w = np.arange(1, n + 1, dtype=float)
        w /= w.sum()
        valid_mask = ~np.isnan(arr)
        if valid_mask.sum() < _builtin_max(1, n // 2):
            return np.nan
        arr_filled = np.where(valid_mask, arr, 0.0)
        return np.dot(arr_filled, w)

    return x.rolling(window=d, min_periods=_builtin_max(1, d // 2)).apply(
        _wma, raw=True
    )


def decay_exp(x: Matrix, f: float, d: int) -> Matrix:
    """
    Exponentially weighted moving average with decay factor f per period.
    Implemented via pandas ewm for efficiency.
    """
    return x.ewm(alpha=1 - f, min_periods=_builtin_max(1, d // 2)).mean()


# ---------------------------------------------------------------------------
# Correlation / covariance operators
# ---------------------------------------------------------------------------

def correlation(x: Matrix, y: Matrix, d: int) -> Matrix:
    """
    Rolling Pearson correlation between x and y over d periods,
    computed stock-by-stock (time-series correlation).

    Returns matrix of same shape.
    """
    result = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for col in x.columns:
        if col in y.columns:
            result[col] = x[col].rolling(window=d, min_periods=_builtin_max(2, d // 2)).corr(y[col])
    return result


def covariance(x: Matrix, y: Matrix, d: int) -> Matrix:
    """Rolling covariance between x and y over d periods."""
    result = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for col in x.columns:
        if col in y.columns:
            result[col] = x[col].rolling(window=d, min_periods=_builtin_max(2, d // 2)).cov(y[col])
    return result


# ---------------------------------------------------------------------------
# Math / utility operators
# ---------------------------------------------------------------------------

def log(x: Matrix) -> Matrix:
    """Natural log. Sets non-positive values to NaN."""
    return np.log(x.where(x > 0))


def abs(x: Matrix) -> Matrix:
    """Element-wise absolute value."""
    return x.abs()


def sign(x: Matrix) -> Matrix:
    """Element-wise sign: -1, 0, or +1."""
    return np.sign(x)


def signedpower(x: Matrix, e: Scalar) -> Matrix:
    """
    sign(x) * |x|^e
    Preserves sign while applying power, avoiding complex numbers.
    """
    return np.sign(x) * (x.abs() ** e)


def clip(x: Matrix, lo: Scalar = -np.inf, hi: Scalar = np.inf) -> Matrix:
    """Clip values to [lo, hi]."""
    return x.clip(lower=lo, upper=hi)


def min(x: Matrix, y: Union[Matrix, Scalar]) -> Matrix:
    """Element-wise minimum of x and y."""
    if isinstance(y, pd.DataFrame):
        return x.where(x <= y, y)
    return x.clip(upper=y)


def max(x: Matrix, y: Union[Matrix, Scalar]) -> Matrix:
    """Element-wise maximum of x and y."""
    if isinstance(y, pd.DataFrame):
        return x.where(x >= y, y)
    return x.clip(lower=y)


def if_else(condition: Matrix, true_val: Union[Matrix, Scalar],
            false_val: Union[Matrix, Scalar]) -> Matrix:
    """Ternary: where condition is True return true_val, else false_val."""
    return true_val.where(condition, false_val) if isinstance(true_val, pd.DataFrame) \
        else condition.apply(lambda col: col.map({True: true_val, False: false_val}))


# ---------------------------------------------------------------------------
# Operator namespace (injected into executor eval context)
# ---------------------------------------------------------------------------

OPERATOR_NAMESPACE = {
    # cross-sectional
    "rank":          rank,
    "indneutralize": indneutralize,
    "scale":         scale,
    # time-series
    "ts_sum":        ts_sum,
    "ts_mean":       ts_mean,
    "ts_std":        ts_std,
    "ts_max":        ts_max,
    "ts_min":        ts_min,
    "ts_rank":       ts_rank,
    "ts_skewness":   ts_skewness,
    "ts_kurtosis":   ts_kurtosis,
    "ts_zscore":     ts_zscore,
    # diff / lag
    "delta":         delta,
    "delay":         delay,
    # decay
    "decay_linear":  decay_linear,
    "decay_exp":     decay_exp,
    # correlation
    "correlation":   correlation,
    "covariance":    covariance,
    # math
    "log":           log,
    "abs":           abs,
    "sign":          sign,
    "signedpower":   signedpower,
    "clip":          clip,
    "min":           min,
    "max":           max,
    "if_else":       if_else,
    # numpy constants (safe subset)
    "nan":           np.nan,
    "inf":           np.inf,
}
