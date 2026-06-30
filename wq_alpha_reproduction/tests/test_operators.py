"""
Unit tests for engine/operators.py.

Each test verifies that our Python implementation matches the expected
WQ Brain behavior on a small, hand-computable example.

Run with:
    cd wq_alpha_reproduction
    pytest tests/test_operators.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.operators import (
    rank, scale, indneutralize,
    ts_sum, ts_mean, ts_std, ts_max, ts_min, ts_rank,
    delta, delay,
    decay_linear,
    correlation, covariance,
    log, abs, sign, signedpower, clip, min, max,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_matrix(data: dict, dates=None) -> pd.DataFrame:
    """Build a (dates × stocks) DataFrame from a plain dict."""
    n = len(next(iter(data.values())))
    idx = dates or pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(data, index=idx)


def assert_close(result: pd.DataFrame, expected: pd.DataFrame,
                 rtol=1e-5, atol=1e-6):
    pd.testing.assert_frame_equal(
        result.round(8), expected.round(8),
        check_exact=False, rtol=rtol, atol=atol,
        check_names=False,
    )


# ---------------------------------------------------------------------------
# Cross-sectional: rank
# ---------------------------------------------------------------------------

class TestRank:
    def test_basic_ordering(self):
        """Lowest value → 0, highest → 1 (pct rank, 3 stocks)."""
        x = make_matrix({"A": [1.0], "B": [2.0], "C": [3.0]})
        r = rank(x)
        assert r.iloc[0]["A"] < r.iloc[0]["B"] < r.iloc[0]["C"]

    def test_pct_range(self):
        """All values must be in (0, 1]."""
        x = make_matrix({"A": [1.0, 4.0], "B": [2.0, 3.0], "C": [3.0, 2.0]})
        r = rank(x)
        assert ((r >= 0) & (r <= 1)).all().all()

    def test_nan_propagation(self):
        """NaN stocks stay NaN after rank."""
        x = make_matrix({"A": [1.0], "B": [np.nan], "C": [3.0]})
        r = rank(x)
        assert np.isnan(r.iloc[0]["B"])
        assert not np.isnan(r.iloc[0]["A"])

    def test_tied_values(self):
        """Tied values receive the same rank."""
        x = make_matrix({"A": [2.0], "B": [2.0], "C": [2.0]})
        r = rank(x)
        assert r.iloc[0]["A"] == r.iloc[0]["B"] == r.iloc[0]["C"]


# ---------------------------------------------------------------------------
# Cross-sectional: scale
# ---------------------------------------------------------------------------

class TestScale:
    def test_unit_l1_norm(self):
        """After scale(x, 1), sum(abs(x)) == 1 on each row."""
        x = make_matrix({"A": [3.0, -2.0], "B": [-1.0, 4.0], "C": [2.0, -1.0]})
        s = scale(x, a=1)
        row_sums = s.abs().sum(axis=1)
        np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-6)

    def test_scale_factor(self):
        """scale(x, a=2) should give sum(abs) == 2."""
        x = make_matrix({"A": [1.0], "B": [2.0], "C": [-3.0]})
        s = scale(x, a=2)
        np.testing.assert_allclose(s.abs().sum(axis=1).values, 2.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Time-series: ts_sum
# ---------------------------------------------------------------------------

class TestTsSum:
    def test_window_2(self):
        """ts_sum over 2 periods: each row = current + previous."""
        x = make_matrix({"A": [1.0, 2.0, 3.0, 4.0]})
        result = ts_sum(x, d=2)
        expected = make_matrix({"A": [1.0, 3.0, 5.0, 7.0]})
        assert_close(result, expected)

    def test_window_larger_than_data(self):
        """When window > available rows, partial results based on min_periods."""
        x = make_matrix({"A": [1.0, 2.0]})
        result = ts_sum(x, d=5)
        # min_periods = max(1, 5//2) = 2
        # row 0: only 1 obs < 2 min_periods → NaN
        # row 1: 2 obs >= 2 min_periods → 1 + 2 = 3
        assert np.isnan(result.iloc[0]["A"])
        np.testing.assert_allclose(result.iloc[1]["A"], 3.0, atol=1e-6)

    def test_multi_stock(self):
        x = make_matrix({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]})
        result = ts_sum(x, d=3)
        np.testing.assert_allclose(result.iloc[2]["A"], 6.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[2]["B"], 60.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Time-series: ts_mean
# ---------------------------------------------------------------------------

class TestTsMean:
    def test_simple_average(self):
        x = make_matrix({"A": [2.0, 4.0, 6.0]})
        result = ts_mean(x, d=3)
        np.testing.assert_allclose(result.iloc[2]["A"], 4.0, atol=1e-6)

    def test_rolling_window(self):
        x = make_matrix({"A": [1.0, 3.0, 5.0, 7.0]})
        result = ts_mean(x, d=2)
        np.testing.assert_allclose(result.iloc[1]["A"], 2.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[2]["A"], 4.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Time-series: ts_std
# ---------------------------------------------------------------------------

class TestTsStd:
    def test_constant_series(self):
        """Constant series has std = 0."""
        x = make_matrix({"A": [5.0, 5.0, 5.0, 5.0]})
        result = ts_std(x, d=3)
        np.testing.assert_allclose(result.iloc[3]["A"], 0.0, atol=1e-6)

    def test_known_std(self):
        """[1, 3] has sample std = sqrt(2)."""
        x = make_matrix({"A": [1.0, 3.0]})
        result = ts_std(x, d=2)
        np.testing.assert_allclose(result.iloc[1]["A"], np.sqrt(2), atol=1e-6)


# ---------------------------------------------------------------------------
# Time-series: ts_max / ts_min
# ---------------------------------------------------------------------------

class TestTsMaxMin:
    def test_ts_max(self):
        x = make_matrix({"A": [1.0, 5.0, 3.0, 2.0]})
        result = ts_max(x, d=3)
        np.testing.assert_allclose(result.iloc[2]["A"], 5.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[3]["A"], 5.0, atol=1e-6)

    def test_ts_min(self):
        x = make_matrix({"A": [5.0, 1.0, 3.0, 4.0]})
        result = ts_min(x, d=3)
        np.testing.assert_allclose(result.iloc[2]["A"], 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Time-series: ts_rank
# ---------------------------------------------------------------------------

class TestTsRank:
    def test_current_is_max(self):
        """When the last value is the largest, ts_rank should be 1.0."""
        x = make_matrix({"A": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result = ts_rank(x, d=5)
        np.testing.assert_allclose(result.iloc[4]["A"], 1.0, atol=1e-5)

    def test_current_is_min(self):
        """When the last value is the smallest, ts_rank should be 0.0."""
        x = make_matrix({"A": [5.0, 4.0, 3.0, 2.0, 1.0]})
        result = ts_rank(x, d=5)
        np.testing.assert_allclose(result.iloc[4]["A"], 0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Difference: delta
# ---------------------------------------------------------------------------

class TestDelta:
    def test_d1(self):
        """delta(x, 1) == x - x.shift(1)."""
        x = make_matrix({"A": [10.0, 12.0, 9.0, 15.0]})
        result = delta(x, 1)
        np.testing.assert_allclose(result.iloc[1]["A"],  2.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[2]["A"], -3.0, atol=1e-6)

    def test_d2(self):
        """delta(x, 2) == x - x.shift(2)."""
        x = make_matrix({"A": [1.0, 2.0, 4.0, 8.0]})
        result = delta(x, 2)
        np.testing.assert_allclose(result.iloc[2]["A"], 3.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[3]["A"], 6.0, atol=1e-6)

    def test_first_row_nan(self):
        """First d rows must be NaN."""
        x = make_matrix({"A": [1.0, 2.0, 3.0]})
        result = delta(x, 1)
        assert np.isnan(result.iloc[0]["A"])


# ---------------------------------------------------------------------------
# Difference: delay
# ---------------------------------------------------------------------------

class TestDelay:
    def test_shift(self):
        """delay(x, 2) should give x shifted down by 2 rows."""
        x = make_matrix({"A": [1.0, 2.0, 3.0, 4.0]})
        result = delay(x, 2)
        np.testing.assert_allclose(result.iloc[2]["A"], 1.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[3]["A"], 2.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Decay: decay_linear
# ---------------------------------------------------------------------------

class TestDecayLinear:
    def test_weights_sum_to_1(self):
        """For constant x=1, output should be 1 (weighted avg of 1s)."""
        x = make_matrix({"A": [1.0] * 5})
        result = decay_linear(x, d=3)
        np.testing.assert_allclose(result.iloc[4]["A"], 1.0, atol=1e-6)

    def test_recency_bias(self):
        """
        For x = [0, 0, 1] and d=3, weights = [1/6, 2/6, 3/6].
        Result = 0*(1/6) + 0*(2/6) + 1*(3/6) = 0.5
        """
        x = make_matrix({"A": [0.0, 0.0, 1.0]})
        result = decay_linear(x, d=3)
        np.testing.assert_allclose(result.iloc[2]["A"], 0.5, atol=1e-6)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

class TestCorrelation:
    def test_perfect_positive(self):
        """Perfectly correlated series → correlation = 1."""
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        x = make_matrix({"A": vals})
        y = make_matrix({"A": [v * 2 for v in vals]})
        result = correlation(x, y, d=5)
        np.testing.assert_allclose(result.iloc[4]["A"], 1.0, atol=1e-5)

    def test_perfect_negative(self):
        """Perfectly anti-correlated series → correlation = -1."""
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        x = make_matrix({"A": vals})
        y = make_matrix({"A": [-v for v in vals]})
        result = correlation(x, y, d=5)
        np.testing.assert_allclose(result.iloc[4]["A"], -1.0, atol=1e-5)

    def test_range(self):
        """Correlation must be in [-1, 1]."""
        np.random.seed(42)
        data = np.random.randn(20)
        x = make_matrix({"A": data})
        y = make_matrix({"A": np.random.randn(20)})
        result = correlation(x, y, d=10).dropna()
        assert (result.abs() <= 1.0 + 1e-6).all().all()


# ---------------------------------------------------------------------------
# Math operators
# ---------------------------------------------------------------------------

class TestMathOperators:
    def test_log_positive(self):
        x = make_matrix({"A": [np.e, np.e**2]})
        result = log(x)
        np.testing.assert_allclose(result.iloc[0]["A"], 1.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[1]["A"], 2.0, atol=1e-6)

    def test_log_nonpositive_is_nan(self):
        x = make_matrix({"A": [0.0, -1.0, 1.0]})
        result = log(x)
        assert np.isnan(result.iloc[0]["A"])
        assert np.isnan(result.iloc[1]["A"])
        assert not np.isnan(result.iloc[2]["A"])

    def test_abs(self):
        x = make_matrix({"A": [-3.0, 0.0, 4.0]})
        result = abs(x)
        np.testing.assert_allclose(result.values.flatten(), [3.0, 0.0, 4.0], atol=1e-6)

    def test_sign(self):
        x = make_matrix({"A": [-5.0], "B": [0.0], "C": [3.0]})
        result = sign(x)
        np.testing.assert_allclose(result.iloc[0]["A"], -1.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[0]["B"],  0.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[0]["C"],  1.0, atol=1e-6)

    def test_signedpower(self):
        """signedpower(-2, 3) = -8, signedpower(3, 2) = 9."""
        x = make_matrix({"A": [-2.0], "B": [3.0]})
        result = signedpower(x, 3)
        np.testing.assert_allclose(result.iloc[0]["A"], -8.0, atol=1e-6)
        np.testing.assert_allclose(result.iloc[0]["B"], 27.0, atol=1e-6)

    def test_signedpower_preserves_sign(self):
        """signedpower should never flip sign."""
        x = make_matrix({"A": [-4.0]})
        result = signedpower(x, 0.5)
        assert result.iloc[0]["A"] < 0

    def test_clip(self):
        x = make_matrix({"A": [-5.0, 0.0, 5.0, 10.0]})
        result = clip(x, lo=-3.0, hi=4.0)
        np.testing.assert_allclose(
            result["A"].values, [-3.0, 0.0, 4.0, 4.0], atol=1e-6
        )

    def test_min_scalar(self):
        x = make_matrix({"A": [1.0, 5.0, 3.0]})
        result = min(x, 4.0)
        np.testing.assert_allclose(result["A"].values, [1.0, 4.0, 3.0], atol=1e-6)

    def test_max_scalar(self):
        x = make_matrix({"A": [1.0, 5.0, 3.0]})
        result = max(x, 2.0)
        np.testing.assert_allclose(result["A"].values, [2.0, 5.0, 3.0], atol=1e-6)


# ---------------------------------------------------------------------------
# Integration: compound expression
# ---------------------------------------------------------------------------

class TestCompoundExpression:
    def test_rank_delta(self):
        """
        rank(-1 * delta(close, 1)):
        Stocks that fell the most should rank highest (contrarian signal).
        """
        close = make_matrix({
            "A": [10.0, 8.0],   # fell 2
            "B": [10.0, 9.5],   # fell 0.5
            "C": [10.0, 11.0],  # rose 1
        })
        result = rank(-1 * delta(close, 1))
        # On day 1: delta = [-2, -0.5, 1], so -delta = [2, 0.5, -1]
        # rank: A should be highest (most negative delta → most contrarian)
        assert result.iloc[1]["A"] > result.iloc[1]["B"] > result.iloc[1]["C"]

    def test_ts_sum_over_adv(self):
        """ts_sum(adv20, 5) / close: a valid WQ-style expression."""
        np.random.seed(0)
        n = 30
        close = make_matrix({"A": np.random.uniform(100, 200, n),
                              "B": np.random.uniform(50, 100, n)})
        volume = make_matrix({"A": np.random.uniform(1e6, 2e6, n),
                               "B": np.random.uniform(5e5, 1e6, n)})
        from engine.operators import ts_mean
        adv20 = ts_mean(volume, 20)
        result = ts_sum(adv20, 5) / close
        # After warmup (25 rows), result should be finite
        valid = result.iloc[25:]
        assert valid.notna().all().all()
