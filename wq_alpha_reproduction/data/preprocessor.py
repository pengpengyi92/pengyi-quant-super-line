"""
Preprocessor: converts raw long-format DataFrames into standard WQ-style matrices.

Standard format: every field is a DataFrame with shape (dates, stocks).
  - Index  : sorted trading dates (datetime)
  - Columns: stock codes / tickers

All downstream operators and the executor consume this format.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

MATRIX_DIR = Path(__file__).parent.parent / "matrix_data"
MATRIX_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# A-shares (Tushare)
# ---------------------------------------------------------------------------

class ASharePreprocessor:
    """
    Build standard (dates × stocks) matrices from Tushare raw parquet files.

    Matrices produced:
        open, high, low, close (back-adjusted), vwap
        volume, amount
        returns          <- daily log returns of adj_close
        adv5/10/20/30/60 <- rolling average daily volume
        cap              <- total market cap (万元)
        pe_ttm, pb
        industry         <- string labels (used by indneutralize)
    """

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def load(self) -> dict[str, pd.DataFrame]:
        """Load raw parquet files and return as dict."""
        daily    = pd.read_parquet(self.raw_dir / "daily.parquet")
        adj      = pd.read_parquet(self.raw_dir / "adj_factor.parquet")
        industry = pd.read_parquet(self.raw_dir / "industry.parquet")
        return {"daily": daily, "adj": adj, "industry": industry}

    def _pivot(self, df: pd.DataFrame, date_col: str,
               stock_col: str, value_col: str) -> pd.DataFrame:
        """Pivot long → wide (dates × stocks)."""
        matrix = df.pivot_table(index=date_col, columns=stock_col,
                                values=value_col, aggfunc="last")
        matrix.index = pd.to_datetime(matrix.index)
        matrix.index.name = "date"
        matrix.columns.name = None
        return matrix.sort_index()

    def build(self, save: bool = True,
              save_dir: Optional[Path] = None) -> dict[str, pd.DataFrame]:
        """
        Full build pipeline.
        Returns dict of standard matrices keyed by field name.
        """
        raw = self.load()
        daily    = raw["daily"]
        adj_df   = raw["adj"]
        industry = raw["industry"]

        # --- Back-adjusted close price ---
        merged = daily.merge(adj_df, on=["ts_code", "trade_date"], how="left")
        merged["adj_factor"] = merged["adj_factor"].fillna(1.0)
        # Tushare 后复权: adj_close = close × adj_factor (normalised to earliest)
        # Normalise so that latest adj_factor = 1 (price level = current price)
        latest_adj = (merged.sort_values("trade_date")
                      .groupby("ts_code")["adj_factor"].last()
                      .rename("latest_adj"))
        merged = merged.merge(latest_adj, on="ts_code")
        merged["adj_factor_norm"] = merged["adj_factor"] / merged["latest_adj"]

        for col in ["open", "high", "low", "close"]:
            merged[f"{col}_adj"] = merged[col] * merged["adj_factor_norm"]

        # --- Pivot all fields ---
        date_col, stock_col = "trade_date", "ts_code"

        matrices: dict[str, pd.DataFrame] = {}

        for wq_name, src_col in [
            ("open",   "open_adj"),
            ("high",   "high_adj"),
            ("low",    "low_adj"),
            ("close",  "close_adj"),
            ("vwap",   "vwap"),
            ("volume", "vol"),
            ("amount", "amount"),
            ("cap",    "total_mv"),
            ("pe_ttm", "pe_ttm"),
            ("pb",     "pb"),
        ]:
            if src_col in merged.columns:
                matrices[wq_name] = self._pivot(merged, date_col, stock_col, src_col)

        # --- Returns (log return of adj close) ---
        matrices["returns"] = np.log(matrices["close"]).diff()

        # --- Average daily volume (adv) ---
        vol = matrices["volume"]
        for window in [5, 10, 20, 30, 60]:
            matrices[f"adv{window}"] = vol.rolling(window, min_periods=window // 2).mean()

        # --- Industry labels (string matrix, same shape) ---
        ind_map = industry.set_index("ts_code")["industry_name"].to_dict()
        stocks = matrices["close"].columns.tolist()
        dates  = matrices["close"].index.tolist()
        ind_series = pd.Series([ind_map.get(s, "Unknown") for s in stocks], index=stocks)
        matrices["industry"] = pd.DataFrame(
            np.tile(ind_series.values, (len(dates), 1)),
            index=dates, columns=stocks
        )

        if save:
            save_dir = save_dir or MATRIX_DIR / self.raw_dir.name
            save_dir.mkdir(parents=True, exist_ok=True)
            for name, mat in matrices.items():
                if mat.dtypes.iloc[0] == object:  # string matrix (industry)
                    mat.to_parquet(save_dir / f"{name}.parquet")
                else:
                    mat.astype("float32").to_parquet(save_dir / f"{name}.parquet")
            print(f"Matrices saved to {save_dir}")

        return matrices


# ---------------------------------------------------------------------------
# US Equities (yfinance)
# ---------------------------------------------------------------------------

class USEquityPreprocessor:
    """
    Build standard (dates × stocks) matrices from yfinance raw parquet files.

    Matrices produced:
        open, high, low, close (= adj_close), volume
        returns, adv5/10/20/30/60
    """

    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)

    def _pivot(self, df: pd.DataFrame, date_col: str,
               stock_col: str, value_col: str) -> pd.DataFrame:
        matrix = df.pivot_table(index=date_col, columns=stock_col,
                                values=value_col, aggfunc="last")
        matrix.index = pd.to_datetime(matrix.index)
        matrix.index.name = "date"
        matrix.columns.name = None
        return matrix.sort_index()

    def build(self, save: bool = True,
              save_dir: Optional[Path] = None) -> dict[str, pd.DataFrame]:
        daily = pd.read_parquet(self.raw_dir / "daily.parquet")

        date_col, stock_col = "date", "ticker"

        matrices: dict[str, pd.DataFrame] = {}

        for wq_name, src_col in [
            ("open",      "open"),
            ("high",      "high"),
            ("low",       "low"),
            ("close",     "adj_close"),   # use adj_close as canonical close
            ("volume",    "volume"),
        ]:
            matrices[wq_name] = self._pivot(daily, date_col, stock_col, src_col)

        matrices["returns"] = np.log(matrices["close"]).diff()

        vol = matrices["volume"]
        for window in [5, 10, 20, 30, 60]:
            matrices[f"adv{window}"] = vol.rolling(window, min_periods=window // 2).mean()

        # vwap approximation: (high + low + close) / 3
        matrices["vwap"] = (matrices["high"] + matrices["low"] + matrices["close"]) / 3

        if save:
            save_dir = save_dir or MATRIX_DIR / self.raw_dir.name
            save_dir.mkdir(parents=True, exist_ok=True)
            for name, mat in matrices.items():
                mat.astype("float32").to_parquet(save_dir / f"{name}.parquet")
            print(f"Matrices saved to {save_dir}")

        return matrices


# ---------------------------------------------------------------------------
# Matrix loader (used by executor and evaluation)
# ---------------------------------------------------------------------------

def load_matrices(matrix_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all parquet matrices from a directory into a dict."""
    matrix_dir = Path(matrix_dir)
    matrices = {}
    for f in sorted(matrix_dir.glob("*.parquet")):
        name = f.stem
        df = pd.read_parquet(f)
        df.index = pd.to_datetime(df.index)
        matrices[name] = df
    return matrices


def align_matrices(matrices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Align all matrices to the same (dates, stocks) grid.
    Fills gaps with NaN; does NOT forward-fill prices across suspension periods
    (leave that decision to the user).
    """
    # Find common dates and stocks across all numeric matrices
    numeric = {k: v for k, v in matrices.items() if v.dtypes.iloc[0] != object}
    all_dates  = sorted(set.intersection(*[set(v.index)  for v in numeric.values()]))
    all_stocks = sorted(set.intersection(*[set(v.columns) for v in numeric.values()]))

    aligned = {}
    for name, mat in matrices.items():
        aligned[name] = mat.reindex(index=all_dates, columns=all_stocks)
    return aligned
