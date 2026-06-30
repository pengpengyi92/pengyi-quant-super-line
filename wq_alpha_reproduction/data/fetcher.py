"""
Data fetchers for A-shares (Tushare) and US equities (yfinance).

Each fetcher returns a dict of raw DataFrames keyed by field name.
Downstream preprocessor.py converts these into standard (dates × stocks) matrices.
"""

import os
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

RAW_DATA_DIR = Path(__file__).parent.parent / "raw_data"
RAW_DATA_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# A-shares: Tushare
# ---------------------------------------------------------------------------

class TushareFetcher:
    """
    Fetch A-share daily data from Tushare Pro API.

    Fields fetched:
      daily      -> open, high, low, close, vol, amount
      daily_basic-> vwap, total_mv (cap), pe_ttm, pb
      adj_factor -> post-adjustment factor (for back-adjusted close)

    Usage:
        fetcher = TushareFetcher(token="your_token")
        df = fetcher.fetch_all(start="20200101", end="20241231",
                               universe="hs300")  # or "zz500", "all"
    """

    UNIVERSE_INDEX = {
        "hs300": "000300.SH",
        "zz500": "000905.SH",
        "zz1000": "000852.SH",
    }

    def __init__(self, token: Optional[str] = None):
        import tushare as ts
        token = token or os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            raise ValueError("Tushare token required. Pass token= or set TUSHARE_TOKEN env var.")
        ts.set_token(token)
        self.pro = ts.pro_api()

    def get_universe(self, universe: str = "hs300") -> list[str]:
        """Return list of ts_code strings for a given index universe."""
        if universe == "all":
            df = self.pro.stock_basic(exchange="", list_status="L",
                                      fields="ts_code")
            return df["ts_code"].tolist()

        index_code = self.UNIVERSE_INDEX.get(universe)
        if index_code is None:
            raise ValueError(f"Unknown universe: {universe}. "
                             f"Choose from {list(self.UNIVERSE_INDEX)} or 'all'.")

        df = self.pro.index_weight(index_code=index_code,
                                   fields="con_code")
        return df["con_code"].unique().tolist()

    def fetch_daily(self, ts_codes: list[str], start: str, end: str,
                    adj: str = "hfq") -> pd.DataFrame:
        """
        Fetch OHLCV + daily_basic in bulk using Tushare's multi-code interface.
        Returns long-format DataFrame with columns:
            ts_code, trade_date, open, high, low, close, vol, amount,
            vwap, total_mv, pe_ttm, pb
        """
        all_daily = []
        all_basic = []

        # Tushare limits ~5000 rows per call; batch by stock
        for code in ts_codes:
            try:
                d = self.pro.daily(ts_code=code, start_date=start, end_date=end,
                                   fields="ts_code,trade_date,open,high,low,close,vol,amount")
                b = self.pro.daily_basic(ts_code=code, start_date=start, end_date=end,
                                         fields="ts_code,trade_date,vwap,total_mv,pe_ttm,pb")
                all_daily.append(d)
                all_basic.append(b)
            except Exception as e:
                print(f"Warning: failed to fetch {code}: {e}")
            time.sleep(0.05)  # Tushare rate limit

        daily = pd.concat(all_daily, ignore_index=True)
        basic = pd.concat(all_basic, ignore_index=True)
        merged = daily.merge(basic, on=["ts_code", "trade_date"], how="left")
        merged["trade_date"] = pd.to_datetime(merged["trade_date"])
        return merged.sort_values(["trade_date", "ts_code"]).reset_index(drop=True)

    def fetch_adj_factor(self, ts_codes: list[str], start: str, end: str) -> pd.DataFrame:
        """Fetch post-adjustment (后复权) factors for back-adjusted close price."""
        frames = []
        for code in ts_codes:
            try:
                df = self.pro.adj_factor(ts_code=code, start_date=start, end_date=end)
                frames.append(df)
            except Exception as e:
                print(f"Warning: adj_factor failed for {code}: {e}")
            time.sleep(0.05)
        result = pd.concat(frames, ignore_index=True)
        result["trade_date"] = pd.to_datetime(result["trade_date"])
        return result

    def fetch_industry(self, ts_codes: list[str]) -> pd.DataFrame:
        """
        Fetch Shenwan Level-1 industry classification.
        Returns DataFrame: ts_code, industry_name
        """
        df = self.pro.stock_basic(exchange="", list_status="L",
                                  fields="ts_code,industry")
        df = df[df["ts_code"].isin(ts_codes)].copy()
        df = df.rename(columns={"industry": "industry_name"})
        return df

    def fetch_and_save(self, start: str, end: str, universe: str = "hs300",
                       save_dir: Optional[Path] = None) -> Path:
        """
        Full pipeline: fetch universe → daily data → adj factor → industry.
        Saves to parquet files. Returns save directory path.
        """
        save_dir = save_dir or RAW_DATA_DIR / f"ashares_{universe}_{start}_{end}"
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"Fetching universe: {universe}")
        codes = self.get_universe(universe)
        print(f"  {len(codes)} stocks")

        print("Fetching daily OHLCV + basic...")
        daily = self.fetch_daily(codes, start, end)
        daily.to_parquet(save_dir / "daily.parquet", index=False)

        print("Fetching adjustment factors...")
        adj = self.fetch_adj_factor(codes, start, end)
        adj.to_parquet(save_dir / "adj_factor.parquet", index=False)

        print("Fetching industry classification...")
        industry = self.fetch_industry(codes)
        industry.to_parquet(save_dir / "industry.parquet", index=False)

        print(f"Saved to {save_dir}")
        return save_dir


# ---------------------------------------------------------------------------
# US Equities: yfinance
# ---------------------------------------------------------------------------

class YFinanceFetcher:
    """
    Fetch US equity daily data from Yahoo Finance via yfinance.

    Fields fetched: Open, High, Low, Close, Volume, Adj Close

    Usage:
        fetcher = YFinanceFetcher()
        df = fetcher.fetch_sp500(start="2020-01-01", end="2024-12-31")
    """

    SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    def get_sp500_tickers(self) -> list[str]:
        """Scrape S&P 500 constituent tickers from Wikipedia."""
        tables = pd.read_html(self.SP500_URL)
        tickers = tables[0]["Symbol"].tolist()
        # Clean up: replace dots with dashes (e.g., BRK.B -> BRK-B)
        return [t.replace(".", "-") for t in tickers]

    def fetch_daily(self, tickers: list[str], start: str, end: str,
                    batch_size: int = 100) -> pd.DataFrame:
        """
        Fetch OHLCV for a list of tickers.
        Returns long-format DataFrame:
            ticker, date, open, high, low, close, adj_close, volume
        """
        import yfinance as yf

        all_frames = []
        for i in range(0, len(tickers), batch_size):
            batch = tickers[i: i + batch_size]
            print(f"  Downloading batch {i//batch_size + 1} ({len(batch)} tickers)...")
            try:
                raw = yf.download(batch, start=start, end=end,
                                  auto_adjust=False, progress=False)
                # yf returns MultiIndex columns: (field, ticker)
                frames = []
                for ticker in batch:
                    try:
                        df = pd.DataFrame({
                            "open":      raw["Open"][ticker],
                            "high":      raw["High"][ticker],
                            "low":       raw["Low"][ticker],
                            "close":     raw["Close"][ticker],
                            "adj_close": raw["Adj Close"][ticker],
                            "volume":    raw["Volume"][ticker],
                        })
                        df["ticker"] = ticker
                        df.index.name = "date"
                        df = df.reset_index()
                        frames.append(df)
                    except KeyError:
                        pass
                all_frames.extend(frames)
            except Exception as e:
                print(f"  Warning: batch failed: {e}")

        result = pd.concat(all_frames, ignore_index=True)
        result["date"] = pd.to_datetime(result["date"])
        return result.sort_values(["date", "ticker"]).reset_index(drop=True)

    def fetch_sp500(self, start: str, end: str,
                    save_dir: Optional[Path] = None) -> Path:
        """
        Full pipeline: get S&P 500 tickers → fetch daily data.
        Saves to parquet. Returns save directory path.
        """
        save_dir = save_dir or RAW_DATA_DIR / f"usequity_sp500_{start}_{end}"
        save_dir.mkdir(parents=True, exist_ok=True)

        print("Fetching S&P 500 tickers...")
        tickers = self.get_sp500_tickers()
        print(f"  {len(tickers)} tickers")

        print("Fetching daily OHLCV...")
        daily = self.fetch_daily(tickers, start, end)
        daily.to_parquet(save_dir / "daily.parquet", index=False)

        pd.DataFrame({"ticker": tickers}).to_parquet(
            save_dir / "tickers.parquet", index=False)

        print(f"Saved to {save_dir}")
        return save_dir

    def fetch_custom(self, tickers: list[str], start: str, end: str,
                     save_dir: Optional[Path] = None) -> Path:
        """Fetch a custom list of US tickers."""
        save_dir = save_dir or RAW_DATA_DIR / "usequity_custom"
        save_dir.mkdir(parents=True, exist_ok=True)

        daily = self.fetch_daily(tickers, start, end)
        daily.to_parquet(save_dir / "daily.parquet", index=False)
        print(f"Saved to {save_dir}")
        return save_dir
