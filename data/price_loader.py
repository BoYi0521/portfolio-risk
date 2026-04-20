"""
data/price_loader.py

Fetches and caches historical stock price data from Yahoo Finance.
Returns adjusted daily returns ready for downstream risk calculations.
"""
import os
import hashlib
import logging
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

import config

logger = logging.getLogger(__name__)


class PriceLoader:
    """
    Loads historical daily OHLCV data for a list of tickers.
    Caches results as parquet files. Returns adjusted close and daily returns.
    """

    def __init__(self, cache_dir: str = config.PRICE_CACHE_DIR):
        """
        Args:
            cache_dir: Directory for parquet cache files.
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch(
        self,
        tickers: list[str],
        start: str = config.DEFAULT_START_DATE,
        end: Optional[str] = config.DEFAULT_END_DATE,
    ) -> pd.DataFrame:
        """
        Fetch adjusted close prices for given tickers.

        Args:
            tickers: List of ticker symbols, e.g. ["AAPL", "MSFT"]
            start:   Start date string "YYYY-MM-DD"
            end:     End date string "YYYY-MM-DD", or None for today

        Returns:
            DataFrame of shape (trading_days, n_tickers), columns = tickers,
            values = adjusted close prices.

        Raises:
            ValueError: If any ticker returns empty data from Yahoo Finance.
        """
        end_str = end if end is not None else datetime.now().strftime("%Y-%m-%d")
        cache_path = self._cache_path(tickers, start, end_str)

        if self._cache_valid(cache_path):
            logger.info("Cache hit: %s", cache_path)
            return pd.read_parquet(cache_path)

        df = self._download(tickers, start, end_str)
        df.to_parquet(cache_path)
        logger.info("Downloaded %d rows, cached to %s", len(df), cache_path)
        return df

    def get_returns(
        self,
        tickers: list[str],
        start: str = config.DEFAULT_START_DATE,
        end: Optional[str] = config.DEFAULT_END_DATE,
    ) -> pd.DataFrame:
        """
        Compute daily log returns from adjusted close prices.

        Args:
            tickers: List of ticker symbols.
            start:   Start date string "YYYY-MM-DD"
            end:     End date string "YYYY-MM-DD", or None for today

        Returns:
            DataFrame of shape (trading_days - 1, n_tickers),
            values = log returns (np.log(p_t / p_{t-1})).
            First row is dropped (NaN from pct_change).
        """
        prices = self.fetch(tickers, start, end)
        returns = np.log(prices / prices.shift(1)).dropna()
        return returns

    # ── Private helpers ───────────────────────────────────────────────────────

    def _cache_path(self, tickers: list[str], start: str, end: str) -> str:
        """Build deterministic file path from request parameters."""
        key = f"{'_'.join(sorted(tickers))}_{start}_{end}"
        h = hashlib.md5(key.encode()).hexdigest()[:10]
        return os.path.join(self.cache_dir, f"prices_{h}.parquet")

    def _cache_valid(self, path: str) -> bool:
        """Return True if cache file exists and is younger than CACHE_MAX_AGE_HOURS."""
        if not os.path.exists(path):
            return False
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
        return age < timedelta(hours=config.CACHE_MAX_AGE_HOURS)

    def _download(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """
        Call yfinance. Normalize output to a clean (dates, tickers) DataFrame
        of adjusted close prices regardless of whether 1 or N tickers are requested.
        Retry up to 3 times with exponential backoff on network errors.

        Args:
            tickers: List of ticker symbols.
            start:   Start date string "YYYY-MM-DD"
            end:     End date string "YYYY-MM-DD"

        Returns:
            DataFrame of adjusted close prices with ticker columns.

        Raises:
            ValueError:       If any ticker returns empty data.
            ConnectionError:  After 3 failed network attempts.
        """
        last_exc: Exception = Exception("Unknown error")
        for attempt in range(3):
            try:
                raw = yf.download(
                    tickers=tickers,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                )
                break
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt  # 1s, 2s, 4s
                logger.warning(
                    "yfinance download failed (attempt %d/3): %s. Retrying in %ds",
                    attempt + 1, exc, wait,
                )
                time.sleep(wait)
        else:
            raise ConnectionError(
                f"Failed to download price data after 3 attempts: {last_exc}"
            )

        if raw.empty:
            raise ValueError(f"No price data returned for: {tickers}")

        # Handle MultiIndex columns (multiple tickers) vs flat columns (single ticker)
        if isinstance(raw.columns, pd.MultiIndex):
            # MultiIndex: (field, ticker) — select "Close" level
            if "Close" in raw.columns.get_level_values(0):
                df = raw["Close"]
            else:
                df = raw.xs("Close", level=0, axis=1)
        else:
            # Single ticker: columns are fields (Open, High, Low, Close, Volume)
            if "Close" in raw.columns:
                df = raw[["Close"]]
                df.columns = tickers if len(tickers) == 1 else [str(raw.columns[0])]
            else:
                df = raw

        # Ensure all requested tickers are present
        for ticker in tickers:
            if ticker not in df.columns:
                raise ValueError(f"No price data returned for: {ticker}")
            if df[ticker].isna().all():
                raise ValueError(f"No price data returned for: {ticker}")

        # Drop rows that are entirely NaN
        df = df.dropna(how="all")
        return df[tickers]  # ensure column order matches input
