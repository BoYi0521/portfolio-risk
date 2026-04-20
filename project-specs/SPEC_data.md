# SPEC: Data Layer (M1)

## `data/price_loader.py`

### Class: `PriceLoader`

**Purpose**: Fetch historical OHLCV data from Yahoo Finance, cache locally, compute daily returns.

**Dependencies**: `yfinance`, `pandas`, `numpy`, `pyarrow`, `config`

**No imports from other project modules.**

```python
"""
data/price_loader.py

Fetches and caches historical stock price data from Yahoo Finance.
Returns adjusted daily returns ready for downstream risk calculations.
"""
import os
import hashlib
import logging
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
        ...

    def get_returns(
        self,
        tickers: list[str],
        start: str = config.DEFAULT_START_DATE,
        end: Optional[str] = config.DEFAULT_END_DATE,
    ) -> pd.DataFrame:
        """
        Compute daily log returns from adjusted close prices.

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
        """
        ...
```

### Behavior contracts

| Scenario | Expected behavior |
|---|---|
| Single ticker e.g. `["AAPL"]` | Still returns a DataFrame with one column named `"AAPL"` |
| Ticker not found (empty yfinance response) | Raise `ValueError(f"No price data returned for: {ticker}")` |
| Cache hit, file < 24h old | Return cached data, skip network call, log `INFO: Cache hit` |
| Cache miss or stale | Download, overwrite cache, log `INFO: Downloaded N rows` |
| Network error on download | Retry 3×, exponential backoff 1s/2s/4s, then raise `ConnectionError` |

### Unit tests: `tests/test_price_loader.py`

```python
"""
Tests for PriceLoader.
Network calls are mocked — tests do not require internet access.
"""
import pandas as pd
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from data.price_loader import PriceLoader


@pytest.fixture
def loader(tmp_path):
    return PriceLoader(cache_dir=str(tmp_path))


def mock_yf_download(tickers, start, end, auto_adjust):
    """Returns a synthetic yfinance-style DataFrame."""
    if isinstance(tickers, str):
        tickers = [tickers]
    dates = pd.bdate_range(start, end)
    data = np.random.default_rng(42).normal(150, 5, size=(len(dates), len(tickers)))
    return pd.DataFrame(data, index=dates, columns=tickers)


def test_fetch_returns_dataframe(loader):
    with patch("yfinance.download", side_effect=mock_yf_download):
        prices = loader.fetch(["AAPL", "MSFT"], "2023-01-01", "2023-06-01")
    assert isinstance(prices, pd.DataFrame)
    assert set(prices.columns) == {"AAPL", "MSFT"}
    assert len(prices) > 0


def test_get_returns_shape(loader):
    with patch("yfinance.download", side_effect=mock_yf_download):
        returns = loader.get_returns(["AAPL"], "2023-01-01", "2023-06-01")
    assert returns.isna().sum().sum() == 0   # no NaNs after dropna
    assert "AAPL" in returns.columns


def test_cache_is_used_on_second_call(loader):
    with patch("yfinance.download", side_effect=mock_yf_download) as mock_dl:
        loader.fetch(["AAPL"], "2023-01-01", "2023-06-01")
        loader.fetch(["AAPL"], "2023-01-01", "2023-06-01")
    assert mock_dl.call_count == 1   # second call hit cache


def test_invalid_ticker_raises(loader):
    empty_df = pd.DataFrame()
    with patch("yfinance.download", return_value=empty_df):
        with pytest.raises(ValueError, match="No price data"):
            loader.fetch(["INVALIDTICKER"], "2023-01-01", "2023-06-01")
```

---

## `data/news_fetcher.py`

### Class: `NewsFetcher`

**Purpose**: Fetch recent financial news for each ticker. Support NewsAPI and Finnhub. Cache results.

**Dependencies**: `requests`, `json`, `config`

**No imports from other project modules.**

```python
"""
data/news_fetcher.py

Fetches recent news articles for a list of stock tickers.
Supports NewsAPI and Finnhub as providers. Results are cached as JSON.
"""
import os
import json
import time
import hashlib
import logging
from datetime import datetime, timedelta
from typing import Optional

import requests

import config

logger = logging.getLogger(__name__)


class NewsFetcher:
    """
    Fetches financial news headlines and summaries per ticker.

    Each article is a dict:
        {
            "title":       str,
            "description": str,          # may be empty string, never None
            "publishedAt": str,          # ISO 8601 date string "YYYY-MM-DD"
            "source":      str,          # source name
        }
    """

    NEWSAPI_URL  = "https://newsapi.org/v2/everything"
    FINNHUB_URL  = "https://finnhub.io/api/v1/company-news"

    def __init__(
        self,
        api_key: str = "",
        provider: str = config.NEWS_PROVIDER,
        cache_dir: str = config.NEWS_CACHE_DIR,
    ):
        """
        Args:
            api_key:  API key. If empty string, reads from config.NEWS_API_KEY
                      or config.FINNHUB_API_KEY depending on provider.
            provider: "newsapi" | "finnhub"
            cache_dir: Directory for JSON cache files.

        Raises:
            EnvironmentError: If the required API key is not set.
        """
        ...

    def fetch(self, ticker: str, days_back: int = config.NEWS_LOOKBACK_DAYS) -> list[dict]:
        """
        Fetch recent news for a single ticker.

        Args:
            ticker:    Stock ticker symbol e.g. "AAPL"
            days_back: How many calendar days of news to retrieve.

        Returns:
            List of article dicts, sorted descending by publishedAt.
            Maximum config.MAX_NEWS_PER_TICKER articles.
            Returns empty list if no news found (never raises on empty result).
        """
        ...

    def fetch_batch(
        self, tickers: list[str], days_back: int = config.NEWS_LOOKBACK_DAYS
    ) -> dict[str, list[dict]]:
        """
        Fetch news for multiple tickers sequentially.

        Args:
            tickers:   List of ticker symbols.
            days_back: Days of news to retrieve per ticker.

        Returns:
            Dict mapping ticker → list of article dicts.
            Tickers with no news map to empty list.
        """
        results = {}
        for ticker in tickers:
            results[ticker] = self.fetch(ticker, days_back)
            time.sleep(0.5)  # respect rate limits
        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    def _cache_path(self, ticker: str, days_back: int) -> str: ...

    def _cache_valid(self, path: str) -> bool: ...

    def _fetch_newsapi(self, ticker: str, from_date: str, to_date: str) -> list[dict]:
        """
        Call NewsAPI /v2/everything.
        Query: ticker symbol as search term.
        Sort by: relevancy.
        Language: en.
        Normalize response to standard article dict format.
        """
        ...

    def _fetch_finnhub(self, ticker: str, from_date: str, to_date: str) -> list[dict]:
        """
        Call Finnhub /api/v1/company-news.
        Normalize 'headline' → 'title', 'summary' → 'description',
        unix timestamp → ISO date string.
        """
        ...

    def _normalize(self, raw: dict, provider: str) -> dict:
        """Convert provider-specific dict to standard article format."""
        ...

    def _retry_get(self, url: str, params: dict) -> requests.Response:
        """
        GET request with 3 retries and exponential backoff (1s, 2s, 4s).
        Raises ConnectionError after 3 failures.
        """
        ...
```

### Behavior contracts

| Scenario | Expected behavior |
|---|---|
| API key missing | Raise `EnvironmentError("NEWS_API_KEY not set. Add it to .env")` |
| Ticker has no news | Return `[]`, log `WARNING: No news found for {ticker}` |
| `description` is `None` in API response | Replace with `""` before caching |
| `publishedAt` is full ISO timestamp | Truncate to date only: `"2024-01-10T14:32:00Z"` → `"2024-01-10"` |
| Provider is neither "newsapi" nor "finnhub" | Raise `ValueError(f"Unknown provider: {provider}")` |
