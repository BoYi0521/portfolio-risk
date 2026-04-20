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

    NEWSAPI_URL = "https://newsapi.org/v2/everything"
    FINNHUB_URL = "https://finnhub.io/api/v1/company-news"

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
            ValueError:       If provider is not recognized.
        """
        if provider not in ("newsapi", "finnhub"):
            raise ValueError(f"Unknown provider: {provider}")

        self.provider = provider
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        if api_key:
            self.api_key = api_key
        elif provider == "newsapi":
            if not config.NEWS_API_KEY:
                raise EnvironmentError("NEWS_API_KEY not set. Add it to .env")
            self.api_key = config.NEWS_API_KEY
        else:  # finnhub
            if not config.FINNHUB_API_KEY:
                raise EnvironmentError("FINNHUB_API_KEY not set. Add it to .env")
            self.api_key = config.FINNHUB_API_KEY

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
        cache_path = self._cache_path(ticker, days_back)

        if self._cache_valid(cache_path):
            logger.info("Cache hit (news): %s", cache_path)
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        to_date = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

        if self.provider == "newsapi":
            articles = self._fetch_newsapi(ticker, from_date, to_date)
        else:
            articles = self._fetch_finnhub(ticker, from_date, to_date)

        if not articles:
            logger.warning("No news found for %s", ticker)

        # Cap and sort descending by date
        articles = sorted(articles, key=lambda a: a["publishedAt"], reverse=True)
        articles = articles[: config.MAX_NEWS_PER_TICKER]

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(articles, f, ensure_ascii=False, indent=2)

        return articles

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

    def _cache_path(self, ticker: str, days_back: int) -> str:
        """Build deterministic cache file path."""
        key = f"{self.provider}_{ticker}_{days_back}"
        h = hashlib.md5(key.encode()).hexdigest()[:10]
        return os.path.join(self.cache_dir, f"news_{h}.json")

    def _cache_valid(self, path: str) -> bool:
        """Return True if cache file exists and is younger than CACHE_MAX_AGE_HOURS."""
        if not os.path.exists(path):
            return False
        age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
        return age < timedelta(hours=config.CACHE_MAX_AGE_HOURS)

    def _fetch_newsapi(self, ticker: str, from_date: str, to_date: str) -> list[dict]:
        """
        Call NewsAPI /v2/everything.
        Query: ticker symbol as search term.
        Sort by: relevancy.
        Language: en.
        Normalize response to standard article dict format.

        Args:
            ticker:    Ticker symbol used as query term.
            from_date: Start date "YYYY-MM-DD".
            to_date:   End date "YYYY-MM-DD".

        Returns:
            List of normalized article dicts.
        """
        params = {
            "q": ticker,
            "from": from_date,
            "to": to_date,
            "language": "en",
            "sortBy": "relevancy",
            "pageSize": config.MAX_NEWS_PER_TICKER,
            "apiKey": self.api_key,
        }
        response = self._retry_get(self.NEWSAPI_URL, params)
        data = response.json()
        articles = data.get("articles", [])
        return [self._normalize(a, "newsapi") for a in articles]

    def _fetch_finnhub(self, ticker: str, from_date: str, to_date: str) -> list[dict]:
        """
        Call Finnhub /api/v1/company-news.
        Normalize 'headline' → 'title', 'summary' → 'description',
        unix timestamp → ISO date string.

        Args:
            ticker:    Ticker symbol.
            from_date: Start date "YYYY-MM-DD".
            to_date:   End date "YYYY-MM-DD".

        Returns:
            List of normalized article dicts.
        """
        params = {
            "symbol": ticker,
            "from": from_date,
            "to": to_date,
            "token": self.api_key,
        }
        response = self._retry_get(self.FINNHUB_URL, params)
        articles = response.json()
        if not isinstance(articles, list):
            return []
        return [self._normalize(a, "finnhub") for a in articles]

    def _normalize(self, raw: dict, provider: str) -> dict:
        """
        Convert provider-specific dict to standard article format.

        Args:
            raw:      Raw article dict from API.
            provider: "newsapi" | "finnhub"

        Returns:
            Normalized article dict with keys: title, description, publishedAt, source.
        """
        if provider == "newsapi":
            published = raw.get("publishedAt", "")
            # Truncate ISO timestamp to date: "2024-01-10T14:32:00Z" → "2024-01-10"
            if "T" in published:
                published = published.split("T")[0]
            source_obj = raw.get("source", {})
            source_name = source_obj.get("name", "") if isinstance(source_obj, dict) else str(source_obj)
            return {
                "title": raw.get("title", "") or "",
                "description": raw.get("description", "") or "",
                "publishedAt": published,
                "source": source_name,
            }
        else:  # finnhub
            # Convert unix timestamp to ISO date
            ts = raw.get("datetime", 0)
            try:
                published = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")
            except Exception:
                published = ""
            return {
                "title": raw.get("headline", "") or "",
                "description": raw.get("summary", "") or "",
                "publishedAt": published,
                "source": raw.get("source", "") or "",
            }

    def _retry_get(self, url: str, params: dict) -> requests.Response:
        """
        GET request with 3 retries and exponential backoff (1s, 2s, 4s).

        Args:
            url:    Request URL.
            params: Query parameters.

        Returns:
            requests.Response on success.

        Raises:
            ConnectionError: After 3 failed attempts.
        """
        last_exc: Exception = Exception("Unknown error")
        for attempt in range(3):
            try:
                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                return response
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                logger.warning(
                    "HTTP request failed (attempt %d/3): %s. Retrying in %ds",
                    attempt + 1, exc, wait,
                )
                time.sleep(wait)
        raise ConnectionError(f"Failed after 3 attempts: {last_exc}")
