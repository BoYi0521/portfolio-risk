"""Tests for NewsFetcher. All network calls are mocked — no real API keys required."""
import json
import os
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from data.news_fetcher import NewsFetcher


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def fetcher(tmp_path):
    """NewsAPI fetcher with a temp cache dir and a dummy API key."""
    return NewsFetcher(api_key="test_newsapi_key", provider="newsapi", cache_dir=str(tmp_path))


@pytest.fixture
def finnhub_fetcher(tmp_path):
    return NewsFetcher(api_key="test_finnhub_key", provider="finnhub", cache_dir=str(tmp_path))


@pytest.fixture
def newsapi_payload():
    return {
        "articles": [
            {
                "title": "Apple beats earnings estimates",
                "description": "Strong iPhone sales drove record profit.",
                "publishedAt": "2024-01-10T14:32:00Z",
                "source": {"name": "Reuters"},
            },
            {
                "title": "Apple faces antitrust probe",
                "description": "Regulators investigate App Store fees.",
                "publishedAt": "2024-01-09T09:00:00Z",
                "source": {"name": "Bloomberg"},
            },
        ]
    }


@pytest.fixture
def finnhub_payload():
    return [
        {
            "headline": "Apple beats earnings",
            "summary": "Strong iPhone sales drove profit.",
            "datetime": 1704892800,   # 2024-01-10 UTC
            "source": "Reuters",
        },
    ]


def _make_ok_response(payload):
    """Return a mock requests.Response that yields payload from .json()."""
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


# ── Constructor ───────────────────────────────────────────────────────────────

def test_unknown_provider_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown provider"):
        NewsFetcher(api_key="k", provider="badprovider", cache_dir=str(tmp_path))


def test_missing_newsapi_key_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("config.NEWS_API_KEY", "")
    monkeypatch.setattr("config.NEWS_PROVIDER", "newsapi")
    with pytest.raises(EnvironmentError, match="NEWS_API_KEY"):
        NewsFetcher(cache_dir=str(tmp_path))


def test_missing_finnhub_key_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("config.FINNHUB_API_KEY", "")
    with pytest.raises(EnvironmentError, match="FINNHUB_API_KEY"):
        NewsFetcher(provider="finnhub", cache_dir=str(tmp_path))


def test_explicit_api_key_bypasses_env_check(tmp_path):
    """Passing api_key directly should never raise, even if env is empty."""
    fetcher = NewsFetcher(api_key="explicit_key", provider="newsapi", cache_dir=str(tmp_path))
    assert fetcher.api_key == "explicit_key"


# ── _normalize ────────────────────────────────────────────────────────────────

def test_normalize_newsapi_full(fetcher):
    raw = {
        "title": "Test headline",
        "description": "Test description",
        "publishedAt": "2024-01-10T14:32:00Z",
        "source": {"name": "Reuters"},
    }
    result = fetcher._normalize(raw, "newsapi")
    assert result["title"] == "Test headline"
    assert result["description"] == "Test description"
    assert result["publishedAt"] == "2024-01-10"
    assert result["source"] == "Reuters"


def test_normalize_newsapi_date_already_short(fetcher):
    """publishedAt without a T should be returned as-is."""
    raw = {"title": "", "description": "", "publishedAt": "2024-03-15", "source": {}}
    result = fetcher._normalize(raw, "newsapi")
    assert result["publishedAt"] == "2024-03-15"


def test_normalize_finnhub_full(finnhub_fetcher):
    raw = {
        "headline": "Apple beats earnings",
        "summary": "Strong quarterly results.",
        "datetime": 1704892800,
        "source": "Reuters",
    }
    result = finnhub_fetcher._normalize(raw, "finnhub")
    assert result["title"] == "Apple beats earnings"
    assert result["description"] == "Strong quarterly results."
    assert len(result["publishedAt"]) == 10   # "YYYY-MM-DD"
    assert result["source"] == "Reuters"


def test_normalize_missing_fields_graceful(fetcher):
    """Empty dict should return empty strings, never raise."""
    result = fetcher._normalize({}, "newsapi")
    assert result["title"] == ""
    assert result["description"] == ""
    assert result["publishedAt"] == ""


def test_normalize_none_values_converted(fetcher):
    """None values (from API) should become empty strings."""
    raw = {"title": None, "description": None, "publishedAt": "", "source": {"name": None}}
    result = fetcher._normalize(raw, "newsapi")
    assert result["title"] == ""
    assert result["description"] == ""


# ── _cache_path / _cache_valid ────────────────────────────────────────────────

def test_cache_path_deterministic(fetcher):
    p1 = fetcher._cache_path("AAPL", 7)
    p2 = fetcher._cache_path("AAPL", 7)
    assert p1 == p2


def test_cache_path_differs_by_ticker(fetcher):
    assert fetcher._cache_path("AAPL", 7) != fetcher._cache_path("MSFT", 7)


def test_cache_path_differs_by_days_back(fetcher):
    assert fetcher._cache_path("AAPL", 7) != fetcher._cache_path("AAPL", 14)


def test_cache_valid_fresh_file(fetcher, tmp_path):
    p = fetcher._cache_path("AAPL", 7)
    with open(p, "w") as f:
        json.dump([], f)
    assert fetcher._cache_valid(p) is True


def test_cache_valid_stale_file(fetcher):
    p = fetcher._cache_path("AAPL", 7)
    with open(p, "w") as f:
        json.dump([], f)
    old_time = (datetime.now() - timedelta(hours=48)).timestamp()
    os.utime(p, (old_time, old_time))
    assert fetcher._cache_valid(p) is False


def test_cache_valid_missing_file(fetcher, tmp_path):
    p = str(tmp_path / "does_not_exist.json")
    assert fetcher._cache_valid(p) is False


# ── fetch — cache miss → API called ──────────────────────────────────────────

def test_fetch_cache_miss_calls_api(fetcher, newsapi_payload):
    with patch("requests.get", return_value=_make_ok_response(newsapi_payload)) as mock_get, \
         patch("time.sleep"):
        articles = fetcher.fetch("AAPL", days_back=7)
    mock_get.assert_called_once()
    assert len(articles) == 2


def test_fetch_articles_sorted_descending(fetcher, newsapi_payload):
    with patch("requests.get", return_value=_make_ok_response(newsapi_payload)), \
         patch("time.sleep"):
        articles = fetcher.fetch("AAPL", days_back=7)
    dates = [a["publishedAt"] for a in articles]
    assert dates == sorted(dates, reverse=True)


def test_fetch_result_is_written_to_cache(fetcher, newsapi_payload):
    cache_path = fetcher._cache_path("AAPL", 7)
    with patch("requests.get", return_value=_make_ok_response(newsapi_payload)), \
         patch("time.sleep"):
        fetcher.fetch("AAPL", days_back=7)
    assert os.path.exists(cache_path)
    with open(cache_path) as f:
        cached = json.load(f)
    assert len(cached) == 2


# ── fetch — cache hit → API skipped ──────────────────────────────────────────

def test_fetch_cache_hit_skips_api(fetcher, newsapi_payload, tmp_path):
    cache_path = fetcher._cache_path("AAPL", 7)
    fake = [fetcher._normalize(a, "newsapi") for a in newsapi_payload["articles"]]
    with open(cache_path, "w") as f:
        json.dump(fake, f)

    with patch("requests.get") as mock_get:
        articles = fetcher.fetch("AAPL", days_back=7)

    mock_get.assert_not_called()
    assert articles == fake


def test_fetch_stale_cache_calls_api(fetcher, newsapi_payload):
    cache_path = fetcher._cache_path("AAPL", 7)
    with open(cache_path, "w") as f:
        json.dump([], f)
    old_time = (datetime.now() - timedelta(hours=48)).timestamp()
    os.utime(cache_path, (old_time, old_time))

    with patch("requests.get", return_value=_make_ok_response(newsapi_payload)), \
         patch("time.sleep"):
        articles = fetcher.fetch("AAPL", days_back=7)

    assert len(articles) == 2


# ── fetch — Finnhub provider ──────────────────────────────────────────────────

def test_fetch_finnhub_returns_articles(finnhub_fetcher, finnhub_payload):
    with patch("requests.get", return_value=_make_ok_response(finnhub_payload)), \
         patch("time.sleep"):
        articles = finnhub_fetcher.fetch("AAPL", days_back=7)
    assert len(articles) == 1
    assert articles[0]["title"] == "Apple beats earnings"


def test_fetch_finnhub_non_list_response(finnhub_fetcher):
    """Finnhub returning a non-list (e.g. error dict) should yield empty list."""
    with patch("requests.get", return_value=_make_ok_response({"error": "limit exceeded"})), \
         patch("time.sleep"):
        articles = finnhub_fetcher.fetch("AAPL", days_back=7)
    assert articles == []


# ── fetch_batch ───────────────────────────────────────────────────────────────

def test_fetch_batch_returns_all_tickers(fetcher, newsapi_payload):
    with patch("requests.get", return_value=_make_ok_response(newsapi_payload)), \
         patch("time.sleep"):
        result = fetcher.fetch_batch(["AAPL", "MSFT", "GOOGL"])
    assert set(result.keys()) == {"AAPL", "MSFT", "GOOGL"}
    for articles in result.values():
        assert isinstance(articles, list)


def test_fetch_batch_empty_list(fetcher):
    result = fetcher.fetch_batch([])
    assert result == {}


# ── _retry_get ────────────────────────────────────────────────────────────────

def test_retry_raises_after_three_failures(fetcher):
    with patch("requests.get", side_effect=Exception("network down")), \
         patch("time.sleep"):
        with pytest.raises(ConnectionError, match="3 attempts"):
            fetcher._retry_get("http://test.example", {})


def test_retry_succeeds_on_second_attempt(fetcher, newsapi_payload):
    responses = [Exception("timeout"), _make_ok_response(newsapi_payload)]
    call_count = 0

    def side_effect(*args, **kwargs):
        nonlocal call_count
        r = responses[call_count]
        call_count += 1
        if isinstance(r, Exception):
            raise r
        return r

    with patch("requests.get", side_effect=side_effect), \
         patch("time.sleep"):
        resp = fetcher._retry_get("http://test.example", {})

    assert resp.json() == newsapi_payload
    assert call_count == 2
