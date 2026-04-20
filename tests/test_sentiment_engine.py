"""
Tests for SentimentEngine.
FinBERT pipeline is mocked to avoid downloading the model during tests.
"""
import pandas as pd
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from sentiment.sentiment_engine import SentimentEngine


def make_mock_pipeline(texts, **kwargs):
    """Returns fake FinBERT output regardless of input."""
    results = []
    for _ in texts:
        results.append([
            {"label": "positive", "score": 0.6},
            {"label": "neutral",  "score": 0.3},
            {"label": "negative", "score": 0.1},
        ])
    return results


@pytest.fixture
def engine():
    se = SentimentEngine()
    se._pipeline = make_mock_pipeline   # inject mock without loading model
    return se


def test_score_texts_returns_net(engine):
    results = engine.score_texts(["Apple beats earnings."])
    assert "net" in results[0]
    assert results[0]["net"] == pytest.approx(0.6 - 0.1)


def test_score_empty_string(engine):
    results = engine.score_texts([""])
    assert results[0] == {"positive": 0.0, "neutral": 1.0, "negative": 0.0, "net": 0.0}


def test_aggregate_shape(engine, sample_news):
    dates = pd.bdate_range("2024-01-01", "2024-01-12")
    result = engine.aggregate_by_ticker(sample_news, reference_index=dates)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == set(sample_news.keys())
    assert result.index.equals(dates)
    assert result.isna().sum().sum() == 0   # no NaNs after fill


def test_aggregate_no_news_ticker(engine):
    news = {"AAPL": [], "MSFT": []}
    dates = pd.bdate_range("2024-01-01", "2024-01-05")
    result = engine.aggregate_by_ticker(news, reference_index=dates)
    # All-zero sentiment when no news
    assert (result == 0.0).all().all()
