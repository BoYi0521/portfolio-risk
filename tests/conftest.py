"""conftest.py: pytest fixtures shared across all test modules."""
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_tickers():
    return ["AAPL", "MSFT", "GOOGL"]


@pytest.fixture
def sample_returns(sample_tickers):
    """250 trading days of synthetic daily returns, shape (250, 3)."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-01", periods=250)
    data = np.random.normal(0, 0.015, size=(250, len(sample_tickers)))
    return pd.DataFrame(data, index=dates, columns=sample_tickers)


@pytest.fixture
def sample_news():
    """Minimal news dict for two tickers."""
    return {
        "AAPL": [
            {"title": "Apple beats earnings estimates", "description": "Strong iPhone sales.", "publishedAt": "2024-01-10"},
            {"title": "Apple faces antitrust probe", "description": "Regulators investigate App Store fees.", "publishedAt": "2024-01-09"},
        ],
        "MSFT": [
            {"title": "Microsoft Azure revenue surges", "description": "Cloud growth continues.", "publishedAt": "2024-01-10"},
        ],
    }


@pytest.fixture
def sample_sentiment_df(sample_tickers):
    """Synthetic sentiment scores, shape (30, len(tickers))."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-11-01", periods=30)
    data = np.random.uniform(-0.5, 0.5, size=(30, len(sample_tickers)))
    return pd.DataFrame(data, index=dates, columns=sample_tickers)
