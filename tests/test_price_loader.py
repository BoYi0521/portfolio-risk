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


def mock_yf_download(tickers, start, end, auto_adjust, progress=False):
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
