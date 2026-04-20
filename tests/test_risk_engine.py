"""Tests for RiskEngine. Uses synthetic returns from conftest."""
import numpy as np
import pytest
from risk.risk_engine import RiskEngine, RiskMetrics


def test_compute_returns_risk_metrics(sample_returns):
    engine = RiskEngine()
    metrics = engine.compute(sample_returns)
    assert isinstance(metrics, RiskMetrics)
    assert set(metrics.var_95.keys()) == set(sample_returns.columns)


def test_var_is_positive(sample_returns):
    engine = RiskEngine()
    metrics = engine.compute(sample_returns)
    for ticker, var in metrics.var_95.items():
        assert var > 0, f"VaR should be positive for {ticker}"


def test_cvar_gte_var(sample_returns):
    """CVaR must always be >= VaR."""
    engine = RiskEngine()
    metrics = engine.compute(sample_returns)
    for ticker in sample_returns.columns:
        assert metrics.cvar_95[ticker] >= metrics.var_95[ticker]


def test_risk_labels_valid(sample_returns):
    engine = RiskEngine()
    metrics = engine.compute(sample_returns)
    valid = {"GREEN", "YELLOW", "RED"}
    for ticker, label in metrics.risk_label.items():
        assert label in valid


def test_equal_weights_by_default(sample_returns):
    engine = RiskEngine()
    metrics = engine.compute(sample_returns)
    assert metrics.portfolio_var > 0


def test_custom_weights(sample_returns):
    tickers = list(sample_returns.columns)
    weights = {t: 1.0 / len(tickers) for t in tickers}
    engine = RiskEngine()
    metrics = engine.compute(sample_returns, weights=weights)
    assert metrics.portfolio_var > 0


def test_invalid_weights_raise(sample_returns):
    engine = RiskEngine()
    bad_weights = {"AAPL": 0.5, "MSFT": 0.5, "GOOGL": 0.5}  # sums to 1.5
    with pytest.raises(ValueError, match="sum to 1"):
        engine.compute(sample_returns, weights=bad_weights)
