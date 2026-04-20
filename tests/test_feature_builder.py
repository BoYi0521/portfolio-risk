"""Tests for FeatureBuilder."""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from features.feature_builder import FeatureBuilder
from risk.risk_engine import RiskMetrics
import config


@pytest.fixture
def mock_risk_metrics(sample_returns):
    from risk.risk_engine import RiskEngine
    return RiskEngine().compute(sample_returns)


def test_build_no_nans(mock_risk_metrics, sample_sentiment_df):
    # Align sentiment_df index to returns index
    from risk.risk_engine import RiskEngine
    returns = mock_risk_metrics.returns
    sentiment = sample_sentiment_df.reindex(returns.index).ffill().fillna(0.0)

    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sentiment)
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_build_correct_feature_columns(mock_risk_metrics, sample_sentiment_df):
    returns = mock_risk_metrics.returns
    sentiment = sample_sentiment_df.reindex(returns.index).ffill().fillna(0.0)

    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sentiment)
    assert set(config.FEATURE_COLUMNS).issubset(set(X.columns))


def test_label_is_binary(mock_risk_metrics, sample_sentiment_df):
    returns = mock_risk_metrics.returns
    sentiment = sample_sentiment_df.reindex(returns.index).ffill().fillna(0.0)

    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sentiment)
    assert set(y.unique()).issubset({0, 1})


def test_build_latest_shape(mock_risk_metrics, sample_sentiment_df):
    returns = mock_risk_metrics.returns
    sentiment = sample_sentiment_df.reindex(returns.index).ffill().fillna(0.0)

    fb = FeatureBuilder()
    X_latest = fb.build_latest(mock_risk_metrics, sentiment)
    assert len(X_latest) == len(mock_risk_metrics.returns.columns)
    assert set(config.FEATURE_COLUMNS).issubset(set(X_latest.columns))
