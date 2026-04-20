"""Tests for RiskForecaster."""
import numpy as np
import pandas as pd
import pytest
from model.forecaster import RiskForecaster, ForecastResult
import config


@pytest.fixture
def synthetic_Xy():
    """Minimal labeled dataset for testing — no real market data needed."""
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        np.random.randn(n, len(config.FEATURE_COLUMNS)),
        columns=config.FEATURE_COLUMNS,
    )
    y = pd.Series(np.random.randint(0, 2, size=n))
    return X, y


@pytest.fixture
def trained_forecaster(synthetic_Xy):
    X, y = synthetic_Xy
    fc = RiskForecaster(model_type="rf")
    fc.train(X, y)
    return fc


def test_train_sets_model(synthetic_Xy):
    X, y = synthetic_Xy
    fc = RiskForecaster()
    fc.train(X, y)
    assert fc.model is not None
    assert fc.explainer is not None


def test_predict_returns_forecast_results(trained_forecaster):
    X_latest = pd.DataFrame(
        [np.zeros(len(config.FEATURE_COLUMNS))],
        columns=config.FEATURE_COLUMNS,
        index=["AAPL"],
    )
    results = trained_forecaster.predict(X_latest)
    assert len(results) == 1
    assert isinstance(results[0], ForecastResult)


def test_forecast_label_valid(trained_forecaster):
    X_latest = pd.DataFrame(
        np.random.randn(3, len(config.FEATURE_COLUMNS)),
        columns=config.FEATURE_COLUMNS,
        index=["AAPL", "MSFT", "GOOGL"],
    )
    results = trained_forecaster.predict(X_latest)
    for r in results:
        assert r.label in {"INCREASING", "STABLE"}
        assert 0.0 <= r.probability <= 1.0


def test_shap_values_shape(trained_forecaster):
    X_latest = pd.DataFrame(
        [np.zeros(len(config.FEATURE_COLUMNS))],
        columns=config.FEATURE_COLUMNS,
        index=["AAPL"],
    )
    results = trained_forecaster.predict(X_latest)
    assert results[0].shap_values.shape == (len(config.FEATURE_COLUMNS),)


def test_predict_before_train_raises():
    fc = RiskForecaster()
    X_latest = pd.DataFrame([[0.0] * len(config.FEATURE_COLUMNS)], columns=config.FEATURE_COLUMNS)
    with pytest.raises(RuntimeError, match="train()"):
        fc.predict(X_latest)


def test_too_few_rows_raises():
    X = pd.DataFrame(np.random.randn(10, len(config.FEATURE_COLUMNS)), columns=config.FEATURE_COLUMNS)
    y = pd.Series(np.random.randint(0, 2, 10))
    fc = RiskForecaster()
    with pytest.raises(ValueError, match="50"):
        fc.train(X, y)
