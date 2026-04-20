"""Tests for Dashboard. All plots are written to tmp_path — outputs/ is never touched."""
import os

import numpy as np
import pytest

from model.forecaster import ForecastResult
from output.dashboard import Dashboard
from risk.risk_engine import RiskEngine


# ── Fixtures ──────────────────────────────────────────────────────────────────

_FEATURE_NAMES = ["f1", "f2", "f3", "f4"]


@pytest.fixture
def risk_metrics(sample_returns):
    return RiskEngine().compute(sample_returns)


@pytest.fixture
def forecasts(sample_tickers):
    np.random.seed(42)
    results = []
    for ticker in sample_tickers:
        shap_vals = np.random.randn(len(_FEATURE_NAMES))
        results.append(
            ForecastResult(
                ticker=ticker,
                label="INCREASING",
                probability=0.7,
                shap_values=shap_vals,
                feature_names=_FEATURE_NAMES,
                feature_values=np.random.randn(len(_FEATURE_NAMES)),
            )
        )
    return results


@pytest.fixture
def dashboard(tmp_path):
    return Dashboard(output_dir=str(tmp_path))


# ── plot_risk_heatmap ─────────────────────────────────────────────────────────

def test_heatmap_creates_png(dashboard, risk_metrics, forecasts):
    path = dashboard.plot_risk_heatmap(risk_metrics, forecasts)
    assert os.path.exists(path)
    assert path.endswith("heatmap.png")


def test_heatmap_nonzero_file_size(dashboard, risk_metrics, forecasts):
    path = dashboard.plot_risk_heatmap(risk_metrics, forecasts)
    assert os.path.getsize(path) > 1_000


def test_heatmap_empty_forecasts(dashboard, risk_metrics):
    """No forecasts → forecast column shows 'N/A'; should not raise."""
    path = dashboard.plot_risk_heatmap(risk_metrics, [])
    assert os.path.exists(path)


# ── plot_sentiment_timeline ───────────────────────────────────────────────────

def test_sentiment_timeline_creates_html(dashboard, risk_metrics, sample_sentiment_df):
    path = dashboard.plot_sentiment_timeline(sample_sentiment_df, risk_metrics)
    assert os.path.exists(path)
    assert path.endswith("sentiment_timeline.html")


def test_sentiment_timeline_html_valid(dashboard, risk_metrics, sample_sentiment_df):
    path = dashboard.plot_sentiment_timeline(sample_sentiment_df, risk_metrics)
    with open(path, encoding="utf-8") as f:
        content = f.read()
    assert "<html" in content.lower()
    assert len(content) > 500


def test_sentiment_timeline_single_ticker(dashboard, risk_metrics, sample_sentiment_df):
    """Single-column sentiment DataFrame should not raise."""
    single_col = sample_sentiment_df[["AAPL"]]
    path = dashboard.plot_sentiment_timeline(single_col, risk_metrics)
    assert os.path.exists(path)


# ── plot_shap_waterfall ───────────────────────────────────────────────────────

def test_shap_waterfall_creates_png(dashboard, forecasts):
    path = dashboard.plot_shap_waterfall(forecasts[0])
    assert os.path.exists(path)
    assert path.endswith(".png")


def test_shap_waterfall_filename_contains_ticker(dashboard, forecasts):
    for fc in forecasts:
        path = dashboard.plot_shap_waterfall(fc)
        assert f"shap_{fc.ticker}.png" in path


def test_shap_waterfall_all_signs(dashboard, sample_tickers):
    """Mixed positive and negative SHAP values should produce a valid chart."""
    shap_vals = np.array([0.5, -0.3, 0.2, -0.1])
    fc = ForecastResult(
        ticker=sample_tickers[0],
        label="STABLE",
        probability=0.3,
        shap_values=shap_vals,
        feature_names=_FEATURE_NAMES,
        feature_values=np.zeros(4),
    )
    path = dashboard.plot_shap_waterfall(fc)
    assert os.path.exists(path)


def test_shap_waterfall_all_negative_shap(dashboard, sample_tickers):
    shap_vals = np.array([-0.5, -0.3, -0.2, -0.1])
    fc = ForecastResult(
        ticker=sample_tickers[0],
        label="STABLE",
        probability=0.2,
        shap_values=shap_vals,
        feature_names=_FEATURE_NAMES,
        feature_values=np.zeros(4),
    )
    path = dashboard.plot_shap_waterfall(fc)
    assert os.path.exists(path)


# ── plot_vol_vs_sentiment ─────────────────────────────────────────────────────

def test_vol_vs_sentiment_creates_png(dashboard, risk_metrics, sample_sentiment_df):
    path = dashboard.plot_vol_vs_sentiment(risk_metrics, sample_sentiment_df, "AAPL")
    assert os.path.exists(path)
    assert path.endswith(".png")


def test_vol_vs_sentiment_filename_contains_ticker(dashboard, risk_metrics, sample_sentiment_df):
    for ticker in ["AAPL", "MSFT", "GOOGL"]:
        path = dashboard.plot_vol_vs_sentiment(risk_metrics, sample_sentiment_df, ticker)
        assert f"vol_vs_sentiment_{ticker}.png" in path


def test_vol_vs_sentiment_all_zero_sentiment(dashboard, risk_metrics, sample_sentiment_df):
    """Flat sentiment series (all zeros) should not raise."""
    import pandas as pd
    flat = sample_sentiment_df.copy()
    flat["AAPL"] = 0.0
    path = dashboard.plot_vol_vs_sentiment(risk_metrics, flat, "AAPL")
    assert os.path.exists(path)


# ── save_all ──────────────────────────────────────────────────────────────────

def test_save_all_returns_list(dashboard, risk_metrics, sample_sentiment_df, forecasts):
    paths = dashboard.save_all(risk_metrics, sample_sentiment_df, forecasts)
    assert isinstance(paths, list)
    assert len(paths) > 0


def test_save_all_files_exist(dashboard, risk_metrics, sample_sentiment_df, forecasts):
    paths = dashboard.save_all(risk_metrics, sample_sentiment_df, forecasts)
    for p in paths:
        assert os.path.exists(p), f"Expected file not found: {p}"


def test_save_all_includes_expected_filenames(dashboard, risk_metrics, sample_sentiment_df, forecasts):
    paths = dashboard.save_all(risk_metrics, sample_sentiment_df, forecasts)
    basenames = {os.path.basename(p) for p in paths}

    assert "heatmap.png" in basenames
    assert "sentiment_timeline.html" in basenames
    for fc in forecasts:
        assert f"shap_{fc.ticker}.png" in basenames
        assert f"vol_vs_sentiment_{fc.ticker}.png" in basenames


def test_save_all_count(dashboard, risk_metrics, sample_sentiment_df, forecasts):
    """Expect 1 heatmap + 1 html + 2 pngs per ticker."""
    paths = dashboard.save_all(risk_metrics, sample_sentiment_df, forecasts)
    expected = 1 + 1 + 2 * len(forecasts)
    assert len(paths) == expected
