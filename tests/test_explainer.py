"""Tests for NLExplainer. Uses synthetic fixtures — no network calls."""
import os

import numpy as np
import pytest

from model.forecaster import ForecastResult
from output.explainer import NLExplainer
from risk.risk_engine import RiskEngine


# ── Fixtures ──────────────────────────────────────────────────────────────────

_FEATURE_NAMES = [
    "rolling_vol_long", "rolling_vol_short", "vol_ratio",
    "momentum_5", "sentiment_score", "sentiment_ma3",
    "sentiment_trend", "var_current",
]


@pytest.fixture
def risk_metrics(sample_returns):
    return RiskEngine().compute(sample_returns)


@pytest.fixture
def forecast_increasing():
    np.random.seed(42)
    shap_vals = np.array([0.3, -0.1, 0.5, -0.05, 0.2, 0.1, 0.05, 0.15])
    return ForecastResult(
        ticker="AAPL",
        label="INCREASING",
        probability=0.72,
        shap_values=shap_vals,
        feature_names=_FEATURE_NAMES,
        feature_values=np.random.randn(len(_FEATURE_NAMES)),
    )


@pytest.fixture
def forecast_stable_all_negative():
    """All-negative SHAP → no positive driver → counterfactual fallback message."""
    shap_vals = np.array([-0.3, -0.1, -0.5, -0.05, -0.2, -0.1, -0.05, -0.15])
    return ForecastResult(
        ticker="MSFT",
        label="STABLE",
        probability=0.25,
        shap_values=shap_vals,
        feature_names=_FEATURE_NAMES,
        feature_values=np.zeros(len(_FEATURE_NAMES)),
    )


@pytest.fixture
def explainer():
    return NLExplainer()


# ── generate_ticker_summary — content checks ──────────────────────────────────

def test_summary_contains_ticker(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "AAPL" in s


def test_summary_contains_risk_label(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert any(label in s for label in ("GREEN", "YELLOW", "RED"))


def test_summary_contains_var(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "VaR" in s


def test_summary_contains_cvar(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "CVaR" in s


def test_summary_contains_forecast_label(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "INCREASING" in s


def test_summary_contains_counterfactual(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "Counterfactual" in s


def test_summary_contains_shap_drivers(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert "SHAP" in s


def test_summary_is_multiline(explainer, risk_metrics, forecast_increasing):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, 0.45)
    assert len(s.splitlines()) > 5


# ── Sentiment label branches ──────────────────────────────────────────────────

@pytest.mark.parametrize("score,expected_label", [
    (0.5,  "POSITIVE"),
    (-0.5, "NEGATIVE"),
    (0.05, "NEUTRAL"),
    (0.1,  "NEUTRAL"),   # boundary: 0.1 is not > 0.1
    (0.11, "POSITIVE"),
])
def test_sentiment_label(explainer, risk_metrics, forecast_increasing, score, expected_label):
    s = explainer.generate_ticker_summary("AAPL", risk_metrics, forecast_increasing, score)
    assert expected_label in s


# ── Counterfactual — no positive SHAP ────────────────────────────────────────

def test_counterfactual_fallback_when_no_positive_shap(
    explainer, risk_metrics, forecast_stable_all_negative
):
    s = explainer.generate_ticker_summary(
        "MSFT", risk_metrics, forecast_stable_all_negative, 0.0
    )
    assert "No dominant positive risk driver" in s


# ── generate_portfolio_summary ────────────────────────────────────────────────

def test_portfolio_summary_contains_label(explainer, risk_metrics):
    s = explainer.generate_portfolio_summary(risk_metrics, [])
    assert any(label in s for label in ("GREEN", "YELLOW", "RED"))


def test_portfolio_summary_lists_all_tickers(explainer, risk_metrics, forecast_increasing):
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    s = explainer.generate_portfolio_summary(risk_metrics, [ticker_summary])
    for ticker in risk_metrics.var_95:
        assert ticker in s


def test_portfolio_summary_contains_var(explainer, risk_metrics):
    s = explainer.generate_portfolio_summary(risk_metrics, [])
    assert "VaR" in s


def test_portfolio_summary_contains_cvar(explainer, risk_metrics):
    s = explainer.generate_portfolio_summary(risk_metrics, [])
    assert "CVaR" in s


def test_portfolio_summary_is_multiline(explainer, risk_metrics):
    s = explainer.generate_portfolio_summary(risk_metrics, [])
    assert len(s.splitlines()) > 3


def test_portfolio_summary_forecasts_detected(explainer, risk_metrics, forecast_increasing):
    """INCREASING forecast in ticker summary should be reflected in portfolio summary."""
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    s = explainer.generate_portfolio_summary(risk_metrics, [ticker_summary])
    assert "AAPL" in s


# ── generate_report_markdown ──────────────────────────────────────────────────

def test_report_markdown_creates_file(explainer, risk_metrics, forecast_increasing, tmp_path):
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    portfolio_summary = explainer.generate_portfolio_summary(
        risk_metrics, [ticker_summary]
    )
    out_path = str(tmp_path / "test_report.md")
    explainer.generate_report_markdown(
        portfolio_summary=portfolio_summary,
        ticker_summaries=[ticker_summary],
        output_path=out_path,
    )
    assert os.path.exists(out_path)


def test_report_markdown_required_sections(explainer, risk_metrics, forecast_increasing, tmp_path):
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    portfolio_summary = explainer.generate_portfolio_summary(
        risk_metrics, [ticker_summary]
    )
    out_path = str(tmp_path / "test_report.md")
    explainer.generate_report_markdown(
        portfolio_summary=portfolio_summary,
        ticker_summaries=[ticker_summary],
        output_path=out_path,
    )
    with open(out_path, encoding="utf-8") as f:
        content = f.read()
    for section in ("Portfolio Risk Report", "Portfolio Overview",
                    "Individual Asset Analysis", "Methodology", "Disclaimer"):
        assert section in content, f"Section '{section}' missing from report"


def test_report_markdown_contains_ticker_name(explainer, risk_metrics, forecast_increasing, tmp_path):
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    portfolio_summary = explainer.generate_portfolio_summary(
        risk_metrics, [ticker_summary]
    )
    out_path = str(tmp_path / "test_report.md")
    explainer.generate_report_markdown(
        portfolio_summary=portfolio_summary,
        ticker_summaries=[ticker_summary],
        output_path=out_path,
    )
    with open(out_path, encoding="utf-8") as f:
        content = f.read()
    assert "AAPL" in content


def test_report_markdown_nonzero_size(explainer, risk_metrics, forecast_increasing, tmp_path):
    ticker_summary = explainer.generate_ticker_summary(
        "AAPL", risk_metrics, forecast_increasing, 0.3
    )
    portfolio_summary = explainer.generate_portfolio_summary(
        risk_metrics, [ticker_summary]
    )
    out_path = str(tmp_path / "test_report.md")
    explainer.generate_report_markdown(
        portfolio_summary=portfolio_summary,
        ticker_summaries=[ticker_summary],
        output_path=out_path,
    )
    assert os.path.getsize(out_path) > 500
