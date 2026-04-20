# SPEC: Decision & Output Layer (M3)

## `model/forecaster.py`

### Class: `RiskForecaster`

```python
"""
model/forecaster.py

Trains a gradient boosting or random forest classifier to forecast
whether portfolio risk will increase in the next N trading days.
Uses SHAP for explainability.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report

import config

np.random.seed(config.RANDOM_STATE)
logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    ticker: str
    label: str            # "INCREASING" | "STABLE"
    probability: float    # probability that label == "INCREASING"
    shap_values: np.ndarray        # shape (n_features,), signed contribution per feature
    feature_names: list[str]
    feature_values: np.ndarray     # shape (n_features,), actual feature values used


class RiskForecaster:
    """
    Trains one classifier shared across all tickers.
    At prediction time, per-ticker features are scored individually.
    """

    MODEL_CLASSES = {
        "rf":  RandomForestClassifier,
        "gbm": GradientBoostingClassifier,
    }

    def __init__(self, model_type: str = config.MODEL_TYPE):
        if model_type not in self.MODEL_CLASSES:
            raise ValueError(f"model_type must be one of {list(self.MODEL_CLASSES.keys())}")
        self.model_type = model_type
        self.model = None
        self.explainer = None
        self._feature_names: list[str] = []
        self._cv_scores: np.ndarray = np.array([])
        self._train_report: str = ""

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the classifier on historical features and labels.

        Training procedure:
            1. Time-ordered split: first config.TRAIN_SPLIT fraction for train,
               remainder for validation. NO random shuffle — preserve time order.
            2. Instantiate model with n_estimators=100, random_state=config.RANDOM_STATE,
               max_depth=4 (for GBM), min_samples_leaf=5 (for RF).
            3. Cross-validate on training set with TimeSeriesSplit(n_splits=config.CV_SPLITS).
               Store mean accuracy in self._cv_scores.
            4. Fit final model on full training split.
            5. Evaluate on validation split, store classification_report in self._train_report.
            6. Build SHAP TreeExplainer: self.explainer = shap.TreeExplainer(self.model)
            7. Store self._feature_names = list(X.columns)

        Args:
            X: Feature matrix, shape (M, n_features). From FeatureBuilder.build().
               If X has a MultiIndex, reset_index(drop=True) before splitting.
            y: Label series, shape (M,). Same index as X.

        Logs:
            INFO: "CV accuracy: {mean:.3f} ± {std:.3f}"
            INFO: Validation classification report

        Raises:
            ValueError: If X is empty or has fewer than 50 rows.
        """
        ...

    def predict(self, X_latest: pd.DataFrame) -> list[ForecastResult]:
        """
        Predict risk trajectory for the latest feature snapshot.

        Args:
            X_latest: DataFrame shape (n_tickers, n_features).
                      Index = ticker symbols.
                      From FeatureBuilder.build_latest().

        Returns:
            List of ForecastResult, one per ticker.

        Label logic:
            prob = model.predict_proba(row)[class_1_index]
            label = "INCREASING" if prob >= 0.5 else "STABLE"

        SHAP logic:
            shap_vals = explainer.shap_values(row)[1]  # class 1 = risk increasing
            Store raw signed SHAP values (not abs).

        Raises:
            RuntimeError: If train() has not been called yet.
        """
        ...

    def get_training_summary(self) -> str:
        """Return human-readable string of CV score and validation report."""
        return (
            f"Model: {self.model_type.upper()}\n"
            f"CV Accuracy: {self._cv_scores.mean():.3f} ± {self._cv_scores.std():.3f}\n\n"
            f"Validation Report:\n{self._train_report}"
        )
```

### Unit tests: `tests/test_forecaster.py`

```python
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
```

---

## `output/explainer.py`

### Class: `NLExplainer`

```python
"""
output/explainer.py

Generates human-readable risk summaries from quantitative model outputs.
Uses template-based text generation — no external LLM calls.
"""
import logging
from datetime import date

import numpy as np

import config
from risk.risk_engine import RiskMetrics
from model.forecaster import ForecastResult

logger = logging.getLogger(__name__)


class NLExplainer:
    """
    Converts model output into plain-English risk summaries.
    """

    def generate_ticker_summary(
        self,
        ticker: str,
        risk_metrics: RiskMetrics,
        forecast: ForecastResult,
        sentiment_score: float,
    ) -> str:
        """
        Generate a multi-line plain-text risk summary for one ticker.

        Args:
            ticker:          Ticker symbol.
            risk_metrics:    RiskMetrics from RiskEngine.
            forecast:        ForecastResult from RiskForecaster.predict().
            sentiment_score: Most recent daily net sentiment score for this ticker.

        Returns:
            Multi-line string. Format (fill in computed values):

            ┌─────────────────────────────────────────────────────────────────┐
            │ AAPL — Risk Assessment (2024-01-15)                             │
            │ Current risk level: YELLOW                                      │
            │                                                                 │
            │ Quantitative metrics:                                           │
            │   • 5-day VaR (95%):  2.84%                                    │
            │   • 5-day CVaR (95%): 3.61%                                    │
            │                                                                 │
            │ Sentiment (past 7 days): NEGATIVE (score: -0.32)               │
            │                                                                 │
            │ Risk forecast (next 5 days): INCREASING (confidence: 73%)      │
            │                                                                 │
            │ Key drivers:                                                    │
            │   ↑ sentiment_trend: pushing risk higher (SHAP: +0.041)        │
            │   ↑ rolling_vol_short: pushing risk higher (SHAP: +0.038)      │
            │   ↓ momentum_5: dampening risk (SHAP: -0.021)                  │
            │                                                                 │
            │ Counterfactual: Risk forecast would change to STABLE if         │
            │   sentiment_score improved from -0.32 to above +0.08.          │
            └─────────────────────────────────────────────────────────────────┘

        Implementation notes:
            - Show top 3 SHAP drivers by absolute value.
            - Arrow ↑ if SHAP value > 0 (increases risk), ↓ if < 0.
            - Sentiment label: POSITIVE if score > 0.1, NEGATIVE if < -0.1, else NEUTRAL.
            - Confidence = forecast.probability if label=="INCREASING"
                           else 1 - forecast.probability.
            - Counterfactual: find feature with largest positive SHAP contribution,
              compute what value would flip prediction (use linear approximation:
              delta = -shap_value / (shap_value / feature_value) if feature_value != 0).
        """
        ...

    def generate_portfolio_summary(
        self,
        risk_metrics: RiskMetrics,
        ticker_summaries: list[str],
    ) -> str:
        """
        Generate portfolio-level summary combining all tickers.

        Returns:
            Multi-line string. Format:

            ═══════════════════════════════════════════════════
            PORTFOLIO RISK SUMMARY — 2024-01-15
            ═══════════════════════════════════════════════════
            Overall risk level: YELLOW
            Portfolio 5-day VaR (95%): 2.41%
            Portfolio 5-day CVaR (95%): 3.10%

            Asset breakdown:
              AAPL   [YELLOW]   VaR: 2.84%   Forecast: INCREASING
              MSFT   [GREEN ]   VaR: 1.92%   Forecast: STABLE
              GOOGL  [RED   ]   VaR: 4.21%   Forecast: INCREASING

            Assets requiring attention: GOOGL (RED), AAPL (YELLOW↑)
            ═══════════════════════════════════════════════════
        """
        ...

    def generate_report_markdown(
        self,
        portfolio_summary: str,
        ticker_summaries: list[str],
        output_path: str,
    ) -> None:
        """
        Write full markdown report to output_path.

        Structure:
            # Portfolio Risk Report
            ## Generated: {date}

            ## Portfolio Overview
            {portfolio_summary}

            ## Individual Asset Analysis
            ### {ticker}
            {summary}
            ... (one section per ticker)

            ## Methodology
            Brief description of VaR, CVaR, FinBERT, SHAP (3-5 sentences each).

            ## Disclaimer
            Standard: "This report is for educational purposes only..."
        """
        ...
```

---

## `output/dashboard.py`

### Class: `Dashboard`

```python
"""
output/dashboard.py

Generates all visualizations and saves them to config.OUTPUT_DIR.
Uses matplotlib Agg backend (no display required — works on Yale Zoo).
All figures are saved as files; nothing is shown interactively.
"""
import os
import logging

import matplotlib
matplotlib.use(config.MATPLOTLIB_BACKEND)   # MUST be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap

import config
from risk.risk_engine import RiskMetrics
from model.forecaster import ForecastResult

logger = logging.getLogger(__name__)


class Dashboard:
    """
    Saves all plots to config.OUTPUT_DIR.
    Constructor creates output directory if it doesn't exist.
    """

    def __init__(self, output_dir: str = config.OUTPUT_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── Plot 1 ────────────────────────────────────────────────────────────────

    def plot_risk_heatmap(
        self,
        risk_metrics: RiskMetrics,
        forecasts: list[ForecastResult],
    ) -> str:
        """
        Save a combined risk summary heatmap.

        Layout: Two subplots side by side.
          Left:  Correlation matrix heatmap (seaborn, diverging palette "RdBu_r").
          Right: Per-ticker risk summary table with color-coded cells.
                 Columns: Ticker | Risk Label | VaR | CVaR | Forecast
                 Cell background matches RISK_COLOR[label].

        File: outputs/heatmap.png
        Returns: absolute path to saved file.
        """
        ...

    # ── Plot 2 ────────────────────────────────────────────────────────────────

    def plot_sentiment_timeline(
        self,
        sentiment_df: pd.DataFrame,
        risk_metrics: RiskMetrics,
    ) -> str:
        """
        Save interactive Plotly HTML: sentiment score over time per ticker.

        Traces: one line per ticker (sentiment_score).
        Add horizontal dashed lines at y=+0.1 and y=-0.1 (positive/negative threshold).
        Add shaded background: green above +0.1, red below -0.1, white in between.
        X-axis: dates. Y-axis: net sentiment [-1, 1].
        Hover: date, ticker, score.

        File: outputs/sentiment_timeline.html
        Returns: absolute path to saved file.
        """
        ...

    # ── Plot 3 ────────────────────────────────────────────────────────────────

    def plot_shap_waterfall(
        self,
        forecast: ForecastResult,
    ) -> str:
        """
        Save SHAP waterfall chart for one ticker using matplotlib (not shap.plots.waterfall
        which requires interactive display).

        Implementation:
            - Sort features by abs(shap_value) descending.
            - Draw horizontal bar chart: positive SHAP → red bars, negative → blue bars.
            - X-axis label: "SHAP value (impact on risk-increasing probability)"
            - Title: f"{ticker} — Risk Driver Analysis"
            - Y-axis: feature names

        File: outputs/shap_{ticker}.png
        Returns: absolute path to saved file.

        Note: Do NOT use shap.plots.waterfall() — it opens a display window.
              Implement the waterfall manually with matplotlib.barh().
        """
        ...

    # ── Plot 4 ────────────────────────────────────────────────────────────────

    def plot_vol_vs_sentiment(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
        ticker: str,
    ) -> str:
        """
        Save dual-axis matplotlib plot for one ticker.

        Left Y-axis:  rolling_vol_long[ticker] (20-day rolling volatility), line, color "steelblue"
        Right Y-axis: sentiment_df[ticker] (net sentiment score), line, color "darkorange"
        X-axis: dates.
        Add vertical dashed line where sentiment has local min (as signal marker).
        Title: f"{ticker} — Volatility vs. Sentiment"
        Legend: "20-day volatility" and "Sentiment score"

        File: outputs/vol_vs_sentiment_{ticker}.png
        Returns: absolute path to saved file.
        """
        ...

    # ── Convenience: save all plots at once ──────────────────────────────────

    def save_all(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
        forecasts: list[ForecastResult],
    ) -> list[str]:
        """
        Call all four plot methods and return list of saved file paths.
        Log each saved path at INFO level.
        """
        paths = []
        paths.append(self.plot_risk_heatmap(risk_metrics, forecasts))
        paths.append(self.plot_sentiment_timeline(sentiment_df, risk_metrics))
        for forecast in forecasts:
            paths.append(self.plot_shap_waterfall(forecast))
            paths.append(self.plot_vol_vs_sentiment(
                risk_metrics, sentiment_df, forecast.ticker
            ))
        return paths
```
