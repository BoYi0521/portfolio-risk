# SPEC: Computation Layer (M2)

## `risk/risk_engine.py`

### Dataclass: `RiskMetrics`

```python
from dataclasses import dataclass, field
import pandas as pd

@dataclass
class RiskMetrics:
    # Per-ticker metrics (dict key = ticker symbol)
    var_95:     dict[str, float]   # 5-day VaR at 95% confidence (positive value, e.g. 0.032)
    cvar_95:    dict[str, float]   # 5-day CVaR / Expected Shortfall (positive value)
    risk_label: dict[str, str]     # "GREEN" | "YELLOW" | "RED"

    # Portfolio-level (equal-weight unless weights provided)
    portfolio_var:   float
    portfolio_cvar:  float
    portfolio_label: str           # "GREEN" | "YELLOW" | "RED"

    # Time-series data
    rolling_vol_long:  pd.DataFrame  # shape (T, N), 20-day rolling std of returns
    rolling_vol_short: pd.DataFrame  # shape (T, N), 5-day rolling std of returns
    correlation_matrix: pd.DataFrame # shape (N, N), full-period Pearson correlation

    # Raw returns stored for downstream use
    returns: pd.DataFrame            # shape (T, N)
```

### Class: `RiskEngine`

```python
"""
risk/risk_engine.py

Computes historical VaR, CVaR, rolling volatility, and correlation for a portfolio.
All risk metrics use log returns. VaR is reported as a positive number (loss convention).
"""
import logging
import numpy as np
import pandas as pd
import config
from risk.risk_engine import RiskMetrics   # same file, dataclass above

logger = logging.getLogger(__name__)


class RiskEngine:
    """
    Computes traditional portfolio risk metrics from a returns DataFrame.
    """

    def compute(
        self,
        returns: pd.DataFrame,
        weights: dict[str, float] | None = None,
    ) -> RiskMetrics:
        """
        Compute all risk metrics.

        Args:
            returns: DataFrame shape (T, N), log daily returns.
                     Index must be DatetimeIndex.
                     Columns must be ticker symbols.
            weights: Optional dict {ticker: weight}. Weights must sum to 1.0.
                     If None, equal weighting is used.

        Returns:
            RiskMetrics dataclass.

        Raises:
            ValueError: If weights don't sum to ~1.0 (tolerance 0.01).
            ValueError: If any column in returns contains > 50% NaN values.
        """
        ...

    # ── Private calculation methods ───────────────────────────────────────────

    def _validate_returns(self, returns: pd.DataFrame) -> None:
        """Raise ValueError if returns DataFrame has data quality issues."""
        ...

    def _validate_weights(self, weights: dict, tickers: list[str]) -> np.ndarray:
        """
        Normalize and validate weights. Return as numpy array aligned to tickers order.
        If weights is None, return equal weights.
        """
        ...

    def _compute_var(self, returns_series: pd.Series) -> float:
        """
        Historical simulation VaR for a single ticker.

        Method:
            1. Compute 1-day VaR: np.percentile(returns_series, (1 - CONFIDENCE) * 100)
            2. Scale to VAR_WINDOW_DAYS: var_1d * sqrt(VAR_WINDOW_DAYS)
            3. Return as positive number (abs value).

        Note: percentile at 5th percentile gives negative number for losses.
        Multiply by -1 before returning.
        """
        ...

    def _compute_cvar(self, returns_series: pd.Series, var_1d: float) -> float:
        """
        Historical CVaR (Expected Shortfall).

        Method:
            1. tail = returns_series[returns_series < -var_1d]
            2. cvar_1d = abs(tail.mean()) if len(tail) > 0 else var_1d
            3. Scale: cvar_1d * sqrt(VAR_WINDOW_DAYS)
        """
        ...

    def _compute_portfolio_var(
        self, returns: pd.DataFrame, weights: np.ndarray
    ) -> tuple[float, float]:
        """
        Portfolio VaR using variance-covariance method.

        Method:
            1. portfolio_returns = returns.values @ weights
            2. Apply _compute_var and _compute_cvar on portfolio_returns series
            3. Return (portfolio_var, portfolio_cvar)
        """
        ...

    def _label(self, var_value: float) -> str:
        """
        Map VaR value to risk label using config thresholds.

        GREEN:  var < config.RISK_GREEN_MAX
        YELLOW: config.RISK_GREEN_MAX <= var < config.RISK_YELLOW_MAX
        RED:    var >= config.RISK_YELLOW_MAX
        """
        ...
```

### Unit tests: `tests/test_risk_engine.py`

```python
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
```

---

## `sentiment/sentiment_engine.py`

### Class: `SentimentEngine`

```python
"""
sentiment/sentiment_engine.py

Scores financial news sentiment using FinBERT (ProsusAI/finbert).
Model is loaded lazily on first call to avoid startup overhead.
Produces a daily sentiment score time-series per ticker.
"""
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


class SentimentEngine:
    """
    Wraps FinBERT for batch sentiment scoring of financial news.

    FinBERT output labels: "positive", "neutral", "negative"
    Net sentiment score = positive_score - negative_score ∈ [-1.0, 1.0]
    """

    def __init__(
        self,
        model_name: str = config.FINBERT_MODEL,
        batch_size: int = config.FINBERT_BATCH_SIZE,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._pipeline = None   # lazy-loaded

    def _load_model(self) -> None:
        """
        Load FinBERT pipeline from Hugging Face.
        Called automatically on first use.

        Raises:
            RuntimeError: If model cannot be downloaded or loaded.
                          Error message must include: "pip install transformers torch"
        """
        ...

    def score_texts(self, texts: list[str]) -> list[dict[str, float]]:
        """
        Score a list of texts with FinBERT.

        Args:
            texts: List of strings. Each string is truncated to
                   config.FINBERT_MAX_TOKENS characters before scoring.

        Returns:
            List of dicts, one per text:
            {"positive": float, "neutral": float, "negative": float, "net": float}
            where net = positive - negative.

        Notes:
            - Empty string input → {"positive": 0.0, "neutral": 1.0, "negative": 0.0, "net": 0.0}
            - Processes in batches of config.FINBERT_BATCH_SIZE
        """
        ...

    def aggregate_by_ticker(
        self,
        news_by_ticker: dict[str, list[dict]],
        reference_index: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        """
        Score all news articles and aggregate daily sentiment per ticker.

        Args:
            news_by_ticker:  Dict from NewsFetcher.fetch_batch().
                             Each article has "title", "description", "publishedAt".
            reference_index: DatetimeIndex from the returns DataFrame.
                             Output will be aligned to this index.

        Returns:
            DataFrame shape (len(reference_index), n_tickers).
            Columns = ticker symbols.
            Values = daily net sentiment score (mean of all articles on that date).
            Days with no news = NaN → forward-filled, then filled with 0.0.

        Processing per ticker:
            1. Concatenate: text = article["title"] + ". " + article["description"]
            2. Score with score_texts()
            3. Group by publishedAt date, compute mean net score per day
            4. Reindex to reference_index, forward-fill NaN, fill remaining with 0.0
        """
        ...
```

### Unit tests: `tests/test_sentiment_engine.py`

```python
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
```

---

## `features/feature_builder.py`

### Class: `FeatureBuilder`

```python
"""
features/feature_builder.py

Fuses risk metrics and sentiment data into a tabular feature matrix
suitable for time-series classification.

Each row represents one (ticker, date) observation.
The target variable y indicates whether risk increases in the next N days.
"""
import logging

import numpy as np
import pandas as pd

import config
from risk.risk_engine import RiskMetrics

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Builds ML feature matrix from RiskMetrics + sentiment DataFrame.
    """

    def build(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Build feature matrix X and label series y.

        Args:
            risk_metrics:  Output of RiskEngine.compute().
            sentiment_df:  Output of SentimentEngine.aggregate_by_ticker().
                           Shape (T, N), aligned to same DatetimeIndex as returns.

        Returns:
            X: DataFrame of shape (M, len(FEATURE_COLUMNS)).
               MultiIndex: (ticker, date). M = n_tickers × usable_dates.
               All values are finite floats (no NaN, no inf).
            y: Series of shape (M,), dtype int (0 or 1).
               1 = risk increases in next FORECAST_HORIZON days.
               0 = stable or decreasing.
               Same MultiIndex as X.

        Feature definitions (per config.FEATURE_COLUMNS):
            rolling_vol_long:  risk_metrics.rolling_vol_long[ticker]
            rolling_vol_short: risk_metrics.rolling_vol_short[ticker]
            vol_ratio:         rolling_vol_short / rolling_vol_long (clip to [0.01, 10])
            momentum_5:        returns.rolling(5).sum() (5-day cumulative return)
            sentiment_score:   sentiment_df[ticker]
            sentiment_ma3:     sentiment_df[ticker].rolling(3).mean()
            sentiment_trend:   sentiment_score - sentiment_ma3
            var_current:       1-day VaR computed on a 60-day rolling window

        Label definition:
            future_vol = rolling_vol_long[ticker].shift(-FORECAST_HORIZON)
            y = (future_vol > rolling_vol_long[ticker]).astype(int)
            Rows where future_vol is NaN (last FORECAST_HORIZON rows) are DROPPED.

        Post-processing:
            - Drop all rows with any NaN or inf
            - Reset MultiIndex for sklearn compatibility
        """
        ...

    def build_latest(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build feature matrix for the MOST RECENT DATE ONLY (for live prediction).

        Returns:
            DataFrame of shape (n_tickers, len(FEATURE_COLUMNS)).
            Index = ticker symbols.
            No label column.
        """
        ...
```

### Unit tests: `tests/test_feature_builder.py`

```python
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
    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sample_sentiment_df)
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_build_correct_feature_columns(mock_risk_metrics, sample_sentiment_df):
    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sample_sentiment_df)
    assert set(config.FEATURE_COLUMNS).issubset(set(X.columns))


def test_label_is_binary(mock_risk_metrics, sample_sentiment_df):
    fb = FeatureBuilder()
    X, y = fb.build(mock_risk_metrics, sample_sentiment_df)
    assert set(y.unique()).issubset({0, 1})


def test_build_latest_shape(mock_risk_metrics, sample_sentiment_df):
    fb = FeatureBuilder()
    X_latest = fb.build_latest(mock_risk_metrics, sample_sentiment_df)
    assert len(X_latest) == len(mock_risk_metrics.returns.columns)
    assert set(config.FEATURE_COLUMNS).issubset(set(X_latest.columns))
```
