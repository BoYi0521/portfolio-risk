# SPEC: Configuration & Dependencies

## `config.py` — Full Implementation

Write this file exactly as shown. Every other module imports constants from here.

```python
"""
config.py
Central configuration. All constants, thresholds, and environment variable loading live here.
No other module should hardcode any of these values.
"""
import os
import logging
from dotenv import load_dotenv

load_dotenv()  # reads .env from project root

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = logging.INFO
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# ── API Keys ──────────────────────────────────────────────────────────────────
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")
FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY", "")

# Which provider to use: "newsapi" or "finnhub"
NEWS_PROVIDER = os.environ.get("NEWS_PROVIDER", "newsapi")

# ── Cache ─────────────────────────────────────────────────────────────────────
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache")
PRICE_CACHE_DIR = os.path.join(CACHE_DIR, "prices")
NEWS_CACHE_DIR  = os.path.join(CACHE_DIR, "news")
CACHE_MAX_AGE_HOURS = 24   # re-fetch if older than this

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

# ── Price / Returns ───────────────────────────────────────────────────────────
DEFAULT_START_DATE = "2022-01-01"   # used if user does not specify
DEFAULT_END_DATE   = None           # None means today

# ── Risk Engine ───────────────────────────────────────────────────────────────
VAR_CONFIDENCE   = 0.95    # 95th percentile VaR
VAR_WINDOW_DAYS  = 5       # forward-looking window for VaR scaling: VaR_5d = VaR_1d × sqrt(5)
VOL_WINDOW_SHORT = 5       # short rolling volatility window (days)
VOL_WINDOW_LONG  = 20      # long rolling volatility window (days)

# Risk label thresholds (absolute 5-day VaR)
# These are applied per-ticker and at portfolio level
RISK_GREEN_MAX  = 0.02     # VaR < 2%  → GREEN
RISK_YELLOW_MAX = 0.04     # VaR < 4%  → YELLOW  (else RED)

# ── News / Sentiment ──────────────────────────────────────────────────────────
NEWS_LOOKBACK_DAYS   = 14   # how many days of news to fetch per ticker
MAX_NEWS_PER_TICKER  = 20   # cap per ticker (free tier limit)
SENTIMENT_WINDOW     = 7    # rolling window for sentiment aggregation (days)
FINBERT_MODEL        = "ProsusAI/finbert"
FINBERT_MAX_TOKENS   = 512
FINBERT_BATCH_SIZE   = 8    # keep small for CPU

# ── Feature Builder ───────────────────────────────────────────────────────────
FORECAST_HORIZON = 5   # predict risk change N days ahead
FEATURE_COLUMNS = [
    "rolling_vol_long",    # 20-day rolling volatility
    "rolling_vol_short",   # 5-day rolling volatility
    "vol_ratio",           # rolling_vol_short / rolling_vol_long
    "momentum_5",          # 5-day price momentum (return over 5 days)
    "sentiment_score",     # FinBERT net score: positive - negative ∈ [-1, 1]
    "sentiment_ma3",       # 3-day moving average of sentiment_score
    "sentiment_trend",     # sentiment_score - sentiment_ma3
    "var_current",         # current 1-day VaR value
]

# ── Forecasting Model ─────────────────────────────────────────────────────────
MODEL_TYPE      = "gbm"    # "rf" | "gbm"
RANDOM_STATE    = 42
TRAIN_SPLIT     = 0.8      # first 80% of time-ordered data for training
CV_SPLITS       = 5        # TimeSeriesSplit folds

# ── Dashboard ─────────────────────────────────────────────────────────────────
MATPLOTLIB_BACKEND = "Agg"   # non-interactive, required for Zoo
FIGURE_DPI         = 150
FIGURE_SIZE_WIDE   = (14, 5)
FIGURE_SIZE_SQUARE = (8, 8)

# Heatmap risk colors (matplotlib color strings)
RISK_COLOR = {
    "GREEN":  "#4CAF50",
    "YELLOW": "#FFC107",
    "RED":    "#F44336",
}
```

---

## `.env.example`

```
# Copy this file to .env and fill in your real API keys.
# NEVER commit .env to version control.

# Required: at least one news provider key
NEWS_API_KEY=your_newsapi_key_here
FINNHUB_API_KEY=your_finnhub_key_here

# Which provider to use ("newsapi" or "finnhub")
NEWS_PROVIDER=newsapi
```

---

## `requirements.txt` — Pinned

```
# Data
yfinance==0.2.40
pandas==2.2.2
numpy==1.26.4

# Risk & ML
scikit-learn==1.4.2
shap==0.45.1

# NLP / Sentiment
transformers==4.40.2
torch==2.3.0          # CPU-only wheel is fine; do NOT specify +cu* on Zoo
tokenizers==0.19.1

# HTTP / Caching
requests==2.31.0
python-dotenv==1.0.1

# Visualization
matplotlib==3.9.0
seaborn==0.13.2
plotly==5.22.0

# Notebook
jupyter==1.0.0
ipykernel==6.29.4

# Utilities
pyarrow==16.0.0       # for parquet cache
fastparquet==2024.2.0
tqdm==4.66.4
```

### Installation note for `SPEC_notebook.md`

The notebook's first cell must contain:

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"], check=True)
```

This ensures Zoo installs all dependencies before running.

---

## `tests/conftest.py` — Shared Fixtures

```python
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
```
