# SPEC: Project Structure

## Directory Layout

```
project/
├── CLAUDE.md                    # Master spec (this project's entry point)
├── SPEC_*.md                    # All spec files
│
├── config.py                    # All constants, thresholds, env var loading
├── .env                         # API keys — NEVER commit (in .gitignore)
├── .env.example                 # Template with placeholder values
├── requirements.txt             # Pinned dependencies
│
├── data/
│   ├── __init__.py
│   ├── price_loader.py          # PriceLoader class
│   └── news_fetcher.py          # NewsFetcher class
│
├── risk/
│   ├── __init__.py
│   └── risk_engine.py           # RiskEngine class + RiskMetrics dataclass
│
├── sentiment/
│   ├── __init__.py
│   └── sentiment_engine.py      # SentimentEngine class
│
├── features/
│   ├── __init__.py
│   └── feature_builder.py       # FeatureBuilder class
│
├── model/
│   ├── __init__.py
│   └── forecaster.py            # RiskForecaster class
│
├── output/
│   ├── __init__.py
│   ├── explainer.py             # NLExplainer class
│   └── dashboard.py             # Dashboard class
│
├── tests/
│   ├── __init__.py
│   ├── test_price_loader.py
│   ├── test_risk_engine.py
│   ├── test_sentiment_engine.py
│   ├── test_feature_builder.py
│   ├── test_forecaster.py
│   └── conftest.py              # shared fixtures
│
├── .cache/                      # Auto-created at runtime — in .gitignore
│   ├── prices/                  # parquet files
│   └── news/                    # JSON files
│
└── outputs/                     # Auto-created at runtime
    ├── heatmap.png
    ├── sentiment_timeline.html
    ├── shap_<ticker>.png        # one per ticker
    ├── vol_vs_sentiment.png
    └── report.md                # auto-generated NL summaries
```

---

## Module Dependency Graph

```
config.py          (no project imports)
    │
    ├── data/price_loader.py      (imports: config)
    ├── data/news_fetcher.py      (imports: config)
    │
    ├── risk/risk_engine.py       (imports: config)
    ├── sentiment/sentiment_engine.py  (imports: config)
    │
    ├── features/feature_builder.py   (imports: risk, sentiment, config)
    │
    ├── model/forecaster.py       (imports: features, config)
    │
    ├── output/explainer.py       (imports: model, risk, config)
    ├── output/dashboard.py       (imports: model, risk, sentiment, config)
    │
    └── main.ipynb                (imports: all of the above)
```

**Strict rule**: arrows are one-way. If you find yourself importing from `output/` inside `model/`, the design is wrong — stop and restructure.

---

## `__init__.py` Exports

Each `__init__.py` exposes only the primary class for that module:

```python
# data/__init__.py
from data.price_loader import PriceLoader
from data.news_fetcher import NewsFetcher

# risk/__init__.py
from risk.risk_engine import RiskEngine, RiskMetrics

# sentiment/__init__.py
from sentiment.sentiment_engine import SentimentEngine

# features/__init__.py
from features.feature_builder import FeatureBuilder

# model/__init__.py
from model.forecaster import RiskForecaster

# output/__init__.py
from output.explainer import NLExplainer
from output.dashboard import Dashboard
```

---

## `.gitignore` (minimum required entries)

```
.env
.cache/
outputs/
__pycache__/
*.pyc
.ipynb_checkpoints/
*.egg-info/
```

---

## Implementation Order

Implement modules in this exact order to avoid missing dependency issues:

1. `config.py`
2. `data/price_loader.py` + `tests/test_price_loader.py`
3. `data/news_fetcher.py`
4. `risk/risk_engine.py` + `tests/test_risk_engine.py`
5. `sentiment/sentiment_engine.py` + `tests/test_sentiment_engine.py`
6. `features/feature_builder.py` + `tests/test_feature_builder.py`
7. `model/forecaster.py` + `tests/test_forecaster.py`
8. `output/explainer.py`
9. `output/dashboard.py`
10. `main.ipynb`
