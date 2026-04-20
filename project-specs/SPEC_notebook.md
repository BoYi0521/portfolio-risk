# SPEC: main.ipynb — Cell-by-Cell Structure

The notebook is the ONLY place where user-facing parameters are set.
It orchestrates all modules in sequence. Every cell must run to completion independently
when executed top-to-bottom with "Run All".

Critical: The notebook must run on Yale Zoo (headless Linux, no browser, CPU only).
Use matplotlib.use("Agg") in config.py before any plot import. Save all plots as files.

---

## Cell Structure

### Cell 1 — Install dependencies (code)

```python
# Cell 1: Dependency installation
# Run this cell first on a fresh environment (e.g., Yale Zoo)
import subprocess, sys
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"],
    capture_output=True, text=True
)
if result.returncode != 0:
    print(result.stderr)
    raise RuntimeError("Dependency installation failed. See error above.")
print("Dependencies installed")
```

---

### Cell 2 — User configuration (code)

This is the ONLY cell users need to edit.

```python
# USER PARAMETERS — Edit only this cell

# Portfolio definition
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

# Optional custom weights (must sum to 1.0). None = equal weighting.
WEIGHTS = None

# Date range
START_DATE = "2022-01-01"
END_DATE   = None   # None = today

# News lookback
NEWS_DAYS_BACK = 14

# Model type: "gbm" or "rf"
MODEL_TYPE = "gbm"
```

---

### Cell 3 — Imports & setup (code)

```python
import os
import warnings
warnings.filterwarnings("ignore")

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

from data.price_loader import PriceLoader
from data.news_fetcher import NewsFetcher
from risk.risk_engine import RiskEngine
from sentiment.sentiment_engine import SentimentEngine
from features.feature_builder import FeatureBuilder
from model.forecaster import RiskForecaster
from output.explainer import NLExplainer
from output.dashboard import Dashboard
import config

print("All modules imported")
```

---

### Cell 4 — Load price data (code)

```python
print("Step 1: Loading price data")
loader = PriceLoader()
returns = loader.get_returns(TICKERS, start=START_DATE, end=END_DATE)
print(f"Returns shape: {returns.shape}")
print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
returns.tail(3)
```

Expected output: Table showing last 3 rows of returns DataFrame.

---

### Cell 5 — Compute risk metrics (code)

```python
print("Step 2: Computing risk metrics")
engine = RiskEngine()
risk_metrics = engine.compute(returns, weights=WEIGHTS)

for ticker in TICKERS:
    label = risk_metrics.risk_label[ticker]
    var   = risk_metrics.var_95[ticker]
    cvar  = risk_metrics.cvar_95[ticker]
    print(f"  {ticker:6s} [{label:6s}]  VaR: {var:.2%}  CVaR: {cvar:.2%}")

print(f"\n  Portfolio [{risk_metrics.portfolio_label}]  "
      f"VaR: {risk_metrics.portfolio_var:.2%}  "
      f"CVaR: {risk_metrics.portfolio_cvar:.2%}")
```

---

### Cell 6 — Fetch news (code)

```python
print("Step 3: Fetching financial news")
fetcher = NewsFetcher()
news_by_ticker = fetcher.fetch_batch(TICKERS, days_back=NEWS_DAYS_BACK)

for ticker, articles in news_by_ticker.items():
    print(f"  {ticker}: {len(articles)} articles")
```

---

### Cell 7 — Sentiment scoring (code)

```python
print("Step 4: Scoring sentiment with FinBERT")
print("  (First run downloads ~400MB model — subsequent runs use local cache)")
sentiment_engine = SentimentEngine()
sentiment_df = sentiment_engine.aggregate_by_ticker(
    news_by_ticker,
    reference_index=returns.index,
)
print(f"Sentiment DataFrame shape: {sentiment_df.shape}")
print("\nMost recent sentiment scores:")
print(sentiment_df.tail(3).round(3))
```

---

### Cell 8 — Feature engineering (code)

```python
print("Step 5: Building feature matrix")
builder = FeatureBuilder()
X, y = builder.build(risk_metrics, sentiment_df)
X_latest = builder.build_latest(risk_metrics, sentiment_df)

print(f"Training set: X shape {X.shape}, y shape {y.shape}")
print(f"Class balance: {y.mean():.1%} risk-increasing observations")
print(f"Latest features: {X_latest.shape}")
```

---

### Cell 9 — Train forecasting model (code)

```python
print("Step 6: Training risk forecasting model")
forecaster = RiskForecaster(model_type=MODEL_TYPE)
forecaster.train(X, y)
print(forecaster.get_training_summary())
```

---

### Cell 10 — Generate forecasts (code)

```python
print("Step 7: Forecasting risk trajectory")
forecasts = forecaster.predict(X_latest)

print(f"\n{'Ticker':<8} {'Current':^10} {'Forecast':^12} {'Confidence':^12}")
print("-" * 44)
for f in forecasts:
    current_label = risk_metrics.risk_label[f.ticker]
    print(f"{f.ticker:<8} {current_label:^10} {f.label:^12} {f.probability:.0%}")
```

---

### Cell 11 — Generate natural language summaries (code)

```python
print("Step 8: Generating explanations")
explainer = NLExplainer()

ticker_summaries = []
for forecast in forecasts:
    sentiment_score = float(sentiment_df[forecast.ticker].iloc[-1])
    summary = explainer.generate_ticker_summary(
        ticker=forecast.ticker,
        risk_metrics=risk_metrics,
        forecast=forecast,
        sentiment_score=sentiment_score,
    )
    ticker_summaries.append(summary)
    print(summary)
    print()

portfolio_summary = explainer.generate_portfolio_summary(risk_metrics, ticker_summaries)
print(portfolio_summary)
```

---

### Cell 12 — Save all visualizations (code)

```python
print("Step 9: Generating visualizations")
dashboard = Dashboard()
saved_paths = dashboard.save_all(risk_metrics, sentiment_df, forecasts)
print("\nSaved files:")
for path in saved_paths:
    print(f"  {path}")
```

---

### Cell 13 — Export markdown report (code)

```python
print("Step 10: Writing report")
report_path = os.path.join(config.OUTPUT_DIR, "report.md")
explainer.generate_report_markdown(
    portfolio_summary=portfolio_summary,
    ticker_summaries=ticker_summaries,
    output_path=report_path,
)
print(f"Report saved to: {report_path}")
```

---

### Cell 14 — Display key plots inline (code)

```python
from IPython.display import Image, display

for filename in ["heatmap.png"]:
    path = os.path.join(config.OUTPUT_DIR, filename)
    if os.path.exists(path):
        display(Image(path))

for forecast in forecasts:
    path = os.path.join(config.OUTPUT_DIR, f"shap_{forecast.ticker}.png")
    if os.path.exists(path):
        print(f"\n{forecast.ticker} Risk Drivers:")
        display(Image(path))
```

---

### Cell 15 — Final checklist (markdown)

```
## Run Complete

| Step | Status |
|------|--------|
| Price data | returns DataFrame loaded |
| Risk metrics | VaR, CVaR, labels computed |
| News | Fetched and cached |
| Sentiment | FinBERT scores aggregated |
| Features | X and y built |
| Model | Trained with CV validation |
| Forecasts | Risk trajectory predicted |
| Explanations | NL summaries generated |
| Visualizations | PNG/HTML saved to outputs/ |
| Report | outputs/report.md written |
```

---

## Execution requirements

- Running `jupyter nbconvert --to notebook --execute main.ipynb` on Zoo must succeed with exit code 0
- Total execution time must be under 10 minutes on CPU (FinBERT inference is the bottleneck)
- The notebook must be self-contained: no manual steps between cells
- Cell 3 imports `os` — this is intentionally used in Cells 13 and 14
