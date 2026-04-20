# Sentiment-Augmented Portfolio Risk Forecasting System
## Master Specification for Claude Code

This is the single source of truth. Read this file first, then read each spec file listed below before touching any code.

---

## Project Goal

Build a Jupyter Notebook-based automated decision system that:
1. Accepts a user-defined list of stock tickers
2. Computes traditional portfolio risk metrics (VaR, CVaR)
3. Fetches financial news and scores sentiment with FinBERT
4. Fuses both signals to forecast near-term risk trajectory
5. Explains every decision in plain English + SHAP waterfall charts

This is a **CS graduate course project** (Yale CS 5580). The grading rubric explicitly tests:
- Correctness of risk calculations
- Quality of decision explainability (not just black-box output)
- Clean, runnable code on a Linux server (Yale Zoo) with no GUI

---

## Spec Files — Read in This Order

| Order | File | Covers |
|-------|------|--------|
| 1 | `CLAUDE.md` | This file. Project overview + constraints |
| 2 | `SPEC_structure.md` | Full directory layout, module dependency graph |
| 3 | `SPEC_data.md` | M1: PriceLoader, NewsFetcher — all I/O contracts |
| 4 | `SPEC_computation.md` | M2: RiskEngine, SentimentEngine, FeatureBuilder |
| 5 | `SPEC_decision.md` | M3: RiskForecaster, NLExplainer, Dashboard |
| 6 | `SPEC_notebook.md` | main.ipynb cell-by-cell structure |
| 7 | `SPEC_config.md` | config.py, .env, requirements.txt |

---

## Hard Constraints

### Runtime environment
- Python 3.10+, runs on Yale Zoo (Linux, CPU only, no display)
- All plots use `matplotlib` with `Agg` backend (no interactive window)
- `plotly` figures saved as static HTML files, not shown inline with `fig.show()`
- No `input()` calls inside library modules — all config via `config.py`
- The notebook `main.ipynb` is the only place where user parameters are set

### API keys
- Never hardcode keys. Read from `.env` via `python-dotenv`
- `.env` is in `.gitignore`
- If a key is missing, raise `EnvironmentError` with a clear message

### Caching
- All external API calls must be cached locally (`.cache/` directory)
- Cache format: parquet for DataFrames, JSON for news
- Cache key format: `{module}_{ticker_hash}_{date}.{ext}`
- If cached data exists and is less than 24 hours old, skip the API call

### Determinism
- Set `random_state=42` on every sklearn estimator
- Set `np.random.seed(42)` at the top of `forecaster.py`

### Error handling
- Every public method has a docstring with Args / Returns / Raises
- Network errors: retry up to 3 times with exponential backoff (1s, 2s, 4s)
- If FinBERT model download fails, raise `RuntimeError` with download instructions
- If a ticker is invalid (yfinance returns empty DataFrame), raise `ValueError(f"No data for ticker: {ticker}")`

### Code style
- Type hints on every function signature
- No `print()` in library modules — use `logging.getLogger(__name__)`
- `logging` level set in `config.py`, default `INFO`

---

## Data Flow Summary

```
User tickers + date range
        │
        ▼
[PriceLoader] ──────────────────────────► daily returns DataFrame (T × N)
        │                                         │
        │                                         ▼
[NewsFetcher] ──► news dict              [RiskEngine]
        │         (ticker → list)              │
        ▼                                    RiskMetrics
[SentimentEngine]                              │
        │                                      │
        ▼                                      │
  sentiment_df ──────────────────────────► [FeatureBuilder]
                                               │
                                               ▼
                                        X (features), y (labels)
                                               │
                                               ▼
                                        [RiskForecaster]
                                               │
                                        forecast + shap_values
                                               │
                                    ┌──────────┴──────────┐
                                    ▼                     ▼
                              [NLExplainer]         [Dashboard]
                                    │                     │
                              text summaries         plots + heatmap
```

---

## Module Dependency Rules

- Modules in `data/` have NO imports from other project modules
- Modules in `risk/` and `sentiment/` import only from `data/` and `config`
- Modules in `features/` import from `risk/` and `sentiment/`
- Modules in `model/` import from `features/`
- Modules in `output/` import from `model/`, `risk/`, `sentiment/`
- `main.ipynb` imports from all modules — it is the only orchestrator

No circular imports. No module imports from `output/`.

---

## Deliverables Checklist

- [ ] `main.ipynb` runs top-to-bottom with `Run All` in under 10 minutes (CPU)
- [ ] All plots saved to `outputs/` as PNG or HTML files
- [ ] `outputs/report.md` auto-generated by the notebook (NL summaries)
- [ ] `requirements.txt` is complete and pinned
- [ ] `.env.example` provided (no real keys)
- [ ] All modules have unit tests in `tests/`
