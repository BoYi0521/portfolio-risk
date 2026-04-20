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
        """
        Args:
            model_name: HuggingFace model identifier.
            batch_size: Number of texts per inference batch.
            device:     Torch device string, "cpu" by default.
        """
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
                          Error message includes: "pip install transformers torch"
        """
        try:
            from transformers import pipeline
            logger.info("Loading FinBERT model: %s", self.model_name)
            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                top_k=None,
                device=-1,  # -1 = CPU
                truncation=True,
                max_length=config.FINBERT_MAX_TOKENS,
            )
            logger.info("FinBERT model loaded successfully")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load FinBERT model '{self.model_name}': {exc}\n"
                "To fix, run: pip install transformers torch\n"
                "Then retry. The model will be downloaded from HuggingFace Hub (~400MB)."
            ) from exc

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
        if self._pipeline is None:
            self._load_model()

        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch_results = []
            for text in batch:
                if not text or not text.strip():
                    batch_results.append(
                        {"positive": 0.0, "neutral": 1.0, "negative": 0.0, "net": 0.0}
                    )
                    continue
                # Truncate to FINBERT_MAX_TOKENS characters (not tokens — conservative proxy)
                text = text[: config.FINBERT_MAX_TOKENS]
                raw = self._pipeline(text)
                # raw is a list of lists of dicts when top_k=None
                if isinstance(raw, list) and len(raw) > 0:
                    label_scores = raw[0] if isinstance(raw[0], list) else raw
                else:
                    label_scores = []
                scores: dict[str, float] = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
                for item in label_scores:
                    label = item["label"].lower()
                    if label in scores:
                        scores[label] = float(item["score"])
                scores["net"] = scores["positive"] - scores["negative"]
                batch_results.append(scores)
            results.extend(batch_results)
        return results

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
        ticker_sentiment: dict[str, pd.Series] = {}

        for ticker, articles in news_by_ticker.items():
            if not articles:
                ticker_sentiment[ticker] = pd.Series(
                    0.0, index=reference_index, dtype=float
                )
                continue

            texts = [
                (a.get("title", "") or "") + ". " + (a.get("description", "") or "")
                for a in articles
            ]
            dates = [a.get("publishedAt", "") for a in articles]

            scores = self.score_texts(texts)
            net_scores = [s["net"] for s in scores]

            # Build a Series indexed by date
            date_series = pd.Series(net_scores, index=pd.to_datetime(dates, errors="coerce"))
            # Remove rows with invalid dates
            date_series = date_series[date_series.index.notna()]
            # Group by date, mean net score per day
            daily = date_series.groupby(date_series.index.normalize()).mean()

            # Reindex to reference_index, forward-fill, then fill with 0.0
            aligned = daily.reindex(reference_index).ffill().fillna(0.0)
            ticker_sentiment[ticker] = aligned

        result = pd.DataFrame(ticker_sentiment, index=reference_index)
        return result
