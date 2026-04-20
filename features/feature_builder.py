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
        returns = risk_metrics.returns
        tickers = list(returns.columns)

        all_X: list[pd.DataFrame] = []
        all_y: list[pd.Series] = []

        for ticker in tickers:
            if ticker not in sentiment_df.columns:
                logger.warning("Ticker %s not found in sentiment_df, skipping.", ticker)
                continue

            # Align sentiment to returns index
            sent = sentiment_df[ticker].reindex(returns.index).ffill().fillna(0.0)

            vol_long = risk_metrics.rolling_vol_long[ticker]
            vol_short = risk_metrics.rolling_vol_short[ticker]

            vol_ratio = (vol_short / vol_long).clip(0.01, 10.0)
            momentum_5 = returns[ticker].rolling(5).sum()
            sentiment_score = sent
            sentiment_ma3 = sent.rolling(3).mean()
            sentiment_trend = sentiment_score - sentiment_ma3

            # 1-day VaR on a 60-day rolling window
            var_current = returns[ticker].rolling(60).apply(
                lambda x: abs(np.percentile(x, (1 - config.VAR_CONFIDENCE) * 100)),
                raw=True,
            )

            # Label: future vol > current vol?
            future_vol = vol_long.shift(-config.FORECAST_HORIZON)
            y_raw = (future_vol > vol_long).astype(int)

            features = pd.DataFrame(
                {
                    "rolling_vol_long": vol_long,
                    "rolling_vol_short": vol_short,
                    "vol_ratio": vol_ratio,
                    "momentum_5": momentum_5,
                    "sentiment_score": sentiment_score,
                    "sentiment_ma3": sentiment_ma3,
                    "sentiment_trend": sentiment_trend,
                    "var_current": var_current,
                },
                index=returns.index,
            )

            # Drop rows where future_vol is NaN (last FORECAST_HORIZON rows)
            valid_mask = future_vol.notna()
            features = features[valid_mask]
            y_ticker = y_raw[valid_mask]

            # Add ticker to MultiIndex
            features.index = pd.MultiIndex.from_arrays(
                [
                    [ticker] * len(features),
                    features.index,
                ],
                names=["ticker", "date"],
            )
            y_ticker.index = features.index

            all_X.append(features)
            all_y.append(y_ticker)

        if not all_X:
            raise ValueError("No valid features could be built. Check returns and sentiment data.")

        X = pd.concat(all_X)
        y = pd.concat(all_y)

        # Ensure correct column order
        X = X[config.FEATURE_COLUMNS]

        # Drop rows with any NaN or inf
        finite_mask = np.isfinite(X.values).all(axis=1)
        X = X[finite_mask]
        y = y[finite_mask]

        logger.info(
            "FeatureBuilder.build(): X shape %s, y shape %s, class balance %.1f%%",
            X.shape, y.shape, y.mean() * 100,
        )
        return X, y

    def build_latest(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build feature matrix for the MOST RECENT DATE ONLY (for live prediction).

        Args:
            risk_metrics: Output of RiskEngine.compute().
            sentiment_df: Output of SentimentEngine.aggregate_by_ticker().

        Returns:
            DataFrame of shape (n_tickers, len(FEATURE_COLUMNS)).
            Index = ticker symbols.
            No label column.
        """
        returns = risk_metrics.returns
        tickers = list(returns.columns)
        rows: dict[str, dict[str, float]] = {}

        for ticker in tickers:
            if ticker not in sentiment_df.columns:
                logger.warning("Ticker %s not found in sentiment_df, skipping.", ticker)
                continue

            sent = sentiment_df[ticker].reindex(returns.index).ffill().fillna(0.0)

            vol_long = risk_metrics.rolling_vol_long[ticker]
            vol_short = risk_metrics.rolling_vol_short[ticker]

            vol_ratio = (vol_short / vol_long).clip(0.01, 10.0)
            momentum_5 = returns[ticker].rolling(5).sum()
            sentiment_score = sent
            sentiment_ma3 = sent.rolling(3).mean()
            sentiment_trend = sentiment_score - sentiment_ma3
            var_current = returns[ticker].rolling(60).apply(
                lambda x: abs(np.percentile(x, (1 - config.VAR_CONFIDENCE) * 100)),
                raw=True,
            )

            # Use last valid value for each feature
            rows[ticker] = {
                "rolling_vol_long": float(vol_long.dropna().iloc[-1]) if vol_long.dropna().shape[0] > 0 else 0.0,
                "rolling_vol_short": float(vol_short.dropna().iloc[-1]) if vol_short.dropna().shape[0] > 0 else 0.0,
                "vol_ratio": float(vol_ratio.dropna().iloc[-1]) if vol_ratio.dropna().shape[0] > 0 else 1.0,
                "momentum_5": float(momentum_5.dropna().iloc[-1]) if momentum_5.dropna().shape[0] > 0 else 0.0,
                "sentiment_score": float(sentiment_score.iloc[-1]),
                "sentiment_ma3": float(sentiment_ma3.dropna().iloc[-1]) if sentiment_ma3.dropna().shape[0] > 0 else 0.0,
                "sentiment_trend": float(sentiment_trend.dropna().iloc[-1]) if sentiment_trend.dropna().shape[0] > 0 else 0.0,
                "var_current": float(var_current.dropna().iloc[-1]) if var_current.dropna().shape[0] > 0 else 0.0,
            }

        X_latest = pd.DataFrame.from_dict(rows, orient="index")
        X_latest = X_latest[config.FEATURE_COLUMNS]

        # Replace any remaining NaN/inf with 0
        X_latest = X_latest.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return X_latest
