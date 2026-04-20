"""
risk/risk_engine.py

Computes historical VaR, CVaR, rolling volatility, and correlation for a portfolio.
All risk metrics use log returns. VaR is reported as a positive number (loss convention).
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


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
        self._validate_returns(returns)
        tickers = list(returns.columns)
        w = self._validate_weights(weights, tickers)

        var_95: dict[str, float] = {}
        cvar_95: dict[str, float] = {}
        risk_label: dict[str, str] = {}

        for ticker in tickers:
            series = returns[ticker].dropna()
            var_1d = np.percentile(series, (1 - config.VAR_CONFIDENCE) * 100)
            var_1d_abs = abs(var_1d)
            var_5d = var_1d_abs * np.sqrt(config.VAR_WINDOW_DAYS)
            cvar_5d = self._compute_cvar(series, var_1d_abs)

            var_95[ticker] = var_5d
            cvar_95[ticker] = cvar_5d
            risk_label[ticker] = self._label(var_5d)

        portfolio_var, portfolio_cvar = self._compute_portfolio_var(returns, w)
        portfolio_label = self._label(portfolio_var)

        rolling_vol_long = returns.rolling(config.VOL_WINDOW_LONG).std()
        rolling_vol_short = returns.rolling(config.VOL_WINDOW_SHORT).std()
        correlation_matrix = returns.corr()

        return RiskMetrics(
            var_95=var_95,
            cvar_95=cvar_95,
            risk_label=risk_label,
            portfolio_var=portfolio_var,
            portfolio_cvar=portfolio_cvar,
            portfolio_label=portfolio_label,
            rolling_vol_long=rolling_vol_long,
            rolling_vol_short=rolling_vol_short,
            correlation_matrix=correlation_matrix,
            returns=returns,
        )

    # ── Private calculation methods ───────────────────────────────────────────

    def _validate_returns(self, returns: pd.DataFrame) -> None:
        """
        Raise ValueError if returns DataFrame has data quality issues.

        Args:
            returns: Returns DataFrame to validate.

        Raises:
            ValueError: If any column contains > 50% NaN values.
        """
        for col in returns.columns:
            nan_frac = returns[col].isna().mean()
            if nan_frac > 0.5:
                raise ValueError(
                    f"Column '{col}' contains {nan_frac:.0%} NaN values (threshold: 50%)."
                )

    def _validate_weights(self, weights: dict | None, tickers: list[str]) -> np.ndarray:
        """
        Normalize and validate weights. Return as numpy array aligned to tickers order.
        If weights is None, return equal weights.

        Args:
            weights: Dict {ticker: weight} or None.
            tickers: Ordered list of ticker symbols.

        Returns:
            Numpy array of weights aligned to tickers.

        Raises:
            ValueError: If weights don't sum to ~1.0 (tolerance 0.01).
        """
        if weights is None:
            return np.ones(len(tickers)) / len(tickers)

        w_arr = np.array([weights.get(t, 0.0) for t in tickers], dtype=float)
        total = w_arr.sum()
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Weights must sum to 1.0, got {total:.4f}. "
                "Please provide weights that sum to 1."
            )
        return w_arr

    def _compute_var(self, returns_series: pd.Series) -> float:
        """
        Historical simulation VaR for a single ticker.

        Method:
            1. Compute 1-day VaR: np.percentile(returns_series, (1 - CONFIDENCE) * 100)
            2. Scale to VAR_WINDOW_DAYS: var_1d * sqrt(VAR_WINDOW_DAYS)
            3. Return as positive number (abs value).

        Args:
            returns_series: Series of log daily returns.

        Returns:
            5-day VaR as a positive float.
        """
        var_1d = np.percentile(returns_series, (1 - config.VAR_CONFIDENCE) * 100)
        return abs(var_1d) * np.sqrt(config.VAR_WINDOW_DAYS)

    def _compute_cvar(self, returns_series: pd.Series, var_1d: float) -> float:
        """
        Historical CVaR (Expected Shortfall).

        Method:
            1. tail = returns_series[returns_series < -var_1d]
            2. cvar_1d = abs(tail.mean()) if len(tail) > 0 else var_1d
            3. Scale: cvar_1d * sqrt(VAR_WINDOW_DAYS)

        Args:
            returns_series: Series of log daily returns.
            var_1d:         1-day VaR as a positive float.

        Returns:
            5-day CVaR as a positive float.
        """
        tail = returns_series[returns_series < -var_1d]
        cvar_1d = abs(tail.mean()) if len(tail) > 0 else var_1d
        return cvar_1d * np.sqrt(config.VAR_WINDOW_DAYS)

    def _compute_portfolio_var(
        self, returns: pd.DataFrame, weights: np.ndarray
    ) -> tuple[float, float]:
        """
        Portfolio VaR using variance-covariance method.

        Method:
            1. portfolio_returns = returns.values @ weights
            2. Apply _compute_var and _compute_cvar on portfolio_returns series
            3. Return (portfolio_var, portfolio_cvar)

        Args:
            returns: Returns DataFrame (T, N).
            weights: Weight array aligned to returns columns.

        Returns:
            Tuple of (portfolio_var, portfolio_cvar) as positive floats.
        """
        portfolio_returns = pd.Series(returns.values @ weights, index=returns.index)
        portfolio_returns = portfolio_returns.dropna()
        port_var = self._compute_var(portfolio_returns)
        var_1d = abs(np.percentile(portfolio_returns, (1 - config.VAR_CONFIDENCE) * 100))
        port_cvar = self._compute_cvar(portfolio_returns, var_1d)
        return port_var, port_cvar

    def _label(self, var_value: float) -> str:
        """
        Map VaR value to risk label using config thresholds.

        GREEN:  var < config.RISK_GREEN_MAX
        YELLOW: config.RISK_GREEN_MAX <= var < config.RISK_YELLOW_MAX
        RED:    var >= config.RISK_YELLOW_MAX

        Args:
            var_value: VaR as a positive float.

        Returns:
            "GREEN", "YELLOW", or "RED".
        """
        if var_value < config.RISK_GREEN_MAX:
            return "GREEN"
        elif var_value < config.RISK_YELLOW_MAX:
            return "YELLOW"
        else:
            return "RED"
