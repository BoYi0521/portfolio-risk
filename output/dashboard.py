"""
output/dashboard.py

Generates all visualizations and saves them to config.OUTPUT_DIR.
Uses matplotlib Agg backend (no display required — works on Yale Zoo).
All figures are saved as files; nothing is shown interactively.
"""
import os
import logging

import matplotlib
matplotlib.use("Agg")  # MUST be set before pyplot import — matches config.MATPLOTLIB_BACKEND
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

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
        """
        Args:
            output_dir: Directory where all plot files are saved.
        """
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

        Args:
            risk_metrics: RiskMetrics from RiskEngine.
            forecasts:    List of ForecastResult from RiskForecaster.predict().

        Returns:
            Absolute path to saved heatmap.png.
        """
        fig, axes = plt.subplots(1, 2, figsize=config.FIGURE_SIZE_WIDE, dpi=config.FIGURE_DPI)

        # Left: Correlation matrix
        corr = risk_metrics.correlation_matrix
        sns.heatmap(
            corr,
            ax=axes[0],
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            annot=True,
            fmt=".2f",
            square=True,
            linewidths=0.5,
        )
        axes[0].set_title("Correlation Matrix", fontsize=12, fontweight="bold")

        # Right: Per-ticker risk table
        axes[1].axis("off")
        forecast_map = {f.ticker: f for f in forecasts}
        tickers = list(risk_metrics.var_95.keys())

        col_labels = ["Ticker", "Risk Label", "VaR (5d)", "CVaR (5d)", "Forecast"]
        table_data = []
        cell_colors = []

        # Header row colors
        header_colors = [["#BDBDBD"] * len(col_labels)]

        for ticker in tickers:
            label = risk_metrics.risk_label[ticker]
            var_val = risk_metrics.var_95[ticker]
            cvar_val = risk_metrics.cvar_95[ticker]
            fc = forecast_map.get(ticker)
            forecast_str = fc.label if fc else "N/A"

            row = [ticker, label, f"{var_val:.2%}", f"{cvar_val:.2%}", forecast_str]
            table_data.append(row)

            color = config.RISK_COLOR.get(label, "#FFFFFF")
            row_colors = [color] * len(col_labels)
            cell_colors.append(row_colors)

        table = axes[1].table(
            cellText=table_data,
            colLabels=col_labels,
            cellColours=cell_colors,
            colColours=["#BDBDBD"] * len(col_labels),
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        axes[1].set_title("Risk Summary", fontsize=12, fontweight="bold", pad=20)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, "heatmap.png")
        fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", out_path)
        return os.path.abspath(out_path)

    # ── Plot 2 ────────────────────────────────────────────────────────────────

    def plot_sentiment_timeline(
        self,
        sentiment_df: pd.DataFrame,
        risk_metrics: RiskMetrics,
    ) -> str:
        """
        Save interactive Plotly HTML: sentiment score over time per ticker.

        Traces: one line per ticker (sentiment_score).
        Add horizontal dashed lines at y=+0.1 and y=-0.1.
        Add shaded background: green above +0.1, red below -0.1.

        Args:
            sentiment_df: DataFrame (T, n_tickers) of net sentiment scores.
            risk_metrics: RiskMetrics (used for date range context).

        Returns:
            Absolute path to saved sentiment_timeline.html.
        """
        fig = go.Figure()

        colors = px.colors.qualitative.Plotly
        for i, ticker in enumerate(sentiment_df.columns):
            color = colors[i % len(colors)]
            fig.add_trace(
                go.Scatter(
                    x=sentiment_df.index,
                    y=sentiment_df[ticker],
                    mode="lines",
                    name=ticker,
                    line=dict(color=color, width=1.5),
                    hovertemplate=(
                        f"<b>{ticker}</b><br>Date: %{{x|%Y-%m-%d}}<br>"
                        "Score: %{y:.3f}<extra></extra>"
                    ),
                )
            )

        # Positive/negative threshold dashed lines
        fig.add_hline(y=0.1, line_dash="dash", line_color="green", opacity=0.5,
                      annotation_text="Positive threshold (+0.1)", annotation_position="right")
        fig.add_hline(y=-0.1, line_dash="dash", line_color="red", opacity=0.5,
                      annotation_text="Negative threshold (-0.1)", annotation_position="right")

        # Shaded regions
        x_vals = list(sentiment_df.index)
        if x_vals:
            fig.add_hrect(y0=0.1, y1=1.0, fillcolor="green", opacity=0.05, line_width=0)
            fig.add_hrect(y0=-1.0, y1=-0.1, fillcolor="red", opacity=0.05, line_width=0)

        fig.update_layout(
            title="Sentiment Score Over Time",
            xaxis_title="Date",
            yaxis_title="Net Sentiment Score [-1, 1]",
            yaxis=dict(range=[-1.1, 1.1]),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white",
        )

        out_path = os.path.join(self.output_dir, "sentiment_timeline.html")
        fig.write_html(out_path)
        logger.info("Saved: %s", out_path)
        return os.path.abspath(out_path)

    # ── Plot 3 ────────────────────────────────────────────────────────────────

    def plot_shap_waterfall(
        self,
        forecast: ForecastResult,
    ) -> str:
        """
        Save SHAP waterfall chart for one ticker using matplotlib.

        Implementation:
            - Sort features by abs(shap_value) descending.
            - Draw horizontal bar chart: positive SHAP → red bars, negative → blue bars.
            - X-axis label: "SHAP value (impact on risk-increasing probability)"
            - Title: f"{ticker} — Risk Driver Analysis"

        Args:
            forecast: ForecastResult from RiskForecaster.predict().

        Returns:
            Absolute path to saved shap_{ticker}.png.

        Note: Does NOT use shap.plots.waterfall() — implemented with matplotlib.barh().
        """
        shap_vals = forecast.shap_values
        feature_names = forecast.feature_names

        # Sort by absolute value descending
        order = np.argsort(np.abs(shap_vals))  # ascending — reverse for display (bottom = largest)
        sorted_names = [feature_names[i] for i in order]
        sorted_vals = shap_vals[order]

        colors = ["#D32F2F" if v > 0 else "#1565C0" for v in sorted_vals]

        fig, ax = plt.subplots(figsize=(10, 6), dpi=config.FIGURE_DPI)
        bars = ax.barh(range(len(sorted_names)), sorted_vals, color=colors, alpha=0.85, height=0.6)
        ax.set_yticks(range(len(sorted_names)))
        ax.set_yticklabels(sorted_names, fontsize=10)
        ax.set_xlabel("SHAP value (impact on risk-increasing probability)", fontsize=10)
        ax.set_title(f"{forecast.ticker} — Risk Driver Analysis", fontsize=13, fontweight="bold")
        ax.axvline(x=0, color="black", linewidth=0.8, linestyle="-")

        # Value labels on bars
        for bar, val in zip(bars, sorted_vals):
            x_pos = bar.get_width()
            ha = "left" if val >= 0 else "right"
            ax.text(
                x_pos + (0.001 if val >= 0 else -0.001),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}",
                va="center",
                ha=ha,
                fontsize=8,
            )

        # Legend
        red_patch = mpatches.Patch(color="#D32F2F", alpha=0.85, label="Increases risk")
        blue_patch = mpatches.Patch(color="#1565C0", alpha=0.85, label="Decreases risk")
        ax.legend(handles=[red_patch, blue_patch], loc="lower right", fontsize=9)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, f"shap_{forecast.ticker}.png")
        fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", out_path)
        return os.path.abspath(out_path)

    # ── Plot 4 ────────────────────────────────────────────────────────────────

    def plot_vol_vs_sentiment(
        self,
        risk_metrics: RiskMetrics,
        sentiment_df: pd.DataFrame,
        ticker: str,
    ) -> str:
        """
        Save dual-axis matplotlib plot for one ticker.

        Left Y-axis:  rolling_vol_long[ticker] (20-day rolling volatility)
        Right Y-axis: sentiment_df[ticker] (net sentiment score)
        Add vertical dashed line where sentiment has local min.

        Args:
            risk_metrics: RiskMetrics from RiskEngine.
            sentiment_df: DataFrame (T, n_tickers) of net sentiment scores.
            ticker:       Ticker symbol to plot.

        Returns:
            Absolute path to saved vol_vs_sentiment_{ticker}.png.
        """
        vol_series = risk_metrics.rolling_vol_long[ticker].dropna()
        sent_series = sentiment_df[ticker].reindex(vol_series.index).fillna(0.0)

        fig, ax1 = plt.subplots(figsize=config.FIGURE_SIZE_WIDE, dpi=config.FIGURE_DPI)

        color_vol = "steelblue"
        color_sent = "darkorange"

        ax1.plot(vol_series.index, vol_series.values, color=color_vol, linewidth=1.5, label="20-day volatility")
        ax1.set_xlabel("Date", fontsize=10)
        ax1.set_ylabel("20-day Rolling Volatility", color=color_vol, fontsize=10)
        ax1.tick_params(axis="y", labelcolor=color_vol)

        ax2 = ax1.twinx()
        ax2.plot(sent_series.index, sent_series.values, color=color_sent, linewidth=1.5,
                 linestyle="--", alpha=0.8, label="Sentiment score")
        ax2.set_ylabel("Net Sentiment Score", color=color_sent, fontsize=10)
        ax2.tick_params(axis="y", labelcolor=color_sent)
        ax2.set_ylim(-1.1, 1.1)

        # Vertical dashed line at local minimum of sentiment
        if len(sent_series) > 0:
            min_idx = sent_series.idxmin()
            ax1.axvline(x=min_idx, color="gray", linestyle=":", linewidth=1.0,
                        alpha=0.7, label=f"Sentiment min ({min_idx.date()})")

        ax1.set_title(f"{ticker} — Volatility vs. Sentiment", fontsize=13, fontweight="bold")

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

        fig.autofmt_xdate()
        plt.tight_layout()
        out_path = os.path.join(self.output_dir, f"vol_vs_sentiment_{ticker}.png")
        fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: %s", out_path)
        return os.path.abspath(out_path)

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

        Args:
            risk_metrics: RiskMetrics from RiskEngine.
            sentiment_df: DataFrame (T, n_tickers) of net sentiment scores.
            forecasts:    List of ForecastResult from RiskForecaster.predict().

        Returns:
            List of absolute file paths for all saved plots.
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
