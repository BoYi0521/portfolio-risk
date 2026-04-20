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
            Multi-line string with risk assessment, metrics, sentiment, forecast,
            key SHAP drivers, and a counterfactual explanation.
        """
        today = date.today().isoformat()
        risk_label = risk_metrics.risk_label[ticker]
        var_val = risk_metrics.var_95[ticker]
        cvar_val = risk_metrics.cvar_95[ticker]

        # Sentiment label
        if sentiment_score > 0.1:
            sent_label = "POSITIVE"
        elif sentiment_score < -0.1:
            sent_label = "NEGATIVE"
        else:
            sent_label = "NEUTRAL"

        # Confidence
        if forecast.label == "INCREASING":
            confidence = forecast.probability
        else:
            confidence = 1.0 - forecast.probability

        # Top 3 SHAP drivers by absolute value
        shap_vals = forecast.shap_values
        feature_names = forecast.feature_names
        feature_vals = forecast.feature_values

        top_indices = np.argsort(np.abs(shap_vals))[::-1][:3]
        driver_lines = []
        for idx in top_indices:
            fname = feature_names[idx]
            sv = shap_vals[idx]
            arrow = "↑" if sv > 0 else "↓"
            direction = "pushing risk higher" if sv > 0 else "dampening risk"
            driver_lines.append(f"  {arrow} {fname}: {direction} (SHAP: {sv:+.3f})")

        # Counterfactual: feature with largest positive SHAP contribution
        pos_indices = [i for i, sv in enumerate(shap_vals) if sv > 0]
        if pos_indices:
            top_pos_idx = max(pos_indices, key=lambda i: shap_vals[i])
            top_feature = feature_names[top_pos_idx]
            top_shap = shap_vals[top_pos_idx]
            top_val = feature_vals[top_pos_idx]

            # Linear approximation: find delta that would flip sign of SHAP contribution
            if abs(top_val) > 1e-8:
                # delta such that new_val = top_val - top_shap (crude linear approximation)
                new_val = top_val - top_shap / (top_shap / top_val)
            else:
                new_val = top_val - top_shap

            counterfactual = (
                f"Counterfactual: Risk forecast would change to STABLE if\n"
                f"  {top_feature} improved from {top_val:.3f} to above {new_val:.3f}."
            )
        else:
            counterfactual = "Counterfactual: No dominant positive risk driver identified."

        width = 69
        border = "─" * width
        lines = [
            f"┌{border}┐",
            f"│ {ticker} — Risk Assessment ({today}){' ' * (width - len(ticker) - len(today) - 23)}│",
            f"│ Current risk level: {risk_label}{' ' * (width - 21 - len(risk_label))}│",
            f"│{' ' * width}│",
            f"│ Quantitative metrics:{' ' * (width - 22)}│",
            f"│   • 5-day VaR  (95%):  {var_val:.2%}{' ' * (width - 26 - len(f'{var_val:.2%}'))}│",
            f"│   • 5-day CVaR (95%): {cvar_val:.2%}{' ' * (width - 26 - len(f'{cvar_val:.2%}'))}│",
            f"│{' ' * width}│",
            f"│ Sentiment (past 7 days): {sent_label} (score: {sentiment_score:.2f}){' ' * max(0, width - 27 - len(sent_label) - len(f'{sentiment_score:.2f}'))}│",
            f"│{' ' * width}│",
            f"│ Risk forecast (next {config.FORECAST_HORIZON} days): {forecast.label} (confidence: {confidence:.0%}){' ' * max(0, width - 22 - len(forecast.label) - len(f'{confidence:.0%}') - 16)}│",
            f"│{' ' * width}│",
            f"│ Key drivers:{' ' * (width - 13)}│",
        ]
        for dl in driver_lines:
            pad = width - len(dl)
            lines.append(f"│{dl}{' ' * pad}│")
        lines.append(f"│{' ' * width}│")
        for cl in counterfactual.split("\n"):
            pad = width - len(cl)
            lines.append(f"│ {cl}{' ' * max(0, pad - 1)}│")
        lines.append(f"└{border}┘")

        return "\n".join(lines)

    def generate_portfolio_summary(
        self,
        risk_metrics: RiskMetrics,
        ticker_summaries: list[str],
    ) -> str:
        """
        Generate portfolio-level summary combining all tickers.

        Args:
            risk_metrics:    RiskMetrics from RiskEngine.
            ticker_summaries: List of per-ticker summary strings.

        Returns:
            Multi-line string with portfolio overview and asset breakdown.
        """
        today = date.today().isoformat()
        border = "═" * 51

        # Extract per-ticker info from ticker_summaries (parse label and forecast)
        # We reconstruct from risk_metrics directly for accuracy
        tickers = list(risk_metrics.var_95.keys())

        asset_lines = []
        attention_assets = []
        for ticker in tickers:
            label = risk_metrics.risk_label[ticker]
            var_val = risk_metrics.var_95[ticker]
            # Find forecast from summaries (grep for ticker pattern)
            forecast_str = "UNKNOWN"
            for summary in ticker_summaries:
                if f"{ticker} — Risk Assessment" in summary:
                    for line in summary.split("\n"):
                        if "Risk forecast" in line:
                            if "INCREASING" in line:
                                forecast_str = "INCREASING"
                            elif "STABLE" in line:
                                forecast_str = "STABLE"
                            break
                    break

            forecast_tag = ""
            if label in ("RED", "YELLOW") or forecast_str == "INCREASING":
                attention_assets.append(
                    f"{ticker} ({label}{'↑' if forecast_str == 'INCREASING' else ''})"
                )
            asset_lines.append(
                f"  {ticker:<6} [{label:<6}]   VaR: {var_val:.2%}   Forecast: {forecast_str}"
            )

        attention_str = (
            "Assets requiring attention: " + ", ".join(attention_assets)
            if attention_assets else "All assets within normal risk parameters."
        )

        lines = [
            border,
            f"PORTFOLIO RISK SUMMARY — {today}",
            border,
            f"Overall risk level: {risk_metrics.portfolio_label}",
            f"Portfolio 5-day VaR  (95%): {risk_metrics.portfolio_var:.2%}",
            f"Portfolio 5-day CVaR (95%): {risk_metrics.portfolio_cvar:.2%}",
            "",
            "Asset breakdown:",
            *asset_lines,
            "",
            attention_str,
            border,
        ]
        return "\n".join(lines)

    def generate_report_markdown(
        self,
        portfolio_summary: str,
        ticker_summaries: list[str],
        output_path: str,
    ) -> None:
        """
        Write full markdown report to output_path.

        Args:
            portfolio_summary: Portfolio-level summary string.
            ticker_summaries:  List of per-ticker summary strings.
            output_path:       File path for the markdown report.

        Structure:
            # Portfolio Risk Report
            ## Generated: {date}
            ## Portfolio Overview
            {portfolio_summary}
            ## Individual Asset Analysis
            ### {ticker}
            {summary}
            ## Methodology
            ## Disclaimer
        """
        today = date.today().isoformat()

        sections = [
            "# Portfolio Risk Report",
            f"## Generated: {today}",
            "",
            "## Portfolio Overview",
            "",
            "```",
            portfolio_summary,
            "```",
            "",
            "## Individual Asset Analysis",
            "",
        ]

        for summary in ticker_summaries:
            # Extract ticker from summary
            ticker = "Unknown"
            for line in summary.split("\n"):
                if "— Risk Assessment" in line:
                    ticker = line.split("│")[-1].strip().split("—")[0].strip() if "│" in line else "Unknown"
                    # More robust extraction
                    for part in line.split():
                        if part and part[0].isupper() and "─" not in part and "│" not in part:
                            ticker = part
                            break
                    break
            sections.append(f"### {ticker}")
            sections.append("")
            sections.append("```")
            sections.append(summary)
            sections.append("```")
            sections.append("")

        sections += [
            "## Methodology",
            "",
            "**Value at Risk (VaR):** Historical simulation VaR estimates the maximum expected "
            "loss over a 5-day horizon at 95% confidence, computed from daily log returns. "
            "The 1-day VaR is scaled by √5 to obtain the 5-day figure.",
            "",
            "**Conditional VaR (CVaR / Expected Shortfall):** CVaR measures the expected loss "
            "in the worst 5% of scenarios, providing a more complete picture of tail risk than "
            "VaR alone. It is always greater than or equal to VaR.",
            "",
            "**FinBERT Sentiment Analysis:** Financial news headlines and descriptions are scored "
            "using FinBERT (ProsusAI/finbert), a BERT model fine-tuned on financial text. "
            "The net sentiment score = positive_probability − negative_probability ∈ [−1, 1].",
            "",
            "**SHAP Explainability:** Gradient boosting / random forest predictions are explained "
            "using SHAP (SHapley Additive exPlanations) TreeExplainer, which decomposes each "
            "prediction into signed feature contributions that sum to the model output.",
            "",
            "## Disclaimer",
            "",
            "This report is for educational purposes only and does not constitute financial advice. "
            "Risk metrics are computed from historical data and do not guarantee future performance. "
            "Yale CS 5580 course project — not intended for production use.",
        ]

        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(sections))

        logger.info("Report written to %s", output_path)
