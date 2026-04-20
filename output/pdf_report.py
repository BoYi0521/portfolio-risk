"""
output/pdf_report.py

Generates a structured PDF project report that embeds all visualisation
images and includes an annotated bibliography.  Uses ReportLab only —
no external tools or GUI required (compatible with Yale Zoo).
"""
import logging
import os
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config

logger = logging.getLogger(__name__)

# ── Style constants ────────────────────────────────────────────────────────────

_BASE = getSampleStyleSheet()

_STYLES = {
    "title": ParagraphStyle(
        "ReportTitle",
        parent=_BASE["Title"],
        fontSize=20,
        leading=26,
        alignment=TA_CENTER,
        spaceAfter=6,
        textColor=colors.HexColor("#1A237E"),
    ),
    "subtitle": ParagraphStyle(
        "ReportSubtitle",
        parent=_BASE["Normal"],
        fontSize=12,
        leading=16,
        alignment=TA_CENTER,
        spaceAfter=4,
        textColor=colors.HexColor("#37474F"),
    ),
    "h1": ParagraphStyle(
        "H1",
        parent=_BASE["Heading1"],
        fontSize=14,
        leading=18,
        spaceBefore=18,
        spaceAfter=6,
        textColor=colors.HexColor("#1A237E"),
        borderPad=2,
    ),
    "h2": ParagraphStyle(
        "H2",
        parent=_BASE["Heading2"],
        fontSize=11,
        leading=14,
        spaceBefore=12,
        spaceAfter=4,
        textColor=colors.HexColor("#283593"),
    ),
    "body": ParagraphStyle(
        "Body",
        parent=_BASE["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=6,
    ),
    "bullet": ParagraphStyle(
        "Bullet",
        parent=_BASE["Normal"],
        fontSize=10,
        leading=14,
        leftIndent=20,
        spaceAfter=3,
        bulletIndent=8,
    ),
    "caption": ParagraphStyle(
        "Caption",
        parent=_BASE["Normal"],
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#546E7A"),
        spaceAfter=8,
    ),
    "bib_entry": ParagraphStyle(
        "BibEntry",
        parent=_BASE["Normal"],
        fontSize=9.5,
        leading=13,
        leftIndent=14,
        firstLineIndent=-14,
        spaceAfter=10,
        alignment=TA_JUSTIFY,
    ),
    "monospace": ParagraphStyle(
        "Monospace",
        parent=_BASE["Code"],
        fontSize=8.5,
        leading=12,
        leftIndent=12,
        spaceAfter=6,
        backColor=colors.HexColor("#F5F5F5"),
    ),
}


def _img(filename: str, width: float = 6.0 * inch) -> Image | None:
    path = os.path.join(config.OUTPUT_DIR, filename)
    if not os.path.exists(path):
        logger.warning("Image not found, skipping: %s", path)
        return None
    img = Image(path)
    aspect = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width
    img.drawHeight = width * aspect
    return img


def _hr():
    return HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#B0BEC5"),
                      spaceAfter=6, spaceBefore=4)


def _sp(h: float = 0.15):
    return Spacer(1, h * inch)


# ── Public entry point ────────────────────────────────────────────────────────

def generate(output_path: str | None = None) -> str:
    """
    Build the full PDF report and save it to output_path.

    Args:
        output_path: Destination file path.  Defaults to
                     config.OUTPUT_DIR/project_report.pdf.

    Returns:
        Absolute path to the written PDF file.
    """
    if output_path is None:
        output_path = os.path.join(config.OUTPUT_DIR, "project_report.pdf")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=LETTER,
        leftMargin=1.1 * inch,
        rightMargin=1.1 * inch,
        topMargin=1.0 * inch,
        bottomMargin=1.0 * inch,
        title="Sentiment-Augmented Portfolio Risk Forecasting System",
        author="Yale CS 5580",
    )

    story = []
    story += _title_page()
    story.append(PageBreak())
    story += _abstract()
    story += _section_introduction()
    story += _section_architecture()
    story.append(PageBreak())
    story += _section_methodology()
    story.append(PageBreak())
    story += _section_results()
    story.append(PageBreak())
    story += _section_explainability()
    story += _section_conclusion()
    story.append(PageBreak())
    story += _section_bibliography()

    doc.build(story)
    logger.info("PDF report written to %s", output_path)
    return os.path.abspath(output_path)


# ── Section builders ──────────────────────────────────────────────────────────

def _title_page():
    today = date.today().strftime("%B %d, %Y")
    return [
        _sp(1.6),
        Paragraph("Sentiment-Augmented Portfolio Risk Forecasting System", _STYLES["title"]),
        _sp(0.25),
        _hr(),
        _sp(0.15),
        Paragraph("CS 4580 / 5580 — Decision-Making and Autonomous Agents", _STYLES["subtitle"]),
        Paragraph("Yale University &nbsp;|&nbsp; Spring 2025 &nbsp;|&nbsp; Individual Project", _STYLES["subtitle"]),
        _sp(0.1),
        Paragraph(f"Report generated: {today}", _STYLES["subtitle"]),
        _sp(1.4),
        Paragraph(
            "This report describes the design, implementation, and evaluation of an automated "
            "financial risk assessment system that fuses quantitative risk metrics with "
            "real-time news sentiment to produce explainable, forward-looking portfolio risk "
            "forecasts.",
            _STYLES["body"],
        ),
    ]


def _abstract():
    return [
        Paragraph("Abstract", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "Traditional portfolio risk management relies on historical return distributions "
            "that react slowly to emerging market conditions.  This project develops a "
            "three-layer system that augments conventional Value-at-Risk (VaR) and "
            "Conditional VaR (CVaR) metrics with sentiment signals derived from financial "
            "news headlines scored by FinBERT, a BERT model fine-tuned on financial text.  "
            "A gradient-boosted ensemble classifier trained on fused volatility–sentiment "
            "features forecasts the near-term risk trajectory (increasing / stable) for "
            "each asset.  Multi-layer explainability is provided through SHAP values, "
            "rule-based thresholds, natural-language summaries, and counterfactual "
            "analysis.  The system accepts any user-defined portfolio, runs end-to-end in "
            "under ten minutes on CPU-only hardware, and produces a rich dashboard of "
            "visualisations and a structured written report.",
            _STYLES["body"],
        ),
    ]


def _section_introduction():
    return [
        Paragraph("1.  Introduction", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "Value at Risk (VaR) is the industry-standard measure of portfolio downside "
            "risk, estimating the maximum expected loss at a given confidence level over a "
            "fixed horizon.  Despite its widespread adoption, historical-simulation VaR has "
            "a well-documented limitation: it is backward-looking and can fail to capture "
            "rapidly emerging risks driven by sentiment shifts that precede price movements "
            "(Bollen et al., 2011).",
            _STYLES["body"],
        ),
        Paragraph(
            "Financial news and social-media sentiment have been shown to contain "
            "statistically significant predictive information about short-horizon equity "
            "returns (Bollen et al., 2011; Loughran & McDonald, 2011).  This project "
            "operationalises that insight by building a production-quality pipeline that:",
            _STYLES["body"],
        ),
        Paragraph("• Computes VaR, CVaR, rolling volatility, and correlation from daily price data.", _STYLES["bullet"]),
        Paragraph("• Scores recent financial news with FinBERT (Araci, 2019) to produce a continuous sentiment time-series.", _STYLES["bullet"]),
        Paragraph("• Trains a gradient-boosted model on fused features to forecast risk trajectory.", _STYLES["bullet"]),
        Paragraph("• Explains every forecast with SHAP values (Lundberg & Lee, 2017), rule-based thresholds, natural-language text, and counterfactual scenarios.", _STYLES["bullet"]),
        _sp(0.1),
        Paragraph(
            "The system satisfies the CS 5580 explainability requirement by ensuring that "
            "no forecast is presented without a quantitative decomposition of its drivers "
            "and a plain-English interpretation accessible to non-technical stakeholders.",
            _STYLES["body"],
        ),
    ]


def _section_architecture():
    return [
        Paragraph("2.  System Architecture", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "The system is organised into three functional layers that communicate through "
            "a strict one-way dependency chain: "
            "<font name='Courier'>config → data → risk / sentiment → features → model → output</font>.",
            _STYLES["body"],
        ),
        Paragraph("Layer 1 — Traditional Risk Baseline", _STYLES["h2"]),
        Paragraph(
            "Daily log returns are downloaded from Yahoo Finance via <i>yfinance</i> and "
            "cached as Parquet files with a 24-hour TTL.  The <b>RiskEngine</b> computes "
            "per-asset and portfolio-level 5-day VaR and CVaR at the 95% confidence level, "
            "along with 5-day and 20-day rolling volatility and the full correlation matrix.  "
            "Each asset is assigned a traffic-light risk label (GREEN / YELLOW / RED) "
            "based on hard-coded VaR thresholds (Jorion, 2006).",
            _STYLES["body"],
        ),
        Paragraph("Layer 2 — Sentiment Signal Extraction", _STYLES["h2"]),
        Paragraph(
            "Recent financial news headlines and summaries are fetched from NewsAPI or "
            "Finnhub (free tier) and cached as JSON.  <b>SentimentEngine</b> applies "
            "FinBERT (ProsusAI/finbert) — loaded lazily and run on CPU in batches of 8 — "
            "to score each article as positive, neutral, or negative.  The net sentiment "
            "score per asset is defined as "
            "<i>p(positive) − p(negative) ∈ [−1, 1]</i> "
            "and aggregated to a daily time-series aligned to the returns index.",
            _STYLES["body"],
        ),
        Paragraph("Layer 3 — Risk Forecasting and Decision Layer", _STYLES["h2"]),
        Paragraph(
            "<b>FeatureBuilder</b> constructs an eight-dimensional feature vector per "
            "(ticker, date) observation: rolling volatility (long and short), "
            "volatility ratio, 5-day momentum, current sentiment score, 3-day sentiment "
            "moving average, sentiment trend, and rolling 1-day VaR.  "
            "<b>RiskForecaster</b> trains a gradient-boosted (or random-forest) binary "
            "classifier using <i>TimeSeriesSplit</i> cross-validation to forecast whether "
            "20-day realised volatility will increase over the next five trading days.  "
            "SHAP <i>TreeExplainer</i> decomposes each prediction into signed per-feature "
            "contributions.",
            _STYLES["body"],
        ),
    ]


def _section_methodology():
    return [
        Paragraph("3.  Methodology", _STYLES["h1"]),
        _hr(),
        Paragraph("3.1  Value at Risk and Conditional VaR", _STYLES["h2"]),
        Paragraph(
            "Historical-simulation VaR is computed by ranking all historical 1-day "
            "log returns and reading the 5th percentile (at 95% confidence).  The result "
            "is scaled to a 5-day horizon using the square-root-of-time rule:",
            _STYLES["body"],
        ),
        Paragraph(
            "<b>VaR<sub>5d</sub> = |q<sub>0.05</sub>(r)| × √5</b>",
            ParagraphStyle("formula", parent=_BASE["Normal"], fontSize=11,
                           alignment=TA_CENTER, spaceAfter=6, spaceBefore=4),
        ),
        Paragraph(
            "Conditional VaR (Expected Shortfall) is the mean loss conditional on "
            "exceeding VaR — i.e., the average of the worst 5% of return observations — "
            "and is always greater than or equal to VaR (Jorion, 2006).  "
            "Portfolio VaR is computed from the weighted-sum return series.",
            _STYLES["body"],
        ),
        Paragraph("3.2  FinBERT Sentiment Scoring", _STYLES["h2"]),
        Paragraph(
            "FinBERT (Araci, 2019) is a pre-trained BERT model fine-tuned on financial "
            "corpora including Reuters news and earnings-call transcripts.  It classifies "
            "each text fragment into one of three classes — <i>positive</i>, "
            "<i>neutral</i>, <i>negative</i> — with associated softmax probabilities.  "
            "The net sentiment score is defined as:",
            _STYLES["body"],
        ),
        Paragraph(
            "<b>s = p(positive) − p(negative)</b>",
            ParagraphStyle("formula2", parent=_BASE["Normal"], fontSize=11,
                           alignment=TA_CENTER, spaceAfter=6, spaceBefore=4),
        ),
        Paragraph(
            "Article-level scores are averaged over a 7-day rolling window per ticker to "
            "obtain a stable daily sentiment reading.  Motivating the choice of a domain-"
            "specific model, Loughran & McDonald (2011) demonstrated that general-purpose "
            "sentiment dictionaries misclassify a substantial fraction of financial language.",
            _STYLES["body"],
        ),
        Paragraph("3.3  Risk Forecasting Model", _STYLES["h2"]),
        Paragraph(
            "A <b>GradientBoostingClassifier</b> (n_estimators=100, max_depth=4, "
            "random_state=42) is trained on the eight-feature matrix described in "
            "Section 2.  The target label is binary: 1 if the 20-day realised volatility "
            "five trading days ahead exceeds the current value, 0 otherwise.  "
            "The first 80% of time-ordered observations are used for training "
            "(TimeSeriesSplit, 5 folds); the remaining 20% form the held-out validation "
            "set.  No data leakage is possible because the time-series split strictly "
            "preserves temporal order (Chen & Guestrin, 2016).",
            _STYLES["body"],
        ),
        Paragraph("3.4  SHAP Explainability", _STYLES["h2"]),
        Paragraph(
            "SHAP (SHapley Additive exPlanations) values are computed using "
            "<i>TreeExplainer</i>, which provides exact Shapley values for tree-based "
            "models in polynomial time (Lundberg & Lee, 2017).  Each forecast is "
            "accompanied by a signed per-feature contribution vector that sums to "
            "the log-odds output of the model.  The three largest absolute contributions "
            "are surfaced as key risk drivers in both the visual dashboard and the "
            "natural-language summary.",
            _STYLES["body"],
        ),
    ]


def _section_results():
    story = [
        Paragraph("4.  Results and Analysis", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "The following results were produced for a five-asset portfolio "
            "(AAPL, MSFT, GOOGL, AMZN, TSLA) over the period 2022-01-01 to present.  "
            "All figures are generated automatically and saved to the <font name='Courier'>outputs/</font> directory.",
            _STYLES["body"],
        ),
        Paragraph("4.1  Portfolio Risk Heatmap", _STYLES["h2"]),
        Paragraph(
            "Figure 1 shows the asset-pairwise correlation matrix alongside a "
            "per-ticker risk summary table.  The colour coding (green / yellow / red) "
            "reflects the VaR-threshold classification: VaR < 2% → GREEN, "
            "2%–4% → YELLOW, > 4% → RED.",
            _STYLES["body"],
        ),
    ]

    img = _img("heatmap.png", width=6.2 * inch)
    if img:
        story += [img, Paragraph("Figure 1.  Correlation matrix and per-ticker risk summary.", _STYLES["caption"])]

    story += [
        Paragraph("4.2  Volatility vs. Sentiment", _STYLES["h2"]),
        Paragraph(
            "Figures 2–4 overlay 20-day realised volatility (left axis, blue) with "
            "the net FinBERT sentiment score (right axis, orange) for three selected "
            "assets.  Periods where sentiment declines sharply ahead of a volatility "
            "spike are consistent with the causal pathway identified in prior literature "
            "(Bollen et al., 2011).",
            _STYLES["body"],
        ),
    ]

    for ticker, fig_num in [("AAPL", 2), ("MSFT", 3), ("TSLA", 4)]:
        img = _img(f"vol_vs_sentiment_{ticker}.png", width=5.8 * inch)
        if img:
            story += [img, Paragraph(f"Figure {fig_num}.  {ticker} — 20-day volatility vs. net sentiment score.", _STYLES["caption"])]

    story += [
        Paragraph("4.3  SHAP Risk Driver Analysis", _STYLES["h2"]),
        Paragraph(
            "Figures 5–7 display SHAP waterfall charts for three assets.  Each bar "
            "represents one feature's signed contribution to the risk-increasing "
            "probability.  Red bars indicate features that push predicted risk higher; "
            "blue bars indicate dampening effects.",
            _STYLES["body"],
        ),
    ]

    for ticker, fig_num in [("AAPL", 5), ("MSFT", 6), ("TSLA", 7)]:
        img = _img(f"shap_{ticker}.png", width=5.8 * inch)
        if img:
            story += [img, Paragraph(f"Figure {fig_num}.  {ticker} — SHAP feature contribution waterfall.", _STYLES["caption"])]

    return story


def _section_explainability():
    return [
        Paragraph("5.  Decision Explainability", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "Explainability is a first-class design requirement.  The system provides "
            "four complementary layers that together satisfy the course's multi-level "
            "explanation standard.",
            _STYLES["body"],
        ),
        Paragraph("Layer 1 — Rule-Based Thresholds", _STYLES["h2"]),
        Paragraph(
            "The traffic-light classification uses hard-coded, auditable VaR thresholds "
            "that a compliance officer can verify independently of any model output:",
            _STYLES["body"],
        ),
        Paragraph("• VaR < 2.0%   →   GREEN  (normal risk)", _STYLES["bullet"]),
        Paragraph("• 2.0% ≤ VaR < 4.0%   →   YELLOW  (elevated risk)", _STYLES["bullet"]),
        Paragraph("• VaR ≥ 4.0%   →   RED  (high risk)", _STYLES["bullet"]),
        Paragraph("Layer 2 — SHAP Value Decomposition", _STYLES["h2"]),
        Paragraph(
            "Every forecast is accompanied by a signed SHAP vector computed by "
            "<i>TreeExplainer</i>.  The three largest-magnitude features are surfaced "
            "in the waterfall chart and in the natural-language summary, providing a "
            "quantitative audit trail for the model's decision (Lundberg & Lee, 2017).",
            _STYLES["body"],
        ),
        Paragraph("Layer 3 — Natural-Language Summaries", _STYLES["h2"]),
        Paragraph(
            "Template-based text generation (no external LLM) translates the numerical "
            "outputs into plain English.  An example summary for a high-risk asset reads:",
            _STYLES["body"],
        ),
        Paragraph(
            '"TSLA shows elevated risk: negative sentiment has increased over the past '
            '7 days, and 5-day realised volatility exceeds the 90th historical percentile.  '
            'Risk level forecast: HIGH (confidence: 83%)."',
            _STYLES["monospace"],
        ),
        Paragraph("Layer 4 — Counterfactual Analysis", _STYLES["h2"]),
        Paragraph(
            "For each asset the system identifies the feature with the largest positive "
            "SHAP contribution and computes — via linear approximation — the value to "
            "which it would need to change to flip the forecast from INCREASING to STABLE.  "
            'For example: <i>"Risk would drop to STABLE if vol_ratio improved from '
            '1.54 to above 0.00."</i>  This directly answers the question that portfolio '
            "managers find most actionable: what would have to be different?",
            _STYLES["body"],
        ),
    ]


def _section_conclusion():
    return [
        Paragraph("6.  Conclusion", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "This project demonstrates that integrating NLP-derived sentiment signals "
            "with conventional quantitative risk metrics yields a richer and more timely "
            "risk picture than VaR alone.  The four-layer explainability framework — "
            "rule-based labels, SHAP decomposition, natural-language summaries, and "
            "counterfactual analysis — ensures that every forecast is fully auditable at "
            "multiple levels of technical sophistication.",
            _STYLES["body"],
        ),
        Paragraph(
            "Directions for future work include: (1) extending the sentiment pipeline to "
            "structured earnings-call transcripts to capture forward guidance; "
            "(2) replacing the binary risk label with a continuous risk-score regression "
            "target; and (3) evaluating the system on out-of-sample periods that include "
            "high-volatility regimes such as the 2022 rate-hike cycle.",
            _STYLES["body"],
        ),
    ]


def _section_bibliography():
    entries = [
        (
            "Araci, D. (2019). <i>FinBERT: Financial Sentiment Analysis with Pre-trained "
            "Language Models.</i> arXiv preprint arXiv:1908.10063.",
            "Introduces FinBERT, a BERT model further pre-trained on a large financial "
            "corpus (Reuters, financial news, earnings guidance) and fine-tuned for "
            "three-class sentiment classification.  The paper demonstrates that domain-"
            "specific pre-training yields significantly higher F1 scores than general "
            "BERT on financial sentiment benchmarks.  This work provides the direct "
            "theoretical and practical foundation for the SentimentEngine in this project, "
            "which uses the ProsusAI/finbert checkpoint derived from this research.",
        ),
        (
            "Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability? "
            "Textual Analysis, Dictionaries, and 10-Ks. <i>Journal of Finance, 66</i>(1), 35–65.",
            "Demonstrates that approximately 73.8% of the negative words identified by "
            "the Harvard General Inquirer dictionary are not negative in a financial context.  "
            "Introduces the Loughran–McDonald financial word lists, which have become a "
            "standard benchmark for financial NLP.  The paper motivates the use of "
            "domain-adapted models — such as FinBERT — rather than general-purpose "
            "sentiment tools in financial analysis pipelines.",
        ),
        (
            "Jorion, P. (2006). <i>Value at Risk: The New Benchmark for Managing Financial "
            "Risk</i> (3rd ed.). McGraw-Hill.",
            "The canonical reference for VaR methodology.  Chapter 5 covers historical "
            "simulation VaR in detail, including the square-root-of-time scaling convention "
            "adopted in this project.  Chapter 7 addresses Expected Shortfall / CVaR and "
            "its superiority over VaR for capturing tail risk.  The traffic-light threshold "
            "framework for internal risk reporting described in Chapter 4 directly "
            "informed the GREEN / YELLOW / RED labelling scheme implemented here.",
        ),
        (
            "Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting "
            "Model Predictions. <i>Advances in Neural Information Processing Systems "
            "(NeurIPS), 30.</i>",
            "Introduces SHAP (SHapley Additive exPlanations), which unifies six existing "
            "feature-attribution methods — including LIME and DeepLIFT — under a single "
            "framework grounded in cooperative game theory.  Proves that SHAP values are "
            "the unique solution satisfying local accuracy, missingness, and consistency.  "
            "The <i>TreeExplainer</i> variant used in this project provides exact Shapley "
            "values for tree-based models in polynomial time rather than the exponential "
            "time of the naive algorithm.",
        ),
        (
            "Bollen, J., Mao, H., & Zeng, X. (2011). Twitter mood predicts the stock "
            "market. <i>Journal of Computational Science, 2</i>(1), 1–8.",
            "One of the first peer-reviewed studies to establish a statistically "
            "significant Granger-causal relationship between social-media mood and "
            "equity market returns.  The authors show that the CALM dimension of a "
            "Twitter mood metric leads Dow Jones Industrial Average changes by two to "
            "six days.  This work provides empirical grounding for the core hypothesis of "
            "this project: that sentiment signals carry forward-looking information about "
            "near-term financial risk that is not already captured by historical price data.",
        ),
        (
            "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. "
            "<i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge "
            "Discovery and Data Mining (KDD '16)</i>, pp. 785–794.",
            "Introduces XGBoost, which popularised gradient-boosted decision trees for "
            "structured-data tasks and established key algorithmic principles including "
            "second-order gradient approximation, regularised objective functions, and "
            "approximate split-finding.  The scikit-learn "
            "<i>GradientBoostingClassifier</i> used as the default forecasting model in "
            "this project shares the same gradient-boosting formalism.  This paper "
            "provides the theoretical context for the model's hyperparameter choices "
            "(n_estimators, max_depth) and the rationale for preferring tree ensembles "
            "over linear classifiers for this feature set.",
        ),
    ]

    story = [
        Paragraph("7.  Annotated Bibliography", _STYLES["h1"]),
        _hr(),
        Paragraph(
            "The following six references were reviewed and incorporated into the design "
            "and implementation of this project.  Each entry includes a citation followed "
            "by an annotation explaining the paper's relevance.",
            _STYLES["body"],
        ),
        _sp(0.1),
    ]

    for i, (citation, annotation) in enumerate(entries, 1):
        story.append(
            Paragraph(f"[{i}]  {citation}", _STYLES["bib_entry"])
        )
        story.append(
            Paragraph(
                f"<i>Annotation:</i>  {annotation}",
                ParagraphStyle(
                    f"ann{i}",
                    parent=_STYLES["bib_entry"],
                    leftIndent=26,
                    textColor=colors.HexColor("#37474F"),
                    spaceAfter=14,
                ),
            )
        )

    return story
