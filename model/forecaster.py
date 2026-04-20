"""
model/forecaster.py

Trains a gradient boosting or random forest classifier to forecast
whether portfolio risk will increase in the next N trading days.
Uses SHAP for explainability.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report

import config

np.random.seed(config.RANDOM_STATE)
logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    ticker: str
    label: str            # "INCREASING" | "STABLE"
    probability: float    # probability that label == "INCREASING"
    shap_values: np.ndarray        # shape (n_features,), signed contribution per feature
    feature_names: list[str]
    feature_values: np.ndarray     # shape (n_features,), actual feature values used


class RiskForecaster:
    """
    Trains one classifier shared across all tickers.
    At prediction time, per-ticker features are scored individually.
    """

    MODEL_CLASSES = {
        "rf":  RandomForestClassifier,
        "gbm": GradientBoostingClassifier,
    }

    def __init__(self, model_type: str = config.MODEL_TYPE):
        """
        Args:
            model_type: "rf" for RandomForest or "gbm" for GradientBoosting.

        Raises:
            ValueError: If model_type is not recognized.
        """
        if model_type not in self.MODEL_CLASSES:
            raise ValueError(f"model_type must be one of {list(self.MODEL_CLASSES.keys())}")
        self.model_type = model_type
        self.model = None
        self.explainer = None
        self._feature_names: list[str] = []
        self._cv_scores: np.ndarray = np.array([])
        self._train_report: str = ""

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Train the classifier on historical features and labels.

        Training procedure:
            1. Time-ordered split: first config.TRAIN_SPLIT fraction for train,
               remainder for validation. NO random shuffle — preserve time order.
            2. Instantiate model with n_estimators=100, random_state=config.RANDOM_STATE,
               max_depth=4 (for GBM), min_samples_leaf=5 (for RF).
            3. Cross-validate on training set with TimeSeriesSplit(n_splits=config.CV_SPLITS).
               Store mean accuracy in self._cv_scores.
            4. Fit final model on full training split.
            5. Evaluate on validation split, store classification_report in self._train_report.
            6. Build SHAP TreeExplainer: self.explainer = shap.TreeExplainer(self.model)
            7. Store self._feature_names = list(X.columns)

        Args:
            X: Feature matrix, shape (M, n_features). From FeatureBuilder.build().
               If X has a MultiIndex, reset_index(drop=True) before splitting.
            y: Label series, shape (M,). Same index as X.

        Logs:
            INFO: "CV accuracy: {mean:.3f} ± {std:.3f}"
            INFO: Validation classification report

        Raises:
            ValueError: If X is empty or has fewer than 50 rows.
        """
        if len(X) < 50:
            raise ValueError(
                f"Training requires at least 50 rows, got {len(X)}. "
                "Expand date range or add more tickers."
            )

        # Reset MultiIndex if present
        if isinstance(X.index, pd.MultiIndex):
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)

        self._feature_names = list(X.columns)
        n_train = int(len(X) * config.TRAIN_SPLIT)

        X_train, X_val = X.iloc[:n_train], X.iloc[n_train:]
        y_train, y_val = y.iloc[:n_train], y.iloc[n_train:]

        # Instantiate model
        if self.model_type == "gbm":
            model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                random_state=config.RANDOM_STATE,
            )
        else:  # rf
            model = RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=5,
                random_state=config.RANDOM_STATE,
            )

        # Cross-validate on training split
        tscv = TimeSeriesSplit(n_splits=config.CV_SPLITS)
        cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy")
        self._cv_scores = cv_scores
        logger.info("CV accuracy: %.3f ± %.3f", cv_scores.mean(), cv_scores.std())

        # Fit on full training set
        model.fit(X_train, y_train)
        self.model = model

        # Evaluate on validation set
        if len(X_val) > 0:
            y_pred = model.predict(X_val)
            report = classification_report(y_val, y_pred, zero_division=0)
            self._train_report = report
            logger.info("Validation report:\n%s", report)
        else:
            self._train_report = "No validation set (all data used for training)."

        # Build SHAP explainer
        self.explainer = shap.TreeExplainer(self.model)
        logger.info("SHAP TreeExplainer built.")

    def predict(self, X_latest: pd.DataFrame) -> list[ForecastResult]:
        """
        Predict risk trajectory for the latest feature snapshot.

        Args:
            X_latest: DataFrame shape (n_tickers, n_features).
                      Index = ticker symbols.
                      From FeatureBuilder.build_latest().

        Returns:
            List of ForecastResult, one per ticker.

        Label logic:
            prob = model.predict_proba(row)[class_1_index]
            label = "INCREASING" if prob >= 0.5 else "STABLE"

        SHAP logic:
            shap_vals = explainer.shap_values(row)[1]  # class 1 = risk increasing
            Store raw signed SHAP values (not abs).

        Raises:
            RuntimeError: If train() has not been called yet.
        """
        if self.model is None or self.explainer is None:
            raise RuntimeError(
                "Model is not trained. Call train() before predict()."
            )

        results: list[ForecastResult] = []
        classes = list(self.model.classes_)
        class_1_idx = classes.index(1) if 1 in classes else -1

        for ticker in X_latest.index:
            row = X_latest.loc[[ticker]][self._feature_names]
            row_values = row.values

            proba = self.model.predict_proba(row_values)[0]
            prob_increasing = float(proba[class_1_idx]) if class_1_idx >= 0 else float(proba[-1])
            label = "INCREASING" if prob_increasing >= 0.5 else "STABLE"

            # SHAP values
            shap_output = self.explainer.shap_values(row_values)
            # SHAP output format varies by model type and SHAP version:
            #   Old SHAP + RF:  list of arrays, one per class, each (n_samples, n_features)
            #   New SHAP + RF:  ndarray of shape (n_samples, n_features, n_classes)
            #   GBM (any):      ndarray of shape (n_samples, n_features)
            sv_idx = class_1_idx if class_1_idx >= 0 else -1
            if isinstance(shap_output, list):
                shap_vals = np.array(shap_output[sv_idx][0])
            else:
                arr = np.array(shap_output)
                if arr.ndim == 3:
                    # (n_samples, n_features, n_classes) → pick class 1, first sample
                    shap_vals = arr[0, :, sv_idx]
                else:
                    # (n_samples, n_features) → GBM
                    shap_vals = arr[0]

            results.append(
                ForecastResult(
                    ticker=ticker,
                    label=label,
                    probability=prob_increasing,
                    shap_values=shap_vals,
                    feature_names=self._feature_names,
                    feature_values=row_values[0],
                )
            )

        return results

    def get_training_summary(self) -> str:
        """
        Return human-readable string of CV score and validation report.

        Returns:
            Multi-line string with model type, CV accuracy, and classification report.
        """
        return (
            f"Model: {self.model_type.upper()}\n"
            f"CV Accuracy: {self._cv_scores.mean():.3f} ± {self._cv_scores.std():.3f}\n\n"
            f"Validation Report:\n{self._train_report}"
        )
