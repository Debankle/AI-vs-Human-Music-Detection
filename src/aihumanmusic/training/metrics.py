from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from aihumanmusic.labels import Label


class ClassificationMetrics:
    @staticmethod
    def evaluate(
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        ai_score: np.ndarray | pd.Series,
        *,
        ai_prob: np.ndarray | pd.Series | None = None,
    ) -> dict[str, Any]:
        human = int(Label.HUMAN)
        ai = int(Label.AI)

        labels = np.asarray(y_true, dtype=np.int64)
        predicted = np.asarray(y_pred, dtype=np.int64)
        scores = np.asarray(ai_score, dtype=np.float64)

        if labels.ndim != 1 or predicted.ndim != 1 or scores.ndim != 1:
            raise ValueError("y_true, y_pred and ai_score must be one-dimensional")

        if not (len(labels) == len(predicted) == len(scores)):
            raise ValueError("y_true, y_pred and ai_score must have equal length")

        if len(labels) == 0:
            raise ValueError("Cannot calculate metrics for an empty test set")

        if not np.isin(labels, [human, ai]).all():
            raise ValueError("y_true contains unknown class labels")

        if not np.isin(predicted, [human, ai]).all():
            raise ValueError("y_pred contains unknown class labels")

        if not np.isfinite(scores).all():
            raise ValueError("AI scores contain NaN or infinite values")

        probabilities: np.ndarray | None = None

        if ai_prob is not None:
            probabilities = np.asarray(ai_prob, dtype=np.float64)

            if probabilities.ndim != 1 or len(probabilities) != len(labels):
                raise ValueError("ai_prob must be one-dimensional and match y_true")

            if not np.isfinite(probabilities).all():
                raise ValueError("Predicted probabilities contain NaN or infinite values")

            if ((probabilities < 0.0) | (probabilities > 1.0)).any():
                raise ValueError("Predicted probabilities must be in [0, 1]")

        tn, fp, fn, tp = confusion_matrix(
            labels,
            predicted,
            labels=[human, ai],
        ).ravel()

        binary_labels = (labels == ai).astype(np.int64)
        both_classes = len(np.unique(binary_labels)) == 2

        result: dict[str, Any] = {
            "tracks": len(labels),
            "human": int(np.sum(labels == human)),
            "ai": int(np.sum(labels == ai)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "balanced_accuracy": (float(balanced_accuracy_score(labels, predicted)) if both_classes else None),
            "precision_ai": float(precision_score(labels, predicted, pos_label=ai, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
            "recall_ai": float(recall_score(labels, predicted, pos_label=ai, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
            "specificity_human": (float(tn / (tn + fp)) if (tn + fp) > 0 else None),
            "f1_ai": float(f1_score(labels, predicted, pos_label=ai, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
            "roc_auc": (float(roc_auc_score(binary_labels, scores)) if both_classes else None),
            "average_precision_ai": (float(average_precision_score(binary_labels, scores)) if both_classes else None),
            "brier_score": (
                float(brier_score_loss(binary_labels, probabilities)) if probabilities is not None else None
            ),
            "log_loss": (
                float(
                    log_loss(
                        labels,
                        np.column_stack([1.0 - probabilities, probabilities]),
                        labels=[human, ai],
                    )
                )
                if probabilities is not None
                else None
            ),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

        return result

    @classmethod
    def evaluate_predictions(
        cls,
        predictions: pd.DataFrame,
    ) -> dict[str, Any]:
        return cls.evaluate(
            y_true=predictions["label"],
            y_pred=predictions["predicted_label"],
            ai_score=predictions["ai_score"],
            ai_prob=(predictions["ai_prob"] if "ai_prob" in predictions.columns else None),
        )

    @classmethod
    def by_dataset(
        cls,
        predictions: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []

        for dataset, group in predictions.groupby("dataset", sort=True):
            rows.append(
                {
                    "dataset": str(dataset),
                    **cls.evaluate_predictions(group),
                }
            )

        return pd.DataFrame(rows)
