import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(label: ArrayLike, ai_prob: ArrayLike) -> dict[str, float]:
    labels = np.asarray(label, dtype=np.int64)
    probabilities = np.asarray(ai_prob, dtype=np.float64)
    predicted = (probabilities >= 0.5).astype(np.int64)

    both_classes = len(np.unique(labels)) == 2

    return {
        "n": int(labels.size),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": (float(balanced_accuracy_score(labels, predicted)) if both_classes else float("nan")),
        "precision": float(precision_score(labels, predicted, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
        "recall": float(recall_score(labels, predicted, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
        "f1": float(f1_score(labels, predicted, zero_division=0.0)),  # pyright: ignore[reportArgumentType]
        "roc_auc": float(roc_auc_score(labels, probabilities)) if both_classes else float("nan"),
    }


def report(predictions: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """Pooled metrics plus one row per dataset (this is where held-out sets show up)."""
    overall = metrics(predictions["label"], predictions["ai_prob"])
    per_dataset = pd.DataFrame(
        [
            {"dataset": str(name), **metrics(group["label"], group["ai_prob"])}
            for name, group in predictions.groupby("dataset")
        ]
    )
    return overall, per_dataset
