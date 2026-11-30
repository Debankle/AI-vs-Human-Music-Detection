import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aihumanmusic.analysis.features.load import load_features
from aihumanmusic.paths import OUTPUTS_ROOT

from .config import DATASET_PROBE_FEATURE_SET_NAMES, DATASET_PROBE_MODELS, SEED
from .features import resolve_feature_set
from .splits import validate_input_data

PROBE_ROOT = OUTPUTS_ROOT / "training" / "dataset_probe"

TEST_FRACTION = 0.2


def _logreg() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )


def _extra_trees() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                ExtraTreesClassifier(
                    n_estimators=500,
                    class_weight="balanced",
                    min_samples_leaf=2,
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )


PROBE_MODELS: dict[str, Callable[[], Pipeline]] = {
    "logreg": _logreg,
    "extra_trees": _extra_trees,
}


def _score(y_test: pd.Series, predicted: np.ndarray, labels: list[str]) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0.0)),  # pyright: ignore[reportArgumentType]
        "classification_report": classification_report(
            y_test,
            predicted,
            labels=labels,
            output_dict=True,
            zero_division=0.0,  # pyright: ignore[reportArgumentType]
        ),
    }


def run_probe(data: pd.DataFrame, features: list[str], *, feature_set_name: str, model_name: str) -> Path:
    selected = resolve_feature_set(feature_set_name, features)
    x = data.loc[:, selected]
    y = data["dataset"].astype(str)

    counts: pd.Series = y.value_counts()
    rare: pd.Series = counts.loc[counts < 2]

    if not rare.empty:
        raise ValueError(
            "Every dataset needs at least two tracks for a stratified dataset probe. "
            f"Insufficient counts: {rare.to_dict()}"
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=y,
    )

    x_train = cast(pd.DataFrame, x_train)
    x_test = cast(pd.DataFrame, x_test)
    y_train = cast(pd.Series, y_train)
    y_test = cast(pd.Series, y_test)

    try:
        make_model = PROBE_MODELS[model_name]
    except KeyError as error:
        raise ValueError(f"Unknown probe model {model_name!r}") from error

    model = make_model()
    model.fit(x_train, y_train)

    predicted = model.predict(x_test)
    labels = sorted(y.unique().tolist())

    results: dict[str, Any] = {
        "task": "predict_dataset_from_features",
        "feature_set": feature_set_name,
        "features": selected,
        "model": model_name,
        "seed": SEED,
        "train_tracks": len(x_train),
        "test_tracks": len(x_test),
        "dataset_classes": labels,
        "majority_class_accuracy_baseline": float(y_test.value_counts(normalize=True).max()),
        "uniform_chance_accuracy_reference": 1.0 / len(labels),
        **_score(y_test, predicted, labels),
    }

    out = PROBE_ROOT / feature_set_name / model_name
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        confusion_matrix(y_test, predicted, labels=labels),
        index=pd.Index(labels, name="actual_dataset"),
        columns=pd.Index(labels, name="predicted_dataset"),
    ).to_csv(out / "confusion_matrix.csv")

    test_predictions = data.loc[x_test.index, ["id", "dataset"]].copy()
    test_predictions["dataset_predicted"] = predicted
    test_predictions.to_csv(out / "test_predictions.csv", index=False)

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump(model, out / "model.joblib")

    print(
        f"[dataset_probe/{feature_set_name}/{model_name}] "
        f"accuracy={results['accuracy']:.4f} "
        f"balanced_accuracy={results['balanced_accuracy']:.4f} "
        f"macro_f1={results['macro_f1']:.4f} -> {out}"
    )

    return out


def main() -> None:
    raw_data, raw_features = load_features()
    data = validate_input_data(raw_data)
    features = list(raw_features)

    for feature_set_name in DATASET_PROBE_FEATURE_SET_NAMES:
        for model_name in DATASET_PROBE_MODELS:
            run_probe(data, features, feature_set_name=feature_set_name, model_name=model_name)


if __name__ == "__main__":
    main()
