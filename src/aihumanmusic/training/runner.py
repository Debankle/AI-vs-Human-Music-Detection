from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from aihumanmusic.analysis.features.load import load_features
from aihumanmusic.labels import Label
from aihumanmusic.paths import OUTPUTS_ROOT

from .config import (
    COMPUTE_PERMUTATION_IMPORTANCE,
    CV_FOLDS,
    DATASET_SPLITS,
    FEATURE_SET_NAMES,
    GRIDSEARCH_N_JOBS,
    MODEL_NAMES,
    PERMUTATION_REPEATS,
    SEED,
    SKIP_COMPLETED_RUNS,
)
from .features import resolve_feature_set
from .metrics import ClassificationMetrics
from .models import get_model_spec
from .splits import resolve_split, validate_input_data


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _run_id(
    split,
    feature_set: str,
    model_name: str,
    features: list[str],
    train_datasets: list[str],
    test_datasets: list[str],
    param_grid: dict,
) -> str:
    payload = json.dumps(
        {
            "split": split.name,
            "train_datasets": train_datasets,
            "test_datasets": test_datasets,
            "feature_set": feature_set,
            "features": features,
            "model": model_name,
            "param_grid": param_grid,
            "seed": SEED,
            "cv_folds": CV_FOLDS,
        },
        sort_keys=True,
        default=_json_default,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _ai_probability(model, x: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"Model {type(model).__name__} does not implement predict_proba")

    probabilities = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = np.asarray(model.classes_)
    matching = np.flatnonzero(classes == int(Label.AI))
    if len(matching) != 1:
        raise ValueError(f"Could not identify AI class in model classes_: {classes}")
    return probabilities[:, int(matching[0])]


def _ai_score(model, x: pd.DataFrame) -> np.ndarray:
    """Return scores suitable for binary ROC AUC."""
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        classes = model.classes_

        ai_index = np.flatnonzero(classes == int(Label.AI))
        if len(ai_index) != 1:
            raise ValueError(f"Could not find AI class in {classes}")

        return probabilities[:, ai_index[0]]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        classes = model.classes_

        if classes[1] == int(Label.AI):
            return scores
        return -scores

    raise TypeError(f"Model {type(model).__name__} does not implement predict_proba or decision_function")


def _ai_roc_auc_scorer(
    model,
    x: pd.DataFrame,
    y: pd.Series,
) -> float:
    binary_labels = (np.asarray(y, dtype=np.int64) == int(Label.AI)).astype(np.int64)

    return float(roc_auc_score(binary_labels, _ai_score(model, x)))


def _save_run(
    *,
    out: Path,
    model,
    predictions: pd.DataFrame,
    by_dataset: pd.DataFrame,
    results: dict[str, Any],
    cv_results: pd.DataFrame,
    permutation: pd.DataFrame | None,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    by_dataset.to_csv(out / "test_by_dataset.csv", index=False)
    cv_results.to_csv(out / "cv_results.csv", index=False)
    joblib.dump(model, out / "model.joblib")

    if permutation is not None:
        permutation.to_csv(out / "permutation_importance.csv", index=False)

    (out / "results.json").write_text(
        json.dumps(results, indent=2, default=_json_default),
        encoding="utf-8",
    )


def run_experiment(
    data: pd.DataFrame,
    available_features: list[str],
    *,
    split,
    feature_set_name: str,
    model_name: str,
) -> Path:
    train, test = resolve_split(data, split)
    features = resolve_feature_set(feature_set_name, available_features)
    model_spec = get_model_spec(model_name)

    x_train = train.loc[:, features]
    x_test = test.loc[:, features]
    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    train_datasets = sorted(train["dataset"].unique().tolist())
    test_datasets = sorted(test["dataset"].unique().tolist())
    run_id = _run_id(
        split,
        feature_set_name,
        model_name,
        features,
        train_datasets,
        test_datasets,
        model_spec.param_grid,
    )
    out = Path(OUTPUTS_ROOT) / "training" / split.name / feature_set_name / model_name / f"grid_{run_id}"
    if SKIP_COMPLETED_RUNS and (out / "results.json").exists():
        print(f"[skip] {split.name}/{feature_set_name}/{model_name} already exists: {out}")
        return out

    search = GridSearchCV(
        estimator=model_spec.make_estimator(),
        param_grid=model_spec.param_grid,
        scoring=_ai_roc_auc_scorer,
        cv=StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=SEED,
        ),
        refit=True,
        n_jobs=GRIDSEARCH_N_JOBS,
        return_train_score=True,
        verbose=3,
    )

    search.fit(x_train, y_train)

    best_model = search.best_estimator_

    y_pred = best_model.predict(x_test)
    ai_scores = _ai_score(best_model, x_test)

    predictions = test.loc[:, ["dataset", "id", "label"]].copy()
    predictions["ai_score"] = ai_scores
    predictions["predicted_label"] = y_pred

    overall = ClassificationMetrics.evaluate_predictions(predictions)
    by_dataset = ClassificationMetrics.by_dataset(predictions)

    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score", ascending=True)
    cv_columns = [
        column
        for column in cv_results.columns
        if column.startswith("param_")
        or column
        in {
            "mean_test_score",
            "std_test_score",
            "mean_train_score",
            "rank_test_score",
            "mean_fit_time",
            "std_fit_time",
        }
    ]
    cv_results = cv_results.loc[:, cv_columns]

    permutation_frame: pd.DataFrame | None = None
    if COMPUTE_PERMUTATION_IMPORTANCE:
        if y_test.nunique() == 2:
            importance = permutation_importance(
                best_model,
                x_test,
                y_test,
                scoring=_ai_roc_auc_scorer,
                n_repeats=PERMUTATION_REPEATS,
                random_state=SEED,
                n_jobs=GRIDSEARCH_N_JOBS,
            )

            permutation_frame = pd.DataFrame(
                {
                    "feature": features,
                    "importance_mean": importance.importances_mean,  # pyright: ignore[reportAttributeAccessIssue]
                    "importance_std": importance.importances_std,  # pyright: ignore[reportAttributeAccessIssue]
                }
            ).sort_values("importance_mean", ascending=False)
        else:
            warnings.warn(
                f"Skipping ROC-AUC permutation importance for single-class test split {split.name!r}",
                stacklevel=2,
            )

    results = {
        "run_id": run_id,
        "split": split.name,
        "train_datasets": train_datasets,
        "test_datasets": test_datasets,
        "feature_set": feature_set_name,
        "features": features,
        "model": model_name,
        "seed": SEED,
        "cv_folds": CV_FOLDS,
        "cv_scoring": "roc_auc_for_ai_positive_class",
        "best_cv_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "train_tracks": len(train),
        "test_tracks": len(test),
        "test": overall,
        "permutation_importance_enabled": COMPUTE_PERMUTATION_IMPORTANCE,
    }

    _save_run(
        out=out,
        model=best_model,
        predictions=predictions,
        by_dataset=by_dataset,
        results=results,
        cv_results=cv_results,
        permutation=permutation_frame,
    )

    print(
        f"[{split.name}/{feature_set_name}/{model_name}] "
        f"CV AUC={search.best_score_:.4f} "
        f"test AUC={overall['roc_auc']} -> {out}"
    )

    return out


def main() -> None:
    raw_data, raw_features = load_features()
    data = validate_input_data(raw_data)
    features = list(raw_features)

    missing_features = set(features) - set(data.columns)
    if missing_features:
        raise ValueError(f"Feature columns missing from loaded data: {sorted(missing_features)}")

    for split in DATASET_SPLITS:
        resolve_split(data, split)
        for feature_set_name in FEATURE_SET_NAMES:
            resolve_feature_set(feature_set_name, features)
            for model_name in MODEL_NAMES:
                print(split, feature_set_name, model_name)
                run_experiment(
                    data,
                    features,
                    split=split,
                    feature_set_name=feature_set_name,
                    model_name=model_name,
                )


if __name__ == "__main__":
    main()
