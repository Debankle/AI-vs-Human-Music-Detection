from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED


@dataclass(frozen=True)
class ModelSpec:
    name: str
    make_estimator: Callable[[], Pipeline]
    param_grid: dict[str, list[object]]


def _pipeline(classifier, *, scale: bool) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


MODEL_SPECS: dict[str, ModelSpec] = {
    "logreg": ModelSpec(
        name="logreg",
        make_estimator=lambda: _pipeline(
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=SEED,
            ),
            scale=True,
        ),
        param_grid={"classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    "linear_svm": ModelSpec(
        name="linear_svm",
        make_estimator=lambda: _pipeline(
            LinearSVC(
                class_weight="balanced",
                dual="auto",
                max_iter=5000,
                random_state=SEED,
            ),
            scale=True,
        ),
        param_grid={
            "classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        },
    ),
    "decision_tree": ModelSpec(
        name="decision_tree",
        make_estimator=lambda: _pipeline(
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=SEED,
            ),
            scale=False,
        ),
        param_grid={
            "classifier__max_depth": [3, 5, 8, None],
            "classifier__min_samples_leaf": [10, 50],
        },
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        make_estimator=lambda: _pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=1,
            ),
            scale=False,
        ),
        param_grid={
            "classifier__max_features": ["sqrt", 0.5],
            "classifier__min_samples_leaf": [2, 10],
            "classifier__max_depth": [None],
        },
    ),
    "extra_trees": ModelSpec(
        name="extra_trees",
        make_estimator=lambda: _pipeline(
            ExtraTreesClassifier(
                n_estimators=100,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=1,
            ),
            scale=False,
        ),
        param_grid={
            "classifier__max_features": ["sqrt", 0.5],
            "classifier__min_samples_leaf": [2, 10],
            "classifier__max_depth": [None],
        },
    ),
    "hist_gradient_boosting": ModelSpec(
        name="hist_gradient_boosting",
        make_estimator=lambda: _pipeline(
            HistGradientBoostingClassifier(
                random_state=SEED,
                early_stopping=True,  # pyright: ignore[reportArgumentType]
            ),
            scale=False,
        ),
        param_grid={
            "classifier__max_iter": [150, 300],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_leaf_nodes": [15, 31],
        },
    ),
    "gaussian_nb": ModelSpec(
        name="gaussian_nb",
        make_estimator=lambda: _pipeline(GaussianNB(), scale=True),
        param_grid={"classifier__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
    ),
    "knn": ModelSpec(
        name="knn",
        make_estimator=lambda: _pipeline(
            KNeighborsClassifier(n_jobs=1),
            scale=True,
        ),
        param_grid={
            "classifier__n_neighbors": [5, 15, 31],
            "classifier__weights": ["uniform", "distance"],
        },
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODEL_SPECS)}") from exc
