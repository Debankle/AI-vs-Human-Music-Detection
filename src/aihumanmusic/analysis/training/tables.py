from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from aihumanmusic.analysis.training.runs import Run, dataset_frame, importance_frame, load_diagnostics, summary_frame
from aihumanmusic.training.features import feature_family

RANKABLE = (
    "test_auc",
    "balanced_accuracy",
    "accuracy",
    "f1_ai",
    "precision_ai",
    "recall_ai",
    "specificity_human",
    "average_precision_ai",
    "best_cv_auc",
    "cv_test_drop",
    "oracle_balanced_accuracy",
    "threshold_gain",
    "cv_train_auc",
    "fit_seconds",
)

LOWER_IS_BETTER = {"cv_test_drop", "threshold_gain", "fit_seconds"}

DATASET_METRICS = ("accuracy", "roc_auc", "recall_ai", "specificity_human", "f1_ai")


def is_ascending(metric: str) -> bool:
    """Whether the best run has the smallest value of `metric`."""
    return metric in LOWER_IS_BETTER


def rank(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Runs with a `metric` value, best first within each split (test sets differ per split, so don't mix them)."""
    return (
        summary.dropna(subset=[metric])
        .sort_values(["split", metric, "feature_set", "model"], ascending=[True, is_ascending(metric), True, True])
        .reset_index(drop=True)
    )


def _best_first(values: pd.Series, ascending: bool) -> list[str]:
    return values.sort_values(ascending=ascending).index.tolist()


def consistent_order(summary: pd.DataFrame, metric: str, ascending: bool) -> tuple[list[str], list[str]]:
    """Model and feature-set order by mean `metric` over every split, so panels for different splits line up."""
    return (
        _best_first(summary.groupby("model")[metric].mean(), ascending),
        _best_first(summary.groupby("feature_set")[metric].mean(), ascending),
    )


def metric_matrix(
    frame: pd.DataFrame,
    metric: str,
    ascending: bool = False,
    order: tuple[list[str], list[str]] | None = None,
) -> pd.DataFrame:
    matrix = frame.pivot_table(
        index="model", columns="feature_set", values=metric, aggfunc="min" if ascending else "max"
    )
    matrix.columns.name = None

    if order is None:
        order = (
            _best_first(matrix.min(axis=1) if ascending else matrix.max(axis=1), ascending),
            _best_first(matrix.min(axis=0) if ascending else matrix.max(axis=0), ascending),
        )

    return matrix.reindex(index=order[0], columns=order[1])


def split_comparison(frame: pd.DataFrame, metric: str, ascending: bool = False) -> pd.DataFrame:
    table = frame.pivot_table(
        index=["feature_set", "model"],
        columns="split",
        values=metric,
        aggfunc="min" if ascending else "max",
    )
    table.columns.name = None

    splits = list(table.columns)

    table["mean"] = table[splits].mean(axis=1)
    table["spread"] = (table[splits].max(axis=1) - table[splits].min(axis=1)).where(
        table[splits].notna().sum(axis=1) >= 2
    )

    return table.sort_values("mean", ascending=ascending).reset_index()


def generalisation_table(summary: pd.DataFrame) -> pd.DataFrame:
    grouped = summary.groupby("split")

    table = pd.DataFrame(
        {
            "runs": grouped.size(),
            "median_cv_auc": grouped["best_cv_auc"].median(),
            "median_test_auc": grouped["test_auc"].median(),
            "median_cv_test_drop": grouped["cv_test_drop"].median(),
            "best_test_auc": grouped["test_auc"].max(),
            "median_threshold_gain": grouped["threshold_gain"].median(),
        }
    )

    return table.sort_values("median_test_auc", ascending=False).reset_index()


def dataset_matrix(datasets: pd.DataFrame, metric: str) -> pd.DataFrame:
    matrix = datasets.pivot_table(index="dataset", columns="model", values=metric, aggfunc="max", dropna=False)
    matrix.columns.name = None

    matrix = matrix[matrix.max(axis=0).sort_values(ascending=False).index]
    matrix.insert(0, "tracks", datasets.groupby("dataset")["tracks"].max())

    return matrix


def family_importance(importance: pd.DataFrame) -> pd.DataFrame:
    families = importance.assign(family=importance["feature"].map(feature_family))

    per_run = families.groupby(["split", "run", "family"], as_index=False).agg(
        features=("feature", "count"),
        total=("importance_mean", "sum"),
        per_feature=("importance_mean", "mean"),
    )

    return (
        per_run.groupby(["split", "family"], as_index=False)
        .agg(
            runs=("run", "nunique"),
            features=("features", "max"),
            total_importance=("total", "mean"),
            mean_importance=("per_feature", "mean"),
        )
        .sort_values(["split", "total_importance"], ascending=[True, False])
        .reset_index(drop=True)
    )


def feature_importance(importance: pd.DataFrame, diagnostics: pd.DataFrame | None = None) -> pd.DataFrame:
    table = importance.groupby(["split", "feature"], as_index=False).agg(
        runs=("run", "nunique"),
        importance_mean=("importance_mean", "mean"),
    )
    table.insert(2, "family", table["feature"].map(feature_family))

    if diagnostics is not None:
        columns = ["feature", "dataset_eta_squared", "pooled_label_auc_directionless"]
        table = table.merge(
            diagnostics[columns].rename(columns={"pooled_label_auc_directionless": "label_auc"}), how="left"
        )

    return table.sort_values(["split", "importance_mean"], ascending=[True, False]).reset_index(drop=True)


def importance_dataset_correlation(features: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "split": split,
            "features": len(group),
            "spearman": group["importance_mean"].corr(group["dataset_eta_squared"], method="spearman"),
        }
        for split, group in features.groupby("split")
    ]

    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Analysis:
    metric: str
    ascending: bool
    top: int
    summary: pd.DataFrame
    ranked: pd.DataFrame
    datasets: pd.DataFrame
    families: pd.DataFrame
    features: pd.DataFrame
    has_diagnostics: bool


def build_analysis(runs: Sequence[Run], metric: str, top: int) -> Analysis:
    summary = summary_frame(runs)
    ranked = rank(summary, metric)

    if ranked.empty:
        raise SystemExit(f"No run has a {metric} value, so nothing can be ranked.")

    importance = importance_frame(runs)
    diagnostics = load_diagnostics()

    families = features = pd.DataFrame()

    if not importance.empty:
        # Averaged over each split's best runs only, so weak feature sets don't dilute the picture.
        best_runs = ranked.groupby("split").head(top)["run"]
        importance = importance[importance["run"].isin(best_runs)]

        families = family_importance(importance)
        features = feature_importance(importance, diagnostics)

    return Analysis(
        metric=metric,
        ascending=is_ascending(metric),
        top=top,
        summary=summary,
        ranked=ranked,
        datasets=dataset_frame(runs),
        families=families,
        features=features,
        has_diagnostics=diagnostics is not None and "dataset_eta_squared" in features.columns,
    )
