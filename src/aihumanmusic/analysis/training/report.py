from typing import Any

import pandas as pd

from aihumanmusic.analysis.training.tables import (
    Analysis,
    dataset_matrix,
    generalisation_table,
    importance_dataset_correlation,
    is_ascending,
    metric_matrix,
    split_comparison,
)
from aihumanmusic.config import VERSION

DISPLAY_METRICS = (
    "test_auc",
    "balanced_accuracy",
    "accuracy",
    "f1_ai",
    "best_cv_auc",
    "cv_test_drop",
    "threshold_gain",
)


def ranked_table(group: pd.DataFrame, metric: str, limit: int | None = None) -> pd.DataFrame:
    columns = ["feature_set", "model", metric, *[name for name in DISPLAY_METRICS if name != metric]]

    table = group[columns].iloc[:limit].copy()
    table.insert(0, "#", range(1, len(table) + 1))

    return table


def _count(value: Any) -> str:
    return "?" if pd.isna(value) else f"{int(value):,}"


def split_description(group: pd.DataFrame) -> str:
    first = group.iloc[0]

    return (
        f"train: {first['train_datasets']} ({_count(first['train_tracks'])} tracks)  |  "
        f"test: {first['test_datasets']} ({_count(first['test_tracks'])} tracks)"
    )


def _to_string(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format="{:.4f}".format)


def print_summary(summary: pd.DataFrame, ranked: pd.DataFrame, metric: str, top: int) -> None:
    direction = "ascending" if is_ascending(metric) else "descending"

    print(f"Ranked by {metric} ({direction}), top {top} per split.\n")

    print("Cross-validation on the training datasets vs the held-out test datasets (medians over each split's runs):")
    print(_to_string(generalisation_table(summary)))

    for split, group in ranked.groupby("split", sort=True):
        print(f"\n{split}  |  {split_description(group)}")
        print(_to_string(ranked_table(group, metric, top)))

    left_out = len(summary) - len(ranked)

    if left_out:
        print(f"\n{left_out} run(s) have no {metric} value (e.g. a single-class test set) and are not ranked.")


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    lines = [
        "| " + " | ".join(str(column) for column in frame.columns) + " |",
        "|" + "|".join("---" for _ in frame.columns) + "|",
    ]

    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")

    return "\n".join(lines)


def _figure(lines: list[str], figures: dict[str, str], key: str, caption: str) -> None:
    if key in figures:
        lines += [f"![{caption}]({figures[key]})", ""]


def build_report(analysis: Analysis, dataset_metric: str, figures: dict[str, str]) -> str:
    summary, ranked, metric, top = analysis.summary, analysis.ranked, analysis.metric, analysis.top
    ascending = analysis.ascending
    splits = sorted(ranked["split"].unique())

    lines = [
        f"# Sklearn feature-model results (data version {VERSION})",
        "",
        f"{len(summary)} runs: {len(splits)} splits, {summary['feature_set'].nunique()} feature sets, ",
        f"{summary['model'].nunique()} models. Runs are ranked by `{metric}` ",
        f"({'lower' if ascending else 'higher'} is better) ",
        f"and tables show each split's top {top}; every run is in `summary.csv`.",
        "",
        "Each run grid-searches one model on one feature set with cross-validation over the training datasets, ",
        "then is scored on test datasets that were held out of training entirely.",
        "",
        "- `best_cv_auc`: cross-validated AUC on the training datasets (the score used to pick hyperparameters).",
        "- `cv_test_drop`: `best_cv_auc` minus `test_auc`.",
        "- `threshold_gain`: balanced accuracy at the best possible threshold on the test set, minus balanced ",
        "accuracy at the model's default threshold. The threshold is tuned on the test data itself, so this is ",
        "an upper bound on what recalibrating could give.",
        "",
        "## Cross-validation vs held-out datasets",
        "",
        "Medians over each split's runs.",
        "",
        markdown_table(generalisation_table(summary)),
        "",
    ]
    _figure(lines, figures, "cv_vs_test", "Cross-validation vs held-out AUC")

    comparison = split_comparison(summary, metric, ascending)

    lines += [
        f"## `{metric}` across splits",
        "",
        "Splits differ in both their training and test datasets (listed below), so columns are not the same task. ",
        f"`spread` is the best split minus the worst. Top {top} combinations by mean; ",
        "all are in `split_comparison.csv`.",
        "",
        markdown_table(comparison.head(top)),
        "",
    ]
    _figure(lines, figures, "heatmap", f"{metric} by model and feature set")

    for split in splits:
        group = ranked[ranked["split"] == split]
        matrix = metric_matrix(group, metric, ascending)
        matrix.index.name = "model"

        lines += [
            f"## {split}",
            "",
            split_description(group),
            "",
            f"### {metric} by model and feature set",
            "",
            markdown_table(matrix.reset_index()),
            "",
            f"### Top {top} runs by {metric}",
            "",
            markdown_table(ranked_table(group, metric, top)),
            "",
        ]

        datasets = (
            analysis.datasets[analysis.datasets["split"] == split] if not analysis.datasets.empty else analysis.datasets
        )

        if not datasets.empty and datasets["dataset"].nunique() >= 2:
            per_dataset = dataset_matrix(datasets, dataset_metric)
            per_dataset.index.name = "dataset"

            lines += [
                f"### Per test dataset: {dataset_metric}",
                "",
                "Best feature set per model. Empty cells are undefined, e.g. AUC on a dataset with a single class.",
                "",
                markdown_table(per_dataset.reset_index()),
                "",
            ]

        if not analysis.families.empty:
            lines += _importance_section(analysis, split, top)

    lines += [
        "## Feature sets",
        "",
        markdown_table(summary.groupby("feature_set", as_index=False).agg(n_features=("n_features", "max"))),
        "",
    ]
    _figure(lines, figures, "roc", "ROC curve of each model's best run")
    _figure(lines, figures, "importance", "Importance by feature family")

    return "\n".join(lines)


def _importance_section(analysis: Analysis, split: str, top: int) -> list[str]:
    families = analysis.families[analysis.families["split"] == split]
    features = analysis.features[analysis.features["split"] == split]

    lines = [
        "### Feature importance",
        "",
        f"Permutation importance (AUC drop) averaged over this split's top {top} runs; `runs` counts how many of ",
        "them include the family or feature.",
        "",
        markdown_table(families.drop(columns="split").head(8)),
        "",
        markdown_table(features.drop(columns="split").head(10)),
        "",
    ]

    if analysis.has_diagnostics:
        correlation = importance_dataset_correlation(analysis.features).set_index("split")["spearman"]

        if split in correlation.index and pd.notna(correlation[split]):
            lines += [
                "`dataset_eta_squared` (from the feature diagnostics) is the share of a feature's variance explained ",
                "by source dataset. Spearman correlation between a feature's importance and that share, ",
                "over the features in those runs: ",
                f"{correlation[split]:.2f}.",
                "",
            ]

    return lines
