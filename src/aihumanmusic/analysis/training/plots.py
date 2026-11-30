import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from aihumanmusic.analysis.training.runs import ANALYSIS_ROOT, Run
from aihumanmusic.analysis.training.tables import Analysis, consistent_order, metric_matrix
from aihumanmusic.labels import Label

plt.switch_backend("Agg")

HEATMAP_FILE = "heatmap_by_split.png"
CV_VS_TEST_FILE = "cv_vs_test.png"
ROC_FILE = "roc_best_per_model.png"
FAMILY_FILE = "importance_by_family.png"


def plot_heatmaps(summary: pd.DataFrame, metric: str, ascending: bool, path: Path) -> None:
    splits = sorted(summary["split"].unique())
    order = consistent_order(summary, metric, ascending)
    matrices = [metric_matrix(summary[summary["split"] == split], metric, ascending, order) for split in splits]

    ncols = min(2, len(splits))
    nrows = math.ceil(len(splits) / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.2 * ncols, 0.5 * len(order[0]) * nrows + 2.2), squeeze=False, layout="constrained"
    )

    lowest = min(np.nanmin(matrix.to_numpy(dtype=float)) for matrix in matrices)
    highest = max(np.nanmax(matrix.to_numpy(dtype=float)) for matrix in matrices)

    images = []

    for ax, split, matrix in zip(axes.flat, splits, matrices):
        values = matrix.to_numpy(dtype=float)
        image = ax.imshow(
            values, cmap="viridis_r" if ascending else "viridis", vmin=lowest, vmax=highest, aspect="auto"
        )

        images.append(image)
        ax.set_xticks(range(matrix.shape[1]), list(matrix.columns), rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(matrix.shape[0]), list(matrix.index), fontsize=8)
        ax.set_title(split, fontsize=10)

        for (row, column), value in np.ndenumerate(values):
            if np.isnan(value):
                continue

            red, green, blue, _ = image.cmap(image.norm(value))
            colour = "black" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.5 else "white"

            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7, color=colour)

    for ax in axes.flat[len(splits) :]:
        ax.remove()

    fig.colorbar(images[0], ax=list(axes.flat[: len(splits)]), label=metric, shrink=0.8)
    fig.suptitle(f"{metric} by model and feature set (best run per cell)")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cv_vs_test(summary: pd.DataFrame, path: Path) -> None:
    values = summary[["best_cv_auc", "test_auc"]].to_numpy(dtype=float)

    if np.isnan(values).all():
        return

    low = max(0.0, math.floor(np.nanmin(values) * 20) / 20)

    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.plot([low, 1], [low, 1], color="grey", linestyle="--", label="no drop")

    for index, (split, group) in enumerate(summary.groupby("split")):
        ax.scatter(group["best_cv_auc"], group["test_auc"], s=18, alpha=0.7, color=f"C{index}", label=split)

    ax.set_xlim(low, 1.0)
    ax.set_ylim(low, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("cross-validated AUC on the training datasets")
    ax.set_ylabel("AUC on the held-out test datasets")
    ax.set_title("Cross-validation vs held-out datasets (one point per run)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(runs: Sequence[Run], ranked: pd.DataFrame, path: Path) -> None:
    best = ranked.groupby(["split", "model"], sort=True).head(1)  # `ranked` is best-first, so this is the best run
    by_key = {run.key: run for run in runs}

    splits = sorted(best["split"].unique())
    models = sorted(best["model"].unique())

    ncols = min(2, len(splits))
    nrows = math.ceil(len(splits) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.4 * nrows), squeeze=False, layout="constrained")

    for ax, split in zip(axes.flat, splits):
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)

        for _, row in best[best["split"] == split].iterrows():
            try:
                predictions = by_key[row["run"]].predictions()
            except OSError, ValueError:
                continue

            is_ai = (predictions["label"] == int(Label.AI)).to_numpy()

            if is_ai.all() or not is_ai.any():
                continue

            false_positive_rate, true_positive_rate, _ = roc_curve(is_ai, predictions["ai_score"])

            ax.plot(
                false_positive_rate,
                true_positive_rate,
                color=f"C{models.index(row['model'])}",
                linewidth=1.2,
                label=f"{row['model']} · {row['feature_set']} ({row['test_auc']:.3f})",
            )

        ax.set_title(split, fontsize=10)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, loc="lower right")

    for ax in axes.flat[len(splits) :]:
        ax.remove()

    fig.suptitle("ROC curve of each model's best run (AI is the positive class)")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_family_importance(families: pd.DataFrame, path: Path) -> None:
    splits = sorted(families["split"].unique())

    fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits), 4.2), squeeze=False, layout="constrained")

    for ax, split in zip(axes[0], splits):
        group = families[families["split"] == split].sort_values("total_importance")

        ax.barh(group["family"], group["total_importance"])
        ax.set_title(split, fontsize=10)
        ax.set_xlabel("summed permutation importance (AUC drop)")
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Which feature families the best runs rely on")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all(analysis: Analysis, runs: Sequence[Run]) -> dict[str, str]:
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)

    plot_heatmaps(analysis.summary, analysis.metric, analysis.ascending, ANALYSIS_ROOT / HEATMAP_FILE)
    plot_cv_vs_test(analysis.summary, ANALYSIS_ROOT / CV_VS_TEST_FILE)
    plot_roc(runs, analysis.ranked, ANALYSIS_ROOT / ROC_FILE)

    figures = {"heatmap": HEATMAP_FILE, "cv_vs_test": CV_VS_TEST_FILE, "roc": ROC_FILE}

    if not analysis.families.empty:
        plot_family_importance(analysis.families, ANALYSIS_ROOT / FAMILY_FILE)
        figures["importance"] = FAMILY_FILE

    for name in figures.values():
        print(f"Saved {ANALYSIS_ROOT / name}")

    return {key: name for key, name in figures.items() if (ANALYSIS_ROOT / name).exists()}
