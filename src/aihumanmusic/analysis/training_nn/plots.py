from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from aihumanmusic.analysis.training_nn.runs import Run

DEFAULT_METRICS = ("loss", "ce", "acc")

TITLES = {"loss": "Loss", "ce": "Cross-entropy", "acc": "Accuracy"}


def plot_run(run: Run, metrics: Sequence[str] = DEFAULT_METRICS) -> tuple[Figure, Path]:
    results = run.results
    history = run.history()
    best_epoch = results["best_epoch"]

    available = [name for name in metrics if f"train_{name}" in history and f"val_{name}" in history]

    if not available:
        raise ValueError(f"{run.name} has none of {list(metrics)} in its history.")

    fig, axes = plt.subplots(1, len(available), figsize=(5.2 * len(available), 4.4), squeeze=False)

    for ax, name in zip(axes[0], available):
        ax.plot(history["epoch"], history[f"train_{name}"], marker="o", markersize=3, label="train")
        ax.plot(history["epoch"], history[f"val_{name}"], marker="o", markersize=3, label="val")

        test_value = results["test"].get(name)

        if test_value is not None:
            ax.axhline(test_value, color="tab:green", linestyle=":", label=f"test ({test_value:.4f})")

        ax.axvline(best_epoch, color="grey", linestyle="--", alpha=0.7, label=f"best epoch ({best_epoch})")

        ax.set_title(TITLES.get(name, name))
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()

    metrics_ = results["test_metrics"]

    fig.suptitle(
        f"{run.name}  |  best epoch {best_epoch}/{len(history)}  |  "
        f"test acc {metrics_['accuracy']:.4f}, F1 {metrics_['f1']:.4f}, AUC {metrics_['roc_auc']:.4f}"
    )
    fig.tight_layout()

    path = run.analysis_dir / "curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)

    return fig, path


def plot_runs(runs: Sequence[Run], metrics: Sequence[str] = DEFAULT_METRICS, show: bool = False) -> None:
    if not show:
        matplotlib.use("Agg")

    for run in runs:
        fig, path = plot_run(run, metrics)
        print(f"Saved {path}")

        if not show:
            plt.close(fig)

    if show:
        plt.show()
