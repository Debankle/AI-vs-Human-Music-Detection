from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aihumanmusic.analysis.features.load import LOG_FEATURES

N_BINS = 50


def hist_grid(groups: dict[str, pd.DataFrame], features: list[str], title: str, path: Path) -> None:
    ncols = min(4, len(features))
    nrows = -(-len(features) // ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(max(6.0, 4.5 * ncols), 3.2 * nrows + 0.8), squeeze=False)

    for ax, feature in zip(axes.flat, features):
        samples = {name: group[feature].dropna().to_numpy() for name, group in groups.items()}

        # Shared bin edges, so the groups' histograms are directly comparable.
        edges = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=N_BINS)

        for index, (name, values) in enumerate(samples.items()):
            weights = np.full(len(values), 1 / max(len(values), 1))

            ax.hist(values, bins=edges, weights=weights, histtype="step", color=f"C{index}", label=name)

        ax.set_title(feature + (" (log10)" if feature.startswith(LOG_FEATURES) else ""), fontsize=9)

    for ax in axes.flat[len(features) :]:
        ax.remove()

    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def heatmap(matrix: pd.DataFrame, title: str, path: Path, label: str, annotate: bool = True) -> None:
    values = matrix.to_numpy(dtype=float)
    limit = np.nanmax(np.abs(values))

    size = (max(6.0, 0.8 * matrix.shape[1] + 4), max(4.0, 0.22 * matrix.shape[0] + 2))
    fig, ax = plt.subplots(figsize=size)

    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")

    ax.set_xticks(range(matrix.shape[1]), list(matrix.columns), rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(matrix.shape[0]), list(matrix.index), fontsize=7)

    if annotate:
        for (row, column), value in np.ndenumerate(values):
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6)

    fig.colorbar(image, ax=ax, label=label)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
