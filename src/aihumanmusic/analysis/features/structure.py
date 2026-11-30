from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from aihumanmusic.analysis.features.classes import label_name
from aihumanmusic.analysis.features.plots import heatmap

MAX_PCA_POINTS = 20_000


def run(data: pd.DataFrame, features: list[str], out: Path) -> None:
    feature_data = data.loc[:, features]

    correlation = feature_data.corr(method="spearman")
    correlation.to_csv(out / "feature_correlation.csv")

    heatmap(
        correlation, "Spearman correlation between features", out / "feature_correlation.png", "rho", annotate=False
    )

    pca = PCA(n_components=2)
    projection = pca.fit_transform(StandardScaler().fit_transform(data[features]))

    # Plot a fixed random subset so the scatter stays readable and reproducible.
    sample = np.random.default_rng(0).choice(len(data), size=min(MAX_PCA_POINTS, len(data)), replace=False)

    class_names = data["label"].map(label_name)
    corpus_class_names = (data["dataset"] + "/" + data["label"].map(label_name)).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax, names, title in (
        (axes[0], class_names, "class"),
        (axes[1], corpus_class_names, "corpus / class"),
    ):
        for index, name in enumerate(sorted(set(names))):
            rows = sample[names[sample] == name]

            ax.scatter(projection[rows, 0], projection[rows, 1], s=4, alpha=0.3, color=f"C{index}", label=name)

        ax.set_title(f"PCA of standardised features, coloured by {title}")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
        ax.legend(markerscale=4)

    fig.tight_layout()
    fig.savefig(out / "pca.png", dpi=120)
    plt.close(fig)
