from pathlib import Path

import numpy as np
import pandas as pd

from aihumanmusic.analysis.features.classes import has_both_classes, label_name
from aihumanmusic.analysis.features.plots import heatmap, hist_grid
from aihumanmusic.analysis.features.stats import compare

TOP_FEATURES = 12


def run(data: pd.DataFrame, features: list[str], out: Path) -> None:
    mean_features = [feature for feature in features if feature.endswith("_mean")]

    groups = {"ALL": data, **{name: group for name, group in data.groupby("dataset")}}
    comparisons: dict[str, pd.DataFrame] = {}

    for name, group in groups.items():
        if not has_both_classes(group):
            print(f"{name}: one class only, skipped")
            continue

        comparison = compare(group, features)
        comparisons[name] = comparison
        comparison.to_csv(out / f"comparison_{name}.csv", index=False)

        classes = {label_name(label): members for label, members in group.groupby("label")}

        hist_grid(classes, mean_features, f"{name}: per-track means, human vs AI", out / f"hist_means_{name}.png")

        top_features = comparison["feature"].head(TOP_FEATURES).tolist()

        hist_grid(
            classes,
            top_features,
            f"{name}: {TOP_FEATURES} most separated features",
            out / f"hist_top_{name}.png",
        )

        print(f"\n{name}: most separated features")
        print(comparison.head(8).round(3).to_string(index=False))

    effect_sizes = pd.DataFrame({name: table.set_index("feature")["cohens_d"] for name, table in comparisons.items()})

    overall_effects: pd.Series = effect_sizes.loc[:, "ALL"]
    order = overall_effects.abs().sort_values(ascending=False).index
    effect_sizes = effect_sizes.loc[order]

    heatmap(effect_sizes, "Cohen's d (AI minus human) by corpus", out / "effect_size_by_corpus.png", "Cohen's d")

    # True where every corpus agrees on the direction of the effect.
    effect_sizes["consistent"] = np.sign(effect_sizes.drop(columns="ALL")).nunique(axis=1) == 1  # pyright: ignore[reportAttributeAccessIssue]
    effect_sizes.to_csv(out / "effect_size_by_corpus.csv")
