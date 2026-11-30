from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from aihumanmusic.analysis.features.plots import heatmap
from aihumanmusic.analysis.features.stats import effect
from aihumanmusic.labels import Label


def run(data: pd.DataFrame, features: list[str], out: Path) -> None:
    human = data[data["label"] == Label.HUMAN]

    # load_features() fills a missing model with "n/a", so those AI tracks have no known generator.
    generated = data[(data["label"] == Label.AI) & (data["model"] != "n/a")]

    effects_by_generator: dict[str, dict[str, float]] = {}

    for key, tracks in generated.groupby(["dataset", "model"]):
        corpus, model = cast(tuple[str, str], key)

        effects_by_generator[f"{corpus}: {model}"] = {
            feature: effect(np.asarray(human[feature]), np.asarray(tracks[feature]))["cohens_d"] for feature in features
        }

    # Features with the largest average effect across generators first.
    effect_sizes = pd.DataFrame(effects_by_generator)
    effect_sizes = effect_sizes.loc[effect_sizes.abs().mean(axis=1).sort_values(ascending=False).index]

    effect_sizes.to_csv(out / "generator_effect_size.csv")

    heatmap(
        effect_sizes,
        "Cohen's d of each generator vs all human tracks",
        out / "generator_effect_size.png",
        "Cohen's d",
    )
