from pathlib import Path
from typing import cast

import pandas as pd

from aihumanmusic.analysis.features.classes import has_both_classes, label_name
from aihumanmusic.analysis.features.plots import hist_grid
from aihumanmusic.analysis.features.stats import effect
from aihumanmusic.labels import Label

FORMAT_COLUMNS = ["codec", "orig_sr", "channels"]


def run(data: pd.DataFrame, features: list[str], out: Path) -> None:
    mixes: list[pd.DataFrame] = []
    leakage_rows: list[dict[str, object]] = []
    duration_rows: list[dict[str, object]] = []

    for corpus, corpus_data in data.groupby("dataset"):
        if not has_both_classes(corpus_data):
            continue

        for column in FORMAT_COLUMNS:
            values = corpus_data[column].astype(str).str.removesuffix(".0")

            # Share of each class (in %) taking each value of this format column.
            share = pd.crosstab(values, corpus_data["label"].map(label_name), normalize="columns") * 100

            mixes.append(share.reset_index(names="value").assign(dataset=corpus, variable=column))

            # Total variation distance between the two mixes: 0 = identical, 1 = no overlap.
            # `share` is in percent, so halving the summed absolute difference and dividing by 100 gives /200.
            tv_distance = (share["human"] - share["ai"]).abs().sum() / 200

            leakage_rows.append({"dataset": corpus, "variable": column, "tv_distance": tv_distance})

        human = corpus_data.loc[corpus_data["label"] == Label.HUMAN, "duration_s"].dropna().to_numpy()
        ai = corpus_data.loc[corpus_data["label"] == Label.AI, "duration_s"].dropna().to_numpy()

        duration_rows.append({"dataset": corpus, **effect(human, ai)})

    leakage = pd.DataFrame(leakage_rows)
    durations = pd.DataFrame(duration_rows)

    pd.concat(mixes).to_csv(out / "format_mix.csv", index=False)
    leakage.to_csv(out / "format_leakage.csv", index=False)
    durations.to_csv(out / "duration_effect.csv", index=False)

    print(leakage.round(3).to_string(index=False))
    print(durations.round(3).to_string(index=False))

    groups: dict[str, pd.DataFrame] = {}

    for key, group in data.groupby(["dataset", "label"]):
        dataset, label = cast(tuple[str, int], key)
        groups[f"{dataset}/{label_name(label)}"] = group

    hist_grid(groups, ["duration_s"], "Track duration by corpus and class", out / "duration.png")
