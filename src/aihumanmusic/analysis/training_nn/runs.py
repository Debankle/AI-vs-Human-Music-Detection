import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from aihumanmusic.config import VERSION
from aihumanmusic.labels import Label
from aihumanmusic.paths import OUTPUTS_ROOT

TRAINING_ROOT = OUTPUTS_ROOT / "training_nn"
ANALYSIS_ROOT = OUTPUTS_ROOT / "analysis" / VERSION / "training_nn"


@dataclass(frozen=True, eq=False)
class Run:
    split: str
    experiment: str
    path: Path
    results: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.split}/{self.experiment}"

    @property
    def weights(self) -> Path:
        return self.path / "best.pt"

    @property
    def analysis_dir(self) -> Path:
        return ANALYSIS_ROOT / self.split / self.experiment

    @property
    def test_only(self) -> list[str]:
        return list(self.results["test_only"])

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(self.results["history"])

    def per_dataset(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "test_by_dataset.csv")

    def predictions(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "test_predictions.csv")


def load_runs(
    splits: Collection[str] | None = None,
    experiments: Collection[str] | None = None,
) -> list[Run]:
    runs: list[Run] = []
    incomplete: list[str] = []

    for path in sorted(p for p in TRAINING_ROOT.glob("*/*") if p.is_dir()):
        split, experiment = path.parent.name, path.name

        if (splits and split not in splits) or (experiments and experiment not in experiments):
            continue

        results_file = path / "results.json"

        if not results_file.exists():
            incomplete.append(f"{split}/{experiment}")
            continue

        results = json.loads(results_file.read_text(encoding="utf-8"))

        if results.get("version") != VERSION:
            print(
                f"Warning: {split}/{experiment} was trained on data version {results.get('version')!r}, "
                f"but the current VERSION is {VERSION!r}."
            )

        runs.append(Run(split, experiment, path, results))

    if incomplete:
        print(f"Skipping {len(incomplete)} run(s) without results.json (failed or still training): {incomplete}")

    if not runs:
        raise SystemExit(f"No completed runs found under {TRAINING_ROOT} (splits={splits}, experiments={experiments}).")

    return runs


def summary_frame(runs: Sequence[Run]) -> pd.DataFrame:
    rows = []

    for run in runs:
        results = run.results
        settings = results["settings"]
        history = run.history()

        # Whatever fit() logged at the best epoch (e.g. the VAE's extra terms show up here automatically).
        best = history[history["epoch"] == results["best_epoch"]].iloc[0].drop("epoch").to_dict()

        rows.append(
            {
                "split": run.split,
                "experiment": run.experiment,
                "best_epoch": results["best_epoch"],
                "epochs_run": len(history),
                **best,
                **{f"test_{name}": value for name, value in results["test"].items()},
                **{f"test_{name}": value for name, value in results["test_metrics"].items()},
                "ce_gap": best["val_ce"] - best["train_ce"],
                "learning_rate": settings["learning_rate"],
                "batch_size": settings["batch_size"],
                "weight_decay": settings["weight_decay"],
                "held_out": ", ".join(run.test_only) or "-",
            }
        )

    return pd.DataFrame(rows)


def dataset_frame(runs: Sequence[Run], metric: str) -> pd.DataFrame:
    frames = []

    for run in runs:
        frame = run.per_dataset()

        if metric not in frame.columns:
            options = sorted(set(frame.columns) - {"dataset"})
            raise ValueError(f"Unknown per-dataset metric {metric!r}; choose from {options}")

        frames.append(frame.assign(experiment=run.experiment))

    combined = pd.concat(frames, ignore_index=True)

    table = combined.pivot(index="dataset", columns="experiment", values=metric)
    table = table[[run.experiment for run in runs]].copy()
    table.columns.name = None
    table.insert(0, "n", combined.groupby("dataset")["n"].max())

    return table


def generator_frame(runs: Sequence[Run]) -> pd.DataFrame:
    rates: dict[str, pd.Series] = {}
    counts = []

    for run in runs:
        predictions = run.predictions()

        ai = predictions[predictions["label"] == int(Label.AI)].copy()
        ai["model"] = ai["model"].fillna("unknown")
        ai["detected"] = ai["ai_prob"] >= 0.5

        grouped = ai.groupby("model")["detected"]
        rates[run.experiment] = grouped.mean()
        counts.append(grouped.size())

    table = pd.DataFrame(rates)
    table.insert(0, "n", pd.concat(counts, axis=1).max(axis=1))
    table.index.name = "model"

    return table
