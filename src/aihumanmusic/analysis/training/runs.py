import json
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from aihumanmusic.config import VERSION
from aihumanmusic.labels import Label
from aihumanmusic.paths import OUTPUTS_ROOT

TRAINING_ROOT = OUTPUTS_ROOT / "training"
ANALYSIS_ROOT = OUTPUTS_ROOT / "analysis" / VERSION / "training"
DIAGNOSTICS_FILE = TRAINING_ROOT / "feature_diagnostics" / "feature_summary.csv"

EXCLUDED_FOLDERS = {"dataset_probe", "feature_diagnostics"}

REQUIRED_KEYS = ("split", "feature_set", "model", "test")

TEST_METRICS = {
    "test_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "accuracy": "accuracy",
    "f1_ai": "f1_ai",
    "precision_ai": "precision_ai",
    "recall_ai": "recall_ai",
    "specificity_human": "specificity_human",
    "average_precision_ai": "average_precision_ai",
}

NUMERIC_COLUMNS = ["best_cv_auc", *TEST_METRICS, "oracle_balanced_accuracy", "cv_train_auc", "fit_seconds"]
COUNT_COLUMNS = ["n_features", "train_tracks", "test_tracks"]


@dataclass(frozen=True, eq=False)
class Run:
    path: Path
    results: dict[str, Any]

    @property
    def split(self) -> str:
        return self.results["split"]

    @property
    def feature_set(self) -> str:
        return self.results["feature_set"]

    @property
    def model(self) -> str:
        return self.results["model"]

    @property
    def key(self) -> str:
        return self.path.relative_to(TRAINING_ROOT).as_posix()

    def per_dataset(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "test_by_dataset.csv")

    def predictions(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "test_predictions.csv", usecols=["label", "ai_score"])

    def cv_results(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "cv_results.csv")

    def permutation(self) -> pd.DataFrame | None:
        path = self.path / "permutation_importance.csv"
        return pd.read_csv(path) if path.exists() else None


def _wanted(value: str, allowed: Collection[str] | None) -> bool:
    return not allowed or value in allowed


def load_runs(
    splits: Collection[str] | None = None,
    feature_sets: Collection[str] | None = None,
    models: Collection[str] | None = None,
) -> list[Run]:
    everything: list[Run] = []

    for results_file in sorted(TRAINING_ROOT.rglob("results.json")):
        folder = results_file.parent

        if EXCLUDED_FOLDERS.intersection(folder.relative_to(TRAINING_ROOT).parts):
            continue

        try:
            results = json.loads(results_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Skipping unreadable result file {results_file}: {error}")
            continue

        if not isinstance(results, dict) or not isinstance(results.get("test"), dict):
            print(f"Skipping {results_file}: not a classifier run (no test metrics).")
            continue

        if any(key not in results for key in REQUIRED_KEYS):
            print(f"Skipping {results_file}: missing one of {REQUIRED_KEYS}.")
            continue

        everything.append(Run(folder, results))

    runs = [
        run
        for run in everything
        if _wanted(run.split, splits) and _wanted(run.feature_set, feature_sets) and _wanted(run.model, models)
    ]

    if not runs:
        available = sorted({run.split for run in everything})
        raise SystemExit(
            f"No completed runs matched under {TRAINING_ROOT} "
            f"(splits={splits}, feature_sets={feature_sets}, models={models}). Splits found: {available}"
        )

    # The runner's run_id hashes the hyperparameter grid, so editing a grid leaves the old runs behind.
    counts = Counter((run.split, run.feature_set, run.model) for run in runs)
    repeated = sorted(name for name, count in counts.items() if count > 1)

    if repeated:
        print(
            f"Warning: {len(repeated)} split/feature_set/model combination(s) have more than one run "
            f"(different grids?), e.g. {'/'.join(repeated[0])}. Each run is listed; matrices show the best one."
        )

    return runs


def _cv_summary(run: Run) -> tuple[float, float]:
    try:
        cv = run.cv_results()
        best = cv.sort_values("rank_test_score").iloc[0]
        return float(best["mean_train_score"]), float(best["mean_fit_time"])
    except OSError, ValueError, KeyError:
        return np.nan, np.nan


def _oracle_balanced_accuracy(run: Run) -> float:
    try:
        predictions = run.predictions()
    except OSError, ValueError:
        return np.nan

    is_ai = (predictions["label"] == int(Label.AI)).to_numpy()

    if is_ai.all() or not is_ai.any():
        return np.nan  # single-class test set

    false_positive_rate, true_positive_rate, _ = roc_curve(is_ai, predictions["ai_score"])

    return float((1 + (true_positive_rate - false_positive_rate).max()) / 2)


def summary_frame(runs: Sequence[Run]) -> pd.DataFrame:
    rows = []

    for run in runs:
        results = run.results
        cv_train_auc, fit_seconds = _cv_summary(run)

        rows.append(
            {
                "split": run.split,
                "feature_set": run.feature_set,
                "model": run.model,
                "run_id": results.get("run_id"),
                "best_cv_auc": results.get("best_cv_auc"),
                **{column: results["test"].get(key) for column, key in TEST_METRICS.items()},
                "oracle_balanced_accuracy": _oracle_balanced_accuracy(run),
                "cv_train_auc": cv_train_auc,
                "fit_seconds": fit_seconds,
                "n_features": len(results.get("features") or []),
                "train_tracks": results.get("train_tracks"),
                "test_tracks": results.get("test_tracks"),
                "train_datasets": ", ".join(results.get("train_datasets") or []),
                "test_datasets": ", ".join(results.get("test_datasets") or []),
                "best_params": json.dumps(results.get("best_params"), sort_keys=True),
                "run": run.key,
            }
        )

    frame = pd.DataFrame(rows)

    frame[NUMERIC_COLUMNS] = frame[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    frame[COUNT_COLUMNS] = frame[COUNT_COLUMNS].apply(pd.to_numeric, errors="coerce").astype("Int64")

    # CV folds mix the training datasets, so these two show what is lost on datasets never seen in training.
    frame["cv_test_drop"] = frame["best_cv_auc"] - frame["test_auc"]
    frame["threshold_gain"] = frame["oracle_balanced_accuracy"] - frame["balanced_accuracy"]

    return frame.sort_values(["split", "feature_set", "model", "run_id"]).reset_index(drop=True)


def _stack(runs: Sequence[Run], read: Callable[[Run], pd.DataFrame | None]) -> pd.DataFrame:
    frames = []

    for run in runs:
        try:
            frame = read(run)
        except (OSError, ValueError) as error:
            print(f"Skipping {run.key}: {error}")
            continue

        if frame is not None:
            frames.append(frame.assign(split=run.split, feature_set=run.feature_set, model=run.model, run=run.key))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def dataset_frame(runs: Sequence[Run]) -> pd.DataFrame:
    return _stack(runs, Run.per_dataset)


def importance_frame(runs: Sequence[Run]) -> pd.DataFrame:
    return _stack(runs, Run.permutation)


def load_diagnostics() -> pd.DataFrame | None:
    return pd.read_csv(DIAGNOSTICS_FILE) if DIAGNOSTICS_FILE.exists() else None
