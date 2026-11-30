from __future__ import annotations

import warnings

import pandas as pd

from aihumanmusic.labels import Label

from .config import DatasetSplit

REQUIRED_COLUMNS = {"dataset", "id", "label"}


def validate_input_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Feature table is missing required columns: {sorted(missing)}")

    clean = data.copy()
    clean = clean.dropna(subset=["dataset", "label"])
    clean["dataset"] = clean["dataset"].astype(str)
    clean["label"] = pd.to_numeric(clean["label"], errors="raise")
    clean = clean.astype({"label": "int64"})

    valid_labels = {int(Label.HUMAN), int(Label.AI)}
    unexpected = set(clean["label"].unique()) - valid_labels
    if unexpected:
        raise ValueError(f"Unexpected label values: {sorted(unexpected)}")
    return clean


def resolve_split(
    data: pd.DataFrame,
    split: DatasetSplit,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not split.name:
        raise ValueError("Split name cannot be empty")
    if not split.test_datasets:
        raise ValueError(f"Split {split.name!r} has no test datasets")
    if len(set(split.test_datasets)) != len(split.test_datasets):
        raise ValueError(f"Split {split.name!r} repeats a test dataset")

    test_names = set(split.test_datasets)
    available = set(data["dataset"].unique())
    unknown_test = test_names - available
    if unknown_test:
        raise ValueError(
            f"Split {split.name!r} references unknown test datasets: "
            f"{sorted(unknown_test)}. Available: {sorted(available)}"
        )

    if split.train_datasets is None:
        train_names = available - test_names
    else:
        if len(set(split.train_datasets)) != len(split.train_datasets):
            raise ValueError(f"Split {split.name!r} repeats a training dataset")
        train_names = set(split.train_datasets)
        unknown_train = train_names - available
        if unknown_train:
            raise ValueError(
                f"Split {split.name!r} references unknown training datasets: "
                f"{sorted(unknown_train)}. Available: {sorted(available)}"
            )
        overlap = train_names & test_names
        if overlap:
            raise ValueError(f"Split {split.name!r} has datasets in both train and test: {sorted(overlap)}")

    if not train_names:
        raise ValueError(f"Split {split.name!r} resolves to an empty training set")

    train = data.loc[data["dataset"].isin(tuple(train_names))].copy()
    test = data.loc[data["dataset"].isin(tuple(test_names))].copy()

    if train.empty or test.empty:
        raise ValueError(f"Split {split.name!r} produced an empty train or test set")

    expected = {int(Label.HUMAN), int(Label.AI)}
    train_labels = set(train["label"].unique())
    if train_labels != expected:
        raise ValueError(
            f"Training data for split {split.name!r} must contain both classes; "
            f"found labels {sorted(train_labels)} in datasets {sorted(train_names)}"
        )

    test_labels = set(test["label"].unique())
    if test_labels != expected:
        warnings.warn(
            f"Test data for split {split.name!r} contains only labels "
            f"{sorted(test_labels)}. ROC AUC and some other metrics will be undefined.",
            stacklevel=2,
        )

    return train.reset_index(drop=True), test.reset_index(drop=True)
