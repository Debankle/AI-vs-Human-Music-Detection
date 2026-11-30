import hashlib
import json
import random
import zlib
from collections import Counter, defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from aihumanmusic.extraction.pipeline import read_records
from aihumanmusic.labels import Label
from aihumanmusic.paths import EXTRACTED_ROOT

CLIP_SECONDS = 10


class Track(TypedDict):
    path: Path
    track_id: int
    label: int
    dataset: str
    model: str | None
    features: NotRequired[dict[str, float]]


def split_of(dataset: str, track_id: int, test_only: Collection[str] = ()) -> str:
    if dataset in test_only:
        return "test"

    bucket = zlib.crc32(f"{dataset}/{track_id}".encode()) % 100

    if test_only:
        return "train" if bucket < 85 else "val"

    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def keep_score(dataset: str, track_id: int) -> float:
    digest = hashlib.blake2b(f"keep/{dataset}/{track_id}".encode(), digest_size=8).digest()

    return int.from_bytes(digest, "big") / 2**64


def subsample(
    tracks: list[Track],
    test_only: Collection[str] = (),
    max_per_dataset: int | None = None,
    balance_labels: bool = False,
) -> list[Track]:
    if max_per_dataset is None and not balance_labels:
        return tracks

    if max_per_dataset is not None and max_per_dataset < 1:
        raise ValueError(f"max_per_dataset must be positive, got {max_per_dataset}")

    held_out = [track for track in tracks if track["dataset"] in test_only]

    groups: dict[tuple[str, int], list[Track]] = defaultdict(list)
    dataset_sizes: Counter[str] = Counter()

    for track in tracks:
        if track["dataset"] not in test_only:
            groups[(track["dataset"], track["label"])].append(track)
            dataset_sizes[track["dataset"]] += 1

    fraction = dict.fromkeys(groups, 1.0)

    if max_per_dataset is not None:
        for dataset, label in groups:
            fraction[(dataset, label)] = min(1.0, max_per_dataset / dataset_sizes[dataset])

    if balance_labels:
        totals: dict[int, float] = defaultdict(float)

        for group, members in groups.items():
            totals[group[1]] += len(members) * fraction[group]

        if len(totals) < 2:
            raise ValueError("balance_labels needs both labels present among the datasets that aren't test_only.")

        smallest = min(totals.values())

        for group in groups:
            fraction[group] *= smallest / totals[group[1]]

    kept = list(held_out)

    for group, members in groups.items():
        members.sort(key=lambda track: keep_score(track["dataset"], track["track_id"]))
        kept.extend(members[: round(len(members) * fraction[group])])

    return kept


def load_tracks(
    version: str,
    window: int,
    include_features: bool = False,
    test_only: Collection[str] = (),
    max_per_dataset: int | None = None,
    balance_labels: bool = False,
) -> dict[str, list[Track]]:
    manifests = sorted((EXTRACTED_ROOT / version).glob("*/records.jsonl"))

    unknown = set(test_only) - {manifest.parent.name for manifest in manifests}
    if unknown:
        raise ValueError(f"test_only names datasets that don't exist: {sorted(unknown)}")

    candidates: list[Track] = []

    total = 0

    for manifest in manifests:
        dataset = manifest.parent.name

        features_by_id: dict[int, dict[str, float]] = {}
        feature_labels: dict[int, int] = {}

        if include_features:
            feature_manifest = manifest.parent / "features.jsonl"

            if not feature_manifest.exists():
                raise FileNotFoundError(f"Missing feature manifest: {feature_manifest}")

            for row in read_records(feature_manifest).values():
                track_id = int(row["id"])

                if track_id in features_by_id:
                    raise ValueError(f"Duplicate feature ID {track_id} in {dataset}")

                feature_labels[track_id] = int(row["label"])

                features_by_id[track_id] = {
                    name: float(value)
                    for name, value in row.items()
                    if name not in {"id", "label"} and isinstance(value, (int, float)) and not isinstance(value, bool)
                }

        for record in read_records(manifest).values():
            total += 1

            label = int(record["label"])
            track_id = int(record["id"])

            if label not in (Label.HUMAN, Label.AI) or int(record["frames"]) < window:
                continue

            track: Track = {
                "path": manifest.parent / record["path"],
                "track_id": track_id,
                "label": label,
                "dataset": dataset,
                "model": record.get("model"),
            }

            if include_features:
                if track_id not in features_by_id:
                    raise ValueError(f"Missing features for {dataset}/{track_id}")

                if feature_labels[track_id] != label:
                    raise ValueError(
                        f"Label mismatch for {dataset}/{track_id}: records={label}, features={feature_labels[track_id]}"
                    )

                track["features"] = features_by_id[track_id]

            candidates.append(track)

    usable = len(candidates)

    # Shrink the whole pool before splitting, so train, val and test all shrink (and balance) together.
    candidates = subsample(candidates, test_only, max_per_dataset, balance_labels)

    splits: dict[str, list[Track]] = {
        "train": [],
        "val": [],
        "test": [],
    }

    for track in candidates:
        splits[split_of(track["dataset"], track["track_id"], test_only)].append(track)

    note = f", {len(candidates):,} after subsampling" if len(candidates) != usable else ""

    print(f"{usable:,} of {total:,} tracks usable{note}:")

    for name, tracks in splits.items():
        human = sum(track["label"] == Label.HUMAN for track in tracks)

        print(f"  {name}: {len(tracks):,} (human {human:,}, AI {len(tracks) - human:,})")

    return splits


def fit_feature_normalisation(
    tracks: list[Track],
) -> tuple[
    tuple[str, ...],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    feature_names = sorted({name for track in tracks for name in track.get("features", {})})

    if not feature_names:
        raise ValueError("No numerical features were found.")

    matrix = np.asarray(
        [[track.get("features", {}).get(name, np.nan) for name in feature_names] for track in tracks],
        dtype=np.float32,
    )

    matrix[~np.isfinite(matrix)] = np.nan

    valid_columns = np.isfinite(matrix).any(axis=0)
    matrix = matrix[:, valid_columns]

    feature_names = tuple(name for name, valid in zip(feature_names, valid_columns) if valid)

    if not feature_names:
        raise ValueError("No features contain valid training observations.")

    medians = np.nanmedian(matrix, axis=0).astype(np.float32)
    matrix = np.where(np.isfinite(matrix), matrix, medians)

    means = matrix.mean(axis=0).astype(np.float32)
    stds = matrix.std(axis=0).astype(np.float32)

    stds[stds < 1e-6] = 1.0

    return feature_names, medians, means, stds


class MelDataset(Dataset):
    def __init__(
        self,
        tracks: list[Track],
        window: int,
        random_crop: bool,
        mean: float = 0.0,
        std: float = 1.0,
        feature_names: tuple[str, ...] = (),
        feature_medians: NDArray[np.float32] | None = None,
        feature_mean: NDArray[np.float32] | None = None,
        feature_std: NDArray[np.float32] | None = None,
    ):
        self.tracks = tracks
        self.window = window
        self.random_crop = random_crop

        self.mean = mean
        self.std = std

        self.feature_names = feature_names
        self.feature_medians = feature_medians
        self.feature_mean = feature_mean
        self.feature_std = feature_std

        self.feature_dim = len(feature_names)

        if self.feature_dim and any(value is None for value in (feature_medians, feature_mean, feature_std)):
            raise ValueError("Feature normalisation statistics are required.")

    def __len__(self) -> int:
        return len(self.tracks)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[Tensor, int] | tuple[Tensor, Tensor, int]:
        track = self.tracks[index]

        mel = np.load(track["path"], mmap_mode="r")

        spare = mel.shape[1] - self.window
        start = random.randint(0, spare) if self.random_crop else spare // 2

        clip = np.array(
            mel[:, start : start + self.window],
            dtype=np.float32,
        )

        mel_tensor = torch.from_numpy((clip - self.mean) / self.std).unsqueeze(0)

        label = track["label"]

        if not self.feature_dim:
            return mel_tensor, label

        assert self.feature_medians is not None and self.feature_mean is not None and self.feature_std is not None

        raw_features = track.get("features", {})

        values = np.asarray(
            [raw_features.get(name, np.nan) for name in self.feature_names],
            dtype=np.float32,
        )

        values[~np.isfinite(values)] = self.feature_medians[~np.isfinite(values)]

        values = (values - self.feature_mean) / self.feature_std

        return (
            mel_tensor,
            torch.from_numpy(values.astype(np.float32)),
            label,
        )


def create_dataloaders(
    version: str = "v1",
    batch_size: int = 32,
    num_workers: int = 4,
    include_features: bool = False,
    test_only: Collection[str] = (),
    balance_classes: bool = False,
    max_per_dataset: int | None = None,
    balance_labels: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    config = json.loads((EXTRACTED_ROOT / version / "config.json").read_text())

    window = round(CLIP_SECONDS * config["sample_rate"] / config["hop_length"])

    splits = load_tracks(version, window, include_features, test_only, max_per_dataset, balance_labels)

    picks = random.Random(0).sample(
        splits["train"],
        min(256, len(splits["train"])),
    )

    probe = MelDataset(picks, window, random_crop=False)

    sample = torch.stack([probe[i][0] for i in range(len(probe))])

    mean = sample.mean().item()
    std = sample.std(unbiased=False).item()

    print(f"Mel normalisation: mean={mean:.4f}, std={std:.4f}")

    if include_features:
        (
            feature_names,
            feature_medians,
            feature_mean,
            feature_std,
        ) = fit_feature_normalisation(splits["train"])

        print(f"Using {len(feature_names)} librosa features.")
    else:
        feature_names = ()
        feature_medians = None
        feature_mean = None
        feature_std = None

    def loader(name: str) -> DataLoader:
        train = name == "train"

        dataset = MelDataset(
            splits[name],
            window,
            random_crop=train,
            mean=mean,
            std=std,
            feature_names=feature_names,
            feature_medians=feature_medians,
            feature_mean=feature_mean,
            feature_std=feature_std,
        )

        sampler = None

        if train and balance_classes:
            labels = torch.tensor(
                [track["label"] for track in splits[name]],
                dtype=torch.long,
            )

            _, inverse, counts = torch.unique(
                labels,
                return_inverse=True,
                return_counts=True,
            )

            if len(counts) < 2:
                raise ValueError("Training data must contain at least two classes.")

            sample_weights = 1.0 / counts[inverse].double()

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(dataset),
                replacement=True,
            )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train and sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

    return loader("train"), loader("val"), loader("test")
