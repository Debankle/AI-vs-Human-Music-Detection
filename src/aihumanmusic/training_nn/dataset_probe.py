import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from aihumanmusic.config import VERSION
from aihumanmusic.paths import OUTPUTS_ROOT
from aihumanmusic.training_nn.dataset import MelDataset, Track, create_dataloaders

SEED = 42

EPOCHS = 30
PATIENCE = 7
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
NUM_WORKERS = 4

MAX_PER_DATASET = 15000

CNN_CHANNELS = (32, 64, 128, 256)

PROBE_ROOT = OUTPUTS_ROOT / "training_nn" / "dataset_probe"
INPUT_NAME = "mel"
MODEL_NAME = "cnn"


@dataclass(frozen=True)
class ProbeData:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    names: tuple[str, ...]
    train_tracks: list[Track]
    test_tracks: list[Track]


def build_probe_data() -> ProbeData:
    train_loader, val_loader, test_loader = create_dataloaders(
        VERSION,
        BATCH_SIZE,
        NUM_WORKERS,
        max_per_dataset=MAX_PER_DATASET,
        balance_labels=True,
    )

    datasets = [cast(MelDataset, loader.dataset) for loader in (train_loader, val_loader, test_loader)]
    train_set, _, test_set = datasets

    names = tuple(sorted({track["dataset"] for dataset in datasets for track in dataset.tracks}))
    dataset_index = {name: index for index, name in enumerate(names)}

    absent_from_train = set(names) - {track["dataset"] for track in train_set.tracks}

    if absent_from_train:
        raise ValueError(f"Datasets with no training tracks: {sorted(absent_from_train)}")

    train_tracks = list(train_set.tracks)
    test_tracks = list(test_set.tracks)

    for dataset in datasets:
        dataset.tracks = [cast(Track, {**track, "label": dataset_index[track["dataset"]]}) for track in dataset.tracks]

    return ProbeData(train_loader, val_loader, test_loader, names, train_tracks, test_tracks)


class ProbeCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        layers: list[nn.Module] = []
        in_channels = 1

        for out_channels in CNN_CHANNELS:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(in_channels, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optimizer | None = None,
) -> tuple[dict[str, float], NDArray[np.float32]]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_logits: list[Tensor] = []
    all_targets: list[Tensor] = []

    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            loss = F.cross_entropy(logits, y)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            all_logits.append(logits.detach())
            all_targets.append(y.detach())

    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)

    stats = {
        "ce": total_loss / len(targets),
        "acc": (logits.argmax(dim=1) == targets).float().mean().item(),
    }

    return stats, logits.softmax(dim=1).cpu().numpy()


def _fmt(stats: dict[str, float]) -> str:
    return " ".join(f"{name} {value:.4f}" for name, value in stats.items())


def fit(model: nn.Module, data: ProbeData, device: torch.device, out: Path) -> tuple[list[dict[str, float]], int]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    history = []
    best_ce = float("inf")
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        train, _ = run_epoch(model, data.train, device, optimizer)
        val, _ = run_epoch(model, data.val, device)

        history.append(
            {
                "epoch": epoch,
                **{f"train_{name}": value for name, value in train.items()},
                **{f"val_{name}": value for name, value in val.items()},
            }
        )

        print(f"Epoch {epoch:02d}/{EPOCHS} | train {_fmt(train)} | val {_fmt(val)}")

        if val["ce"] < best_ce:
            best_ce = val["ce"]
            best_epoch = epoch

            torch.save(model.state_dict(), out / "best.pt")

        elif epoch - best_epoch >= PATIENCE:
            print("Early stopping.")
            break

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))

    return history, best_epoch


def score_dataset_prediction(
    true_names: list[str], predicted_names: list[str], names: tuple[str, ...]
) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(true_names, predicted_names)),
        "balanced_accuracy": float(balanced_accuracy_score(true_names, predicted_names)),
        "macro_f1": float(f1_score(true_names, predicted_names, average="macro", zero_division=0.0)),  # pyright: ignore[reportArgumentType]
        "classification_report": classification_report(
            true_names,
            predicted_names,
            labels=list(names),
            output_dict=True,
            zero_division=0.0,  # pyright: ignore[reportArgumentType]
        ),
    }


def majority_labels(train_tracks: list[Track], names: tuple[str, ...]) -> tuple[dict[str, int], dict[str, float]]:
    label_counts: dict[str, Counter[int]] = {name: Counter() for name in names}

    for track in train_tracks:
        label_counts[track["dataset"]][track["label"]] += 1

    majority = {name: counts.most_common(1)[0][0] for name, counts in label_counts.items()}
    purity = {name: counts.most_common(1)[0][1] / sum(counts.values()) for name, counts in label_counts.items()}

    return majority, purity


def label_from_dataset(
    test_tracks: list[Track],
    predicted_names: list[str],
    majority: dict[str, int],
    purity: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, float]]:
    frame = pd.DataFrame(
        {
            "dataset": [track["dataset"] for track in test_tracks],
            "label": [track["label"] for track in test_tracks],
            "predicted": predicted_names,
        }
    )

    frame["dataset_correct"] = frame["predicted"] == frame["dataset"]
    frame["label_correct"] = frame["predicted"].map(majority) == frame["label"]
    frame["oracle_correct"] = frame["dataset"].map(majority) == frame["label"]

    per_dataset = frame.groupby("dataset", as_index=False).agg(
        n=("label", "size"),
        dataset_recall=("dataset_correct", "mean"),
        label_acc_from_dataset_id=("label_correct", "mean"),
    )

    per_dataset.insert(3, "majority_label", per_dataset["dataset"].map(majority))
    per_dataset.insert(4, "label_purity", per_dataset["dataset"].map(purity))

    summary = {
        "label_acc_from_dataset_id": float(frame["label_correct"].mean()),
        "label_acc_oracle_ceiling": float(frame["oracle_correct"].mean()),
    }

    return per_dataset, summary


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def run_probe() -> Path:
    seed_everything()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = PROBE_ROOT / INPUT_NAME / MODEL_NAME
    out.mkdir(parents=True, exist_ok=True)

    data = build_probe_data()
    model = ProbeCNN(len(data.names)).to(device)

    print(f"Device: {device}")
    print(f"Datasets ({len(data.names)}): {', '.join(data.names)}")

    history, best_epoch = fit(model, data, device, out)
    test, probs = run_epoch(model, data.test, device)

    true_names = [track["dataset"] for track in data.test_tracks]
    predicted_names = [data.names[index] for index in probs.argmax(axis=1)]

    majority, purity = majority_labels(data.train_tracks, data.names)
    per_dataset, label_summary = label_from_dataset(data.test_tracks, predicted_names, majority, purity)

    results: dict[str, Any] = {
        "task": "predict_dataset_from_mel",
        "feature_set": INPUT_NAME,
        "model": MODEL_NAME,
        "version": VERSION,
        "seed": SEED,
        "train_tracks": len(data.train_tracks),
        "test_tracks": len(data.test_tracks),
        "dataset_classes": list(data.names),
        "majority_class_accuracy_baseline": float(pd.Series(true_names).value_counts(normalize=True).max()),
        "uniform_chance_accuracy_reference": 1.0 / len(data.names),
        **score_dataset_prediction(true_names, predicted_names, data.names),
        **label_summary,
        "test_ce": test["ce"],
        "best_epoch": best_epoch,
        "settings": {
            "epochs": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_per_dataset": MAX_PER_DATASET,
        },
        "history": history,
    }

    labels = list(data.names)

    pd.DataFrame(
        confusion_matrix(true_names, predicted_names, labels=labels),
        index=pd.Index(labels, name="actual_dataset"),
        columns=pd.Index(labels, name="predicted_dataset"),
    ).to_csv(out / "confusion_matrix.csv")

    predictions = (
        pd.DataFrame(data.test_tracks)[["dataset", "track_id", "model", "label"]]
        .assign(dataset_predicted=predicted_names)
        .assign(**{f"p_{name}": probs[:, index] for index, name in enumerate(data.names)})
    )

    predictions.to_csv(out / "test_predictions.csv", index=False)
    per_dataset.to_csv(out / "test_by_dataset.csv", index=False)

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(
        f"\n[dataset_probe/{INPUT_NAME}/{MODEL_NAME}] "
        f"accuracy={results['accuracy']:.4f} "
        f"balanced_accuracy={results['balanced_accuracy']:.4f} "
        f"macro_f1={results['macro_f1']:.4f} "
        f"label_acc_from_dataset_id={results['label_acc_from_dataset_id']:.4f} "
        f"(ceiling {results['label_acc_oracle_ceiling']:.4f}) -> {out}"
    )
    print("\nTest, per dataset:")
    print(per_dataset.to_string(index=False))

    return out


def main() -> None:
    run_probe()


if __name__ == "__main__":
    main()
