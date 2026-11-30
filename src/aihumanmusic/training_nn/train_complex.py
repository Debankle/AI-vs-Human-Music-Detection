import json
import random
from collections.abc import Callable, Collection
from typing import cast

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from aihumanmusic.config import VERSION
from aihumanmusic.labels import Label
from aihumanmusic.paths import OUTPUTS_ROOT
from aihumanmusic.training_nn.dataset import MelDataset, create_dataloaders
from aihumanmusic.training_nn.metrics import report

SEED = 42


class Classifier(nn.Module):
    def step(
        self,
        x: Tensor,
        y: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        logits = self(x)
        return F.cross_entropy(logits, y), logits, {}

    def step_with_features(
        self,
        x: Tensor,
        y: Tensor,
        features: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        logits = self(x, features)
        return F.cross_entropy(logits, y), logits, {}


def run_epoch(
    model: Classifier,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optimizer | None = None,
    amp_dtype: torch.dtype | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[dict[str, float], NDArray[np.float32]]:
    training = optimizer is not None
    model.train(training)

    sums: dict[str, float] = {}
    all_logits: list[Tensor] = []
    all_labels: list[Tensor] = []

    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, leave=False):
            if len(batch) == 2:
                x, y = batch
                features = None
            elif len(batch) == 3:
                x, features, y = batch
                features = features.to(device, non_blocking=True)
            else:
                raise ValueError(f"Unexpected batch structure with {len(batch)} elements.")

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                if features is None:
                    loss, logits, extras = model.step(x, y)
                else:
                    loss, logits, extras = model.step_with_features(x, y, features)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            for name, value in {"loss": loss, **extras}.items():
                sums[name] = sums.get(name, 0.0) + value.item() * len(y)

            all_logits.append(logits.detach())
            all_labels.append(y.detach())

    logits = torch.cat(all_logits).float()
    labels = torch.cat(all_labels)

    stats = {name: total / len(labels) for name, total in sums.items()}

    stats["ce"] = F.cross_entropy(logits, labels).item()
    stats["acc"] = (logits.argmax(dim=1) == labels).float().mean().item()

    ai_prob = logits.softmax(dim=1)[:, int(Label.AI)]

    return stats, ai_prob.cpu().numpy()


def _fmt(stats: dict[str, float]) -> str:
    return " ".join(f"{name} {value:.4f}" for name, value in stats.items())


def fit(
    run_name: str,
    build_model: Callable[[tuple[int, int], int], Classifier],
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    batch_size: int = 32,
    num_workers: int = 4,
    include_features: bool = False,
    test_only: Collection[str] = (),
    max_per_dataset: int | None = None,
    balance_labels: bool = False,
    amp: bool = True,
) -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = OUTPUTS_ROOT / "training_nn" / run_name
    out.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = create_dataloaders(
        VERSION,
        batch_size,
        num_workers,
        include_features=include_features,
        test_only=test_only,
        balance_classes=not balance_labels,
        max_per_dataset=max_per_dataset,
        balance_labels=balance_labels,
    )

    train_set = cast(MelDataset, train_loader.dataset)

    n_mels, frames = train_loader.dataset[0][0].shape[-2:]
    feature_dim = train_set.feature_dim

    print(f"Device: {device}")
    print(f"Input shape: {(n_mels, frames)}")
    print(f"Feature dimension: {feature_dim}")

    model = build_model((n_mels, frames), feature_dim).to(device)

    model.compile()
    torch.backends.cudnn.benchmark = True

    amp_dtype = None

    if amp and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    print(f"Mixed precision: {amp_dtype}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=2,
    )

    history = []
    best_ce = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train, _ = run_epoch(model, train_loader, device, optimizer, amp_dtype, scaler)
        val, _ = run_epoch(model, val_loader, device, amp_dtype=amp_dtype)

        scheduler.step(val["ce"])

        history.append(
            {
                "epoch": epoch,
                **{f"train_{name}": value for name, value in train.items()},
                **{f"val_{name}": value for name, value in val.items()},
            }
        )

        print(f"Epoch {epoch:02d}/{epochs} | train {_fmt(train)} | val {_fmt(val)}")

        if val["ce"] < best_ce:
            best_ce = val["ce"]
            best_epoch = epoch

            torch.save(model.state_dict(), out / "best.pt")

        elif epoch - best_epoch >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(
        torch.load(
            out / "best.pt",
            map_location=device,
            weights_only=True,
        )
    )

    test, ai_prob = run_epoch(model, test_loader, device, amp_dtype=amp_dtype)

    test_set = cast(MelDataset, test_loader.dataset)

    columns = ["dataset", "track_id", "model", "label"]

    predictions = pd.DataFrame(test_set.tracks)[columns].assign(ai_prob=ai_prob)

    overall, per_dataset = report(predictions)

    predictions.to_csv(
        out / "test_predictions.csv",
        index=False,
    )

    per_dataset.to_csv(
        out / "test_by_dataset.csv",
        index=False,
    )

    feature_normalisation = None

    if include_features:
        assert train_set.feature_medians is not None
        assert train_set.feature_mean is not None
        assert train_set.feature_std is not None

        feature_normalisation = {
            "names": list(train_set.feature_names),
            "medians": train_set.feature_medians.tolist(),
            "mean": train_set.feature_mean.tolist(),
            "std": train_set.feature_std.tolist(),
        }

    results = {
        "version": VERSION,
        "seed": SEED,
        "best_epoch": best_epoch,
        "test_only": sorted(test_only),
        "settings": {
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "include_features": include_features,
            "max_per_dataset": max_per_dataset,
            "balance_labels": balance_labels,
            "amp": str(amp_dtype),
            "normalisation": {
                "mean": train_set.mean,
                "std": train_set.std,
            },
            "feature_normalisation": feature_normalisation,
        },
        "history": history,
        "test": test,
        "test_metrics": overall,
    }

    (out / "results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nTest, all datasets pooled:")
    print(json.dumps(overall, indent=2))

    print("\nTest, per dataset:")
    print(per_dataset.to_string(index=False))

    print(f"\nSaved to {out}")
