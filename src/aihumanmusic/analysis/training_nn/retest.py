import gc
import json
import math
import traceback
from collections.abc import Sequence
from typing import cast

import pandas as pd
import torch

from aihumanmusic.analysis.training_nn.runs import Run
from aihumanmusic.training_nn.dataset import MelDataset, create_dataloaders
from aihumanmusic.training_nn.experiments import EXPERIMENTS
from aihumanmusic.training_nn.metrics import report
from aihumanmusic.training_nn.train_complex import run_epoch

AMP_DTYPES = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}


def retest_run(run: Run, device: torch.device, num_workers: int | None = None) -> dict[str, float]:
    experiments = {experiment.name: experiment for experiment in EXPERIMENTS}

    if run.experiment not in experiments:
        raise KeyError(f"{run.experiment!r} isn't in EXPERIMENTS, so its model can't be rebuilt.")

    settings = run.results["settings"]

    train_loader, _, test_loader = create_dataloaders(
        run.results["version"],
        settings["batch_size"],
        settings["num_workers"] if num_workers is None else num_workers,
        include_features=settings["include_features"],
        test_only=run.test_only,
        balance_classes=not settings["balance_labels"],
        max_per_dataset=settings["max_per_dataset"],
        balance_labels=settings["balance_labels"],
    )

    train_set = cast(MelDataset, train_loader.dataset)
    test_set = cast(MelDataset, test_loader.dataset)

    saved = settings["normalisation"]
    drifted = not (
        math.isclose(train_set.mean, saved["mean"], abs_tol=1e-4)
        and math.isclose(train_set.std, saved["std"], abs_tol=1e-4)
    )

    if settings["include_features"]:
        drifted |= list(train_set.feature_names) != settings["feature_normalisation"]["names"]

    if drifted:
        print(
            "WARNING: the data no longer matches what this model was trained on; the numbers below aren't comparable."
        )

    n_mels, frames = test_set[0][0].shape[-2:]

    model = experiments[run.experiment].build_model((n_mels, frames), train_set.feature_dim).to(device)
    model.load_state_dict(torch.load(run.weights, map_location=device, weights_only=True))

    amp_dtype = AMP_DTYPES.get(settings["amp"]) if device.type == "cuda" else None

    stats, ai_prob = run_epoch(model, test_loader, device, amp_dtype=amp_dtype)

    columns = ["dataset", "track_id", "model", "label"]
    predictions = pd.DataFrame(test_set.tracks)[columns].assign(ai_prob=ai_prob)
    overall, per_dataset = report(predictions)

    saved_metrics = run.results["test_metrics"]

    comparison = pd.DataFrame({"saved": saved_metrics, "retest": overall})
    comparison["diff"] = comparison["retest"] - comparison["saved"]

    print(comparison.to_string(float_format="{:.6f}".format))

    out = run.analysis_dir / "retest"
    out.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(out / "test_predictions.csv", index=False)
    per_dataset.to_csv(out / "test_by_dataset.csv", index=False)

    (out / "metrics.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "amp": str(amp_dtype),
                "data_drifted": drifted,
                "test": stats,
                "test_metrics": overall,
                "saved_test_metrics": saved_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved to {out}")

    return {**overall, "max_abs_diff": float(comparison["diff"].abs().max())}


def retest_runs(runs: Sequence[Run], device_name: str | None = None, num_workers: int | None = None) -> None:
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"Device: {device}")

    rows: list[dict[str, object]] = []
    failures: list[str] = []

    for run in runs:
        print("\n" + "-" * 70)
        print(f"Re-testing: {run.name}")
        print("-" * 70)

        try:
            result = retest_run(run, device, num_workers)
            rows.append({"run": run.name, **result})

        except Exception:
            failures.append(run.name)
            print(f"\nFAILED: {run.name}")
            traceback.print_exc()

        finally:
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if rows:
        table = pd.DataFrame(rows)[["run", "n", "accuracy", "f1", "roc_auc", "max_abs_diff"]]

        print("\nRe-test results (max_abs_diff is the largest gap to the saved test_metrics):")
        print(table.to_string(index=False, float_format="{:.4f}".format))

    if failures:
        print(f"\n{len(failures)} re-test(s) failed:")

        for name in failures:
            print(f"  - {name}")

        raise SystemExit(1)
