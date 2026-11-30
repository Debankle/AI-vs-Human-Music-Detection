import gc
import traceback

import torch

from aihumanmusic.paths import OUTPUTS_ROOT
from aihumanmusic.training_nn.experiments import EXPERIMENTS
from aihumanmusic.training_nn.train_complex import fit

SPLITS: dict[str, frozenset[str]] = {
    "random_split": frozenset(),
    "sleepyjesse_holdout": frozenset({"sleepyjesse"}),
}

EPOCHS = 30
NUM_WORKERS = 4

SKIP_COMPLETED = True


def run_experiments() -> None:
    failures: list[str] = []

    for split_name, test_only in SPLITS.items():
        print("\n" + "=" * 70)
        print(f"EXPERIMENT SPLIT: {split_name}")
        print(f"Held-out datasets: {sorted(test_only)}")
        print("=" * 70)

        for experiment in EXPERIMENTS:
            run_name = f"{split_name}/{experiment.name}"

            out = OUTPUTS_ROOT / "training_nn" / run_name

            if SKIP_COMPLETED and (out / "results.json").exists() and (out / "best.pt").exists():
                print(f"\nSkipping completed experiment: {run_name}")
                continue

            print("\n" + "-" * 70)
            print(f"Running: {run_name}")
            print("-" * 70)

            try:
                fit(
                    run_name,
                    experiment.build_model,
                    epochs=EPOCHS,
                    lr=experiment.lr,
                    batch_size=experiment.batch_size,
                    num_workers=NUM_WORKERS,
                    include_features=experiment.include_features,
                    test_only=test_only,
                    max_per_dataset=15000,
                    balance_labels=True,
                )

            except Exception:
                failures.append(run_name)
                print(f"\nFAILED: {run_name}")
                traceback.print_exc()

            finally:
                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("EXPERIMENT RUNNER FINISHED")
    print("=" * 70)

    if failures:
        print(f"\n{len(failures)} experiment(s) failed:")

        for name in failures:
            print(f"  - {name}")

        raise SystemExit(1)

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    run_experiments()
