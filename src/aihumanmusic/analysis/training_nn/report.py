from collections.abc import Sequence

import pandas as pd

LOWER_IS_BETTER = {"loss", "ce", "gap", "recon", "kl"}

ID_COLUMNS = ("split", "experiment", "held_out")

DEFAULT_COLUMNS = [
    "experiment",
    "best_epoch",
    "epochs_run",
    "train_loss",
    "val_loss",
    "val_ce",
    "val_acc",
    "test_ce",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
]


def resolve_metric(summary: pd.DataFrame, name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")

    for candidate in (key, f"test_{key}"):
        if candidate in summary.columns:
            return candidate

    options = ", ".join(column for column in summary.columns if column not in ID_COLUMNS)
    raise SystemExit(f"Unknown metric {name!r}. Available: {options}")


def is_ascending(column: str, reverse: bool = False) -> bool:
    return (column.rsplit("_", 1)[-1] in LOWER_IS_BETTER) != reverse


def rank(summary: pd.DataFrame, sort_by: str, ascending: bool, flat: bool = False) -> pd.DataFrame:
    keys = [sort_by] if flat else ["split", sort_by]
    directions = [ascending] if flat else [True, ascending]

    return summary.sort_values(keys, ascending=directions, na_position="last").reset_index(drop=True)


def choose_columns(
    summary: pd.DataFrame,
    columns: Sequence[str] | None,
    wide: bool,
    sort_by: str,
    flat: bool,
) -> list[str]:
    if columns:
        chosen = list(columns)
    elif wide:
        chosen = [column for column in summary.columns if column != "split"]
    else:
        chosen = [column for column in DEFAULT_COLUMNS if column in summary.columns]

    if sort_by not in chosen:
        chosen.append(sort_by)

    chosen = [column for column in chosen if column != "split"]

    return (["split"] if flat else []) + chosen


def print_summary(
    ranked: pd.DataFrame,
    sort_by: str,
    ascending: bool,
    columns: Sequence[str],
    flat: bool = False,
) -> None:
    order = "ascending" if ascending else "descending"
    print(f"Sorted by {sort_by} ({order}).\n")

    groups = [("", ranked)] if flat else list(ranked.groupby("split", sort=False))

    for split, group in groups:
        if split:
            held_out = group["held_out"].iloc[0]
            test_set = "random 15% of every dataset" if held_out == "-" else f"{held_out} (held out of training)"

            print("=" * 100)
            print(f"{split}  |  test set: {test_set}")
            print("=" * 100)

        table = group[list(columns)].copy()
        table.insert(0, "#", range(1, len(table) + 1))

        print(table.to_string(index=False, float_format="{:.4f}".format))
        print()


def print_matrix(title: str, table: pd.DataFrame) -> None:
    print(title)
    print(table.reset_index().to_string(index=False, float_format="{:.4f}".format))
    print()


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    def cell(value: object) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.{digits}f}"
        return str(value)

    lines = [
        "| " + " | ".join(str(column) for column in frame.columns) + " |",
        "|" + "|".join("---" for _ in frame.columns) + "|",
    ]

    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")

    return "\n".join(lines)
