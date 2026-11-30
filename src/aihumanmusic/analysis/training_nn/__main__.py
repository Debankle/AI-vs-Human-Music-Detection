import argparse
from collections.abc import Sequence

from aihumanmusic.analysis.training_nn.plots import DEFAULT_METRICS, plot_runs
from aihumanmusic.analysis.training_nn.report import (
    choose_columns,
    is_ascending,
    markdown_table,
    print_matrix,
    print_summary,
    rank,
    resolve_metric,
)
from aihumanmusic.analysis.training_nn.runs import (
    ANALYSIS_ROOT,
    dataset_frame,
    generator_frame,
    load_runs,
    summary_frame,
)
from aihumanmusic.config import VERSION


def cmd_summary(args: argparse.Namespace) -> None:
    runs = load_runs(args.split, args.experiment)
    summary = summary_frame(runs)

    sort_by = resolve_metric(summary, args.sort_by)
    ascending = is_ascending(sort_by, args.reverse)
    ranked = rank(summary, sort_by, ascending, args.flat)

    columns = [resolve_metric(summary, name) for name in args.columns] if args.columns else None
    shown = choose_columns(ranked, columns, args.wide, sort_by, args.flat)

    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(ANALYSIS_ROOT / "summary.csv", index=False)

    print_summary(ranked, sort_by, ascending, shown, args.flat)
    print(f"All {len(ranked.columns)} columns saved to {ANALYSIS_ROOT / 'summary.csv'}\n")

    if not (args.per_dataset or args.per_generator):
        return

    by_key = {(run.split, run.experiment): run for run in runs}

    for split in ranked["split"].unique():
        ordered = [by_key[(split, name)] for name in ranked.loc[ranked["split"] == split, "experiment"]]

        if args.per_dataset:
            try:
                table = dataset_frame(ordered, args.per_dataset)
            except ValueError as error:
                raise SystemExit(str(error)) from error

            print_matrix(f"{split}: test {args.per_dataset} by dataset", table)
            table.to_csv(ANALYSIS_ROOT / f"per_dataset_{args.per_dataset}_{split}.csv")

        if args.per_generator:
            table = generator_frame(ordered)

            print_matrix(f"{split}: share of AI tracks detected as AI, by generating model", table)
            table.to_csv(ANALYSIS_ROOT / f"per_generator_{split}.csv")


def cmd_plot(args: argparse.Namespace) -> None:
    plot_runs(load_runs(args.split, args.experiment), args.metrics, show=args.show)


def cmd_export(args: argparse.Namespace) -> None:
    runs = load_runs(args.split, args.experiment)
    summary = summary_frame(runs)

    sort_by = resolve_metric(summary, args.sort_by)
    ascending = is_ascending(sort_by, args.reverse)
    ranked = rank(summary, sort_by, ascending)

    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(ANALYSIS_ROOT / "summary.csv", index=False)
    plot_runs(runs)

    shown = [c for c in choose_columns(ranked, None, False, sort_by, flat=False)]
    by_key = {(run.split, run.experiment): run for run in runs}

    lines = [
        f"# Results (data version {VERSION})",
        "",
        f"Runs are ranked by `{sort_by}` ({'ascending' if ascending else 'descending'}) within each split. ",
        "Full numbers are in `summary.csv`.",
        "",
    ]

    for split, group in ranked.groupby("split", sort=False):
        held_out = group["held_out"].iloc[0]
        test_set = (
            "a random 15% of every dataset" if held_out == "-" else f"`{held_out}`, held out of training entirely"
        )
        ordered = [by_key[(split, name)] for name in group["experiment"]]  # pyright: ignore[reportArgumentType]

        lines += [f"## {split}", "", f"Test set: {test_set}.", ""]

        table = group[shown].copy()
        table.insert(0, "#", range(1, len(table) + 1))
        lines += [markdown_table(table), ""]

        lines += [
            "### Test accuracy by dataset",
            "",
            markdown_table(dataset_frame(ordered, "accuracy").reset_index()),
            "",
        ]
        lines += [
            "### Share of AI tracks detected, by generating model",
            "",
            markdown_table(generator_frame(ordered).reset_index()),
            "",
        ]

        lines += ["### Training curves", ""]

        for run in ordered:
            lines += [f"**{run.experiment}**", "", f"![{run.name}]({split}/{run.experiment}/curves.png)", ""]

    path = ANALYSIS_ROOT / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {path}")


def cmd_retest(args: argparse.Namespace) -> None:
    from aihumanmusic.analysis.training_nn.retest import retest_runs

    retest_runs(load_runs(args.split, args.experiment), args.device, args.num_workers)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aihumanmusic.training_nn.analysis",
        description="Summarise, plot and re-test the saved training_nn runs.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    filters = argparse.ArgumentParser(add_help=False)
    filters.add_argument("--split", nargs="+", metavar="NAME", help="only these splits (default: all)")
    filters.add_argument("--experiment", nargs="+", metavar="NAME", help="only these experiments (default: all)")

    summary = commands.add_parser("summary", parents=[filters], help="print a ranked table of every run")
    summary.add_argument(
        "--sort-by",
        default="val_ce",
        metavar="METRIC",
        help="any column of the saved summary.csv, e.g. val_loss, train_acc, test_f1. "
        "'f1' is shorthand for 'test_f1'. Default: val_ce, the early-stopping criterion.",
    )
    summary.add_argument("--reverse", action="store_true", help="flip the default order (best first)")
    summary.add_argument("--flat", action="store_true", help="one table across all splits instead of one per split")
    summary.add_argument("--columns", nargs="+", metavar="COL", help="show exactly these columns")
    summary.add_argument("--wide", action="store_true", help="show every column")
    summary.add_argument(
        "--per-dataset",
        nargs="?",
        const="accuracy",
        metavar="METRIC",
        help="also print test METRIC (default: accuracy) per dataset, one column per experiment",
    )
    summary.add_argument(
        "--per-generator",
        action="store_true",
        help="also print the share of AI test tracks detected, per generating model",
    )
    summary.set_defaults(func=cmd_summary)

    plot = commands.add_parser("plot", parents=[filters], help="save train-vs-val curves for every run")
    plot.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        metavar="NAME",
        help="metrics to draw, one panel each (default: loss ce acc)",
    )
    plot.add_argument("--show", action="store_true", help="also open the figures in a window")
    plot.set_defaults(func=cmd_plot)

    export = commands.add_parser(
        "export", parents=[filters], help="write summary.csv, plots and a report.md for committing to git"
    )
    export.add_argument("--sort-by", default="val_ce", metavar="METRIC", help="ranking metric (default: val_ce)")
    export.add_argument("--reverse", action="store_true", help="flip the default order (best first)")
    export.set_defaults(func=cmd_export)

    retest = commands.add_parser("retest", parents=[filters], help="reload best.pt and evaluate on the test set again")
    retest.add_argument("--device", help="e.g. cuda, cuda:1, cpu (default: cuda if available)")
    retest.add_argument("--num-workers", type=int, help="override the DataLoader workers used in training")
    retest.set_defaults(func=cmd_retest)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
