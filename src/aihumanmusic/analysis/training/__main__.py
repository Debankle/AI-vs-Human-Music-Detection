import argparse
from collections.abc import Sequence

from aihumanmusic.analysis.training.plots import plot_all
from aihumanmusic.analysis.training.report import build_report, print_summary
from aihumanmusic.analysis.training.runs import ANALYSIS_ROOT, load_runs, summary_frame
from aihumanmusic.analysis.training.tables import DATASET_METRICS, RANKABLE, build_analysis, rank, split_comparison


def cmd_summary(args: argparse.Namespace) -> None:
    runs = load_runs(args.split, args.feature_set, args.model)
    summary = summary_frame(runs)
    ranked = rank(summary, args.metric)

    if ranked.empty:
        raise SystemExit(f"No run has a {args.metric} value, so nothing can be ranked.")

    print_summary(summary, ranked, args.metric, args.top)


def cmd_plot(args: argparse.Namespace) -> None:
    runs = load_runs()

    plot_all(build_analysis(runs, args.metric, args.top), runs)


def cmd_export(args: argparse.Namespace) -> None:
    runs = load_runs()
    analysis = build_analysis(runs, args.metric, args.top)

    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)

    analysis.summary.to_csv(ANALYSIS_ROOT / "summary.csv", index=False)
    split_comparison(analysis.summary, args.metric, analysis.ascending).to_csv(
        ANALYSIS_ROOT / "split_comparison.csv", index=False
    )

    if not analysis.datasets.empty:
        analysis.datasets.to_csv(ANALYSIS_ROOT / "per_dataset.csv", index=False)

    if not analysis.families.empty:
        analysis.families.to_csv(ANALYSIS_ROOT / "family_importance.csv", index=False)
        analysis.features.to_csv(ANALYSIS_ROOT / "feature_importance.csv", index=False)

    figures = plot_all(analysis, runs)

    report_path = ANALYSIS_ROOT / "report.md"
    report_path.write_text(build_report(analysis, args.dataset_metric, figures), encoding="utf-8")

    print(f"Wrote {report_path} and the CSVs next to it ({len(analysis.summary)} runs).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m <training package>.analysis",
        description="Rank, compare, plot and report the sklearn-on-features runs.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--metric", choices=RANKABLE, default="test_auc", help="ranking metric (default: test_auc)")
    shared.add_argument(
        "--top",
        type=int,
        default=10,
        help="runs shown per split, and the number of each split's best runs feature importance is averaged over",
    )

    summary = commands.add_parser("summary", parents=[shared], help="print the rankings (writes nothing)")
    summary.add_argument("--split", nargs="+", metavar="NAME", help="only these splits (default: all)")
    summary.add_argument("--feature-set", nargs="+", metavar="NAME", help="only these feature sets (default: all)")
    summary.add_argument("--model", nargs="+", metavar="NAME", help="only these models (default: all)")
    summary.set_defaults(func=cmd_summary)

    plot = commands.add_parser("plot", parents=[shared], help="save the figures")
    plot.set_defaults(func=cmd_plot)

    export = commands.add_parser("export", parents=[shared], help="save CSVs, figures and a Markdown report.md")
    export.add_argument(
        "--dataset-metric",
        choices=DATASET_METRICS,
        default="accuracy",
        help="per-test-dataset metric shown in the report (default: accuracy)",
    )
    export.set_defaults(func=cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
