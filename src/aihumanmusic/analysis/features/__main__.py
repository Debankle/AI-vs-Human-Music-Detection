from aihumanmusic.analysis.features import confounds, distributions, generators, separability, structure
from aihumanmusic.analysis.features.classes import label_name
from aihumanmusic.config import VERSION
from aihumanmusic.paths import OUTPUTS_ROOT

from .load import load_features

ANALYSIS_ROOT = OUTPUTS_ROOT / "analysis" / VERSION / "features"

STEPS = (distributions, confounds, generators, structure, separability)


def main() -> None:
    data, features = load_features()

    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)

    counts = data.groupby(["dataset", "label"]).size().unstack(fill_value=0)
    counts.columns = [label_name(label) for label in counts.columns]

    print(counts)

    for step in STEPS:
        print(f"\n=== {step.__name__.rsplit('.', 1)[-1]} ===")
        step.run(data, features, ANALYSIS_ROOT)

    print(f"\nSaved to {ANALYSIS_ROOT}")


if __name__ == "__main__":
    main()
