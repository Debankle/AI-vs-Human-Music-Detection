from __future__ import annotations

from aihumanmusic.analysis.features.load import load_features
from aihumanmusic.paths import OUTPUTS_ROOT

from .features import build_feature_diagnostics
from .splits import validate_input_data


def main() -> None:
    raw_data, raw_features = load_features()
    data = validate_input_data(raw_data)
    features = list(raw_features)

    summary, per_dataset_auc = build_feature_diagnostics(data, features)
    out = OUTPUTS_ROOT / "training" / "feature_diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out / "feature_summary.csv", index=False)
    per_dataset_auc.to_csv(out / "feature_auc_by_dataset.csv", index=False)

    family_summary = (
        summary.groupby("family", as_index=False)
        .agg(
            feature_count=("feature", "count"),
            mean_dataset_eta_squared=("dataset_eta_squared", "mean"),
            mean_pooled_label_auc=("pooled_label_auc_directionless", "mean"),
        )
        .sort_values("mean_dataset_eta_squared", ascending=False)
    )
    family_summary.to_csv(out / "feature_family_summary.csv", index=False)

    print("Feature families with the strongest dataset association:")
    print(family_summary.to_string(index=False))
    print("\nIndividual features:")
    print(summary.head(20).to_string(index=False))
    print(f"\nSaved diagnostics to {out}")


if __name__ == "__main__":
    main()
