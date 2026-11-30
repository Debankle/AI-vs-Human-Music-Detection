from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from aihumanmusic.labels import Label


@dataclass(frozen=True)
class FeatureSet:
    name: str
    include_prefixes: tuple[str, ...] | None = None
    exclude_prefixes: tuple[str, ...] = ()

    def resolve(self, available_features: list[str]) -> list[str]:
        if self.include_prefixes is None:
            selected = list(available_features)
        else:
            selected = [feature for feature in available_features if feature.startswith(self.include_prefixes)]

        if self.exclude_prefixes:
            selected = [feature for feature in selected if not feature.startswith(self.exclude_prefixes)]

        if not selected:
            raise ValueError(
                f"Feature set {self.name!r} resolved to no features. Available features: {available_features}"
            )
        return selected


_SPECTRAL_SHAPE_PREFIXES = (
    "spectral_centroid_",
    "spectral_flatness_",
    "spectral_bandwidth_",
    "spectral_rolloff_",
    "spectral_contrast_",
)

FEATURE_SETS: dict[str, FeatureSet] = {
    "all": FeatureSet("all"),
    "no_rms": FeatureSet("no_rms", exclude_prefixes=("rms_",)),
    "spectral_shape": FeatureSet("spectral_shape", include_prefixes=_SPECTRAL_SHAPE_PREFIXES),
    "contrast_only": FeatureSet("contrast_only", include_prefixes=("spectral_contrast_",)),
    "rms_only": FeatureSet("rms_only", include_prefixes=("rms_",)),
    "zcr_only": FeatureSet("zcr_only", include_prefixes=("zero_crossing_rate_",)),
}


def resolve_feature_set(name: str, available_features: list[str]) -> list[str]:
    try:
        feature_set = FEATURE_SETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown feature set {name!r}. Available: {sorted(FEATURE_SETS)}") from exc
    return feature_set.resolve(available_features)


def feature_family(feature: str) -> str:
    if feature.startswith("spectral_contrast_"):
        return "spectral_contrast"
    if feature.startswith("spectral_centroid_"):
        return "spectral_centroid"
    if feature.startswith("spectral_flatness_"):
        return "spectral_flatness"
    if feature.startswith("spectral_bandwidth_"):
        return "spectral_bandwidth"
    if feature.startswith("spectral_rolloff_"):
        return "spectral_rolloff"
    if feature.startswith("zero_crossing_rate_"):
        return "zero_crossing_rate"
    if feature.startswith("rms_"):
        return "rms"
    return feature.split("_")[0]


def _eta_squared_by_dataset(values: pd.Series, datasets: pd.Series) -> float | None:
    frame = pd.DataFrame({"value": values, "dataset": datasets}).dropna()
    if len(frame) < 2 or frame["dataset"].nunique() < 2:
        return None

    overall_mean = float(frame["value"].mean())
    total_ss = float(((frame["value"] - overall_mean) ** 2).sum())
    if total_ss == 0.0:
        return 0.0

    between_ss = 0.0
    for _, group in frame.groupby("dataset", observed=True):
        between_ss += len(group) * (float(group["value"].mean()) - overall_mean) ** 2
    return float(between_ss / total_ss)


def _univariate_auc(values: pd.Series, labels: pd.Series) -> tuple[float | None, float | None]:
    frame = pd.DataFrame({"value": values, "label": labels}).dropna()
    if frame["label"].nunique() != 2 or frame["value"].nunique() < 2:
        return None, None

    binary_labels = (frame["label"].to_numpy() == int(Label.AI)).astype(np.int64)
    auc = float(roc_auc_score(binary_labels, frame["value"]))
    return auc, max(auc, 1.0 - auc)


def build_feature_diagnostics(
    data: pd.DataFrame,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, object]] = []
    auc_rows: list[dict[str, object]] = []

    for feature in feature_names:
        pooled_auc, pooled_auc_abs = _univariate_auc(data[feature], data["label"])
        summary_rows.append(
            {
                "feature": feature,
                "family": feature_family(feature),
                "dataset_eta_squared": _eta_squared_by_dataset(data[feature], data["dataset"]),
                "pooled_label_auc": pooled_auc,
                "pooled_label_auc_directionless": pooled_auc_abs,
                "missing_fraction": float(data[feature].isna().mean()),
            }
        )

        for dataset, group in data.groupby("dataset", observed=True):
            auc, auc_abs = _univariate_auc(group[feature], group["label"])
            auc_rows.append(
                {
                    "feature": feature,
                    "family": feature_family(feature),
                    "dataset": str(dataset),
                    "tracks": len(group),
                    "label_auc": auc,
                    "label_auc_directionless": auc_abs,
                }
            )

    summary = pd.DataFrame(summary_rows)
    per_dataset_auc = pd.DataFrame(auc_rows)
    if not summary.empty:
        summary = summary.sort_values(
            ["dataset_eta_squared", "pooled_label_auc_directionless"],
            ascending=[False, False],
            na_position="last",
        )
    return summary, per_dataset_auc
