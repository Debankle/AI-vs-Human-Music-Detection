from dataclasses import dataclass

SEED = 42
CV_FOLDS = 3


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    test_datasets: tuple[str, ...]
    train_datasets: tuple[str, ...] | None = None


DATASET_SPLITS: tuple[DatasetSplit, ...] = (
    DatasetSplit(
        name="sleepyjesse",
        test_datasets=("sleepyjesse",),
    ),
    DatasetSplit(
        name="fma_sonics",
        test_datasets=("free_music_archive_large", "sonics"),
    ),
    DatasetSplit(
        name="jamendo_to_sleepyjesse",
        train_datasets=("jamendo_max_caps", "haim"),
        test_datasets=("sleepyjesse",),
    ),
    DatasetSplit(
        name="train_big_test_rest",
        train_datasets=("free_music_archive_large", "sonics"),
        test_datasets=("aime", "haim", "jamendo_max_caps", "sleepyjesse"),
    ),
)

COMPUTE_PERMUTATION_IMPORTANCE = True
PERMUTATION_REPEATS = 5

GRIDSEARCH_N_JOBS = -1

SKIP_COMPLETED_RUNS = True

FEATURE_SET_NAMES: tuple[str, ...] = (
    "all",
    "no_rms",
    "spectral_shape",
    "contrast_only",
    "rms_only",
    "zcr_only",
)

MODEL_NAMES: tuple[str, ...] = (
    "logreg",
    "linear_svm",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "gaussian_nb",
    "knn",
)

DATASET_PROBE_FEATURE_SET_NAMES: tuple[str, ...] = (
    "all",
    "no_rms",
)
DATASET_PROBE_MODELS: tuple[str, ...] = ("logreg", "extra_trees")
