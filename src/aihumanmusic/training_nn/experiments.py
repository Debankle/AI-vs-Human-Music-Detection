from collections.abc import Callable
from dataclasses import dataclass

from aihumanmusic.models import (
    ASTClassifier,
    CNNClassifier,
    CNNFeatureEarlyClassifier,
    CNNFeatureLateClassifier,
    CNNLSTMClassifier,
    ConvVAEClassifier,
)


@dataclass(frozen=True)
class Experiment:
    name: str
    build_model: Callable
    include_features: bool = False
    batch_size: int = 32
    lr: float = 1e-3


EXPERIMENTS = [
    Experiment(
        name="cnn",
        build_model=lambda shape, _: CNNClassifier(),
    ),
    Experiment(name="conv_vae", build_model=lambda shape, _: ConvVAEClassifier(shape)),
    Experiment(
        name="cnn_lstm",
        build_model=lambda shape, _: CNNLSTMClassifier(shape),
    ),
    Experiment(
        name="ast",
        build_model=lambda shape, _: ASTClassifier(shape),
        batch_size=8,
        lr=3e-4,
    ),
    Experiment(
        name="cnn_features_early",
        build_model=lambda shape, n: CNNFeatureEarlyClassifier(n),
        include_features=True,
    ),
    Experiment(
        name="cnn_features_late",
        build_model=lambda shape, n: CNNFeatureLateClassifier(n),
        include_features=True,
    ),
]
