import torch
from torch import Tensor, nn

from aihumanmusic.training_nn.train_complex import Classifier, fit


class CNNFeatureEarlyClassifier(Classifier):
    def __init__(
        self,
        num_features: int,
        n_classes: int = 2,
    ) -> None:
        super().__init__()

        feature_dim = 32

        self.feature_projection = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, feature_dim),
            nn.GELU(),
        )

        self.features = nn.Sequential(
            nn.Conv2d(1 + feature_dim, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((8, 16))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 16, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: Tensor, features: Tensor) -> Tensor:
        projected = self.feature_projection(features)
        projected = projected.unsqueeze(-1).unsqueeze(-1)

        projected = projected.expand(
            -1,
            -1,
            x.shape[-2],
            x.shape[-1],
        )

        x = torch.cat((x, projected), dim=1)

        return self.classifier(self.pool(self.features(x)))


if __name__ == "__main__":
    fit(
        "cnn_features_early",
        lambda shape, n: CNNFeatureEarlyClassifier(n),
        include_features=True,
    )
