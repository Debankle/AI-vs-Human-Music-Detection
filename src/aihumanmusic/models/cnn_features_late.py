import torch
from torch import Tensor, nn

from aihumanmusic.training_nn.train_complex import Classifier, fit


class CNNFeatureLateClassifier(Classifier):
    def __init__(
        self,
        num_features: int,
        n_classes: int = 2,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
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
            nn.Linear(64 * 8 * 16 + num_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: Tensor, features: Tensor) -> Tensor:
        x = self.pool(self.features(x))
        x = x.flatten(start_dim=1)

        x = torch.cat((x, features), dim=1)

        return self.classifier(x)


if __name__ == "__main__":
    fit("cnn_features_late", lambda shape, n: CNNFeatureLateClassifier(n), include_features=True)
