import torch
from torch import Tensor, nn

from aihumanmusic.training_nn.train_complex import Classifier, fit


class CNNLSTMClassifier(Classifier):
    def __init__(
        self,
        input_shape: tuple[int, int],
        n_classes: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.MaxPool2d(2),
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )

        # Concatenate temporal mean and maximum pooling.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 4, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        # (B, 128, F, T)
        x = self.cnn(x)

        # Average over frequency, preserving time.
        # (B, 128, F, T) -> (B, T, 128)
        x = x.mean(dim=2).transpose(1, 2)

        # (B, T, 2 * hidden_size)
        x, _ = self.lstm(x)

        # Aggregate information across the sequence.
        mean = x.mean(dim=1)
        maximum = x.amax(dim=1)

        x = torch.cat((mean, maximum), dim=1)

        return self.classifier(x)


if __name__ == "__main__":
    fit("cnn_lstm", lambda shape, _: CNNLSTMClassifier(shape))
