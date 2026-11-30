import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from aihumanmusic.training_nn.train_complex import Classifier, fit


class ConvVAEClassifier(Classifier):
    def __init__(
        self,
        input_shape: tuple[int, int],
        latent_dim: int = 128,
        num_classes: int = 2,
        recon_weight: float = 1.0,
        beta: float = 1e-4,
    ) -> None:
        super().__init__()

        self.input_shape = input_shape
        self.recon_weight = recon_weight
        self.beta = beta

        height, width = input_shape
        pad_h, pad_w = -height % 16, -width % 16
        self.pad = (0, pad_w, 0, pad_h)
        self.encoded_shape = (256, (height + pad_h) // 16, (width + pad_w) // 16)
        encoded_size = math.prod(self.encoded_shape)

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )

        self.fc_mu = nn.Linear(encoded_size, latent_dim)
        self.fc_logvar = nn.Linear(encoded_size, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, encoded_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(latent_dim, num_classes),
        )

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self.encoder(F.pad(x, self.pad)).flatten(start_dim=1)
        return self.fc_mu(features), self.fc_logvar(features).clamp(-12.0, 12.0)

    def decode(self, z: Tensor) -> Tensor:
        features = self.decoder_input(z).reshape(-1, *self.encoded_shape)
        height, width = self.input_shape
        return self.decoder(features)[:, :, :height, :width]

    def forward(self, x: Tensor) -> Tensor:
        mu, _ = self.encode(x)
        return self.classifier(mu)

    def step(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        reconstruction = self.decode(z)
        logits = self.classifier(mu)

        ce = F.cross_entropy(logits, y)
        recon = F.mse_loss(reconstruction, x)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()

        loss = ce + self.recon_weight * recon + self.beta * kl
        return loss, logits, {"recon": recon, "kl": kl}


if __name__ == "__main__":
    fit("vae", lambda shape, _: ConvVAEClassifier(shape))
