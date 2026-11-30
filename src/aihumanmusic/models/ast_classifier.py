import warnings

import torch
from torch import Tensor, nn

from aihumanmusic.training_nn.train_complex import Classifier, fit


class ASTClassifier(Classifier):
    def __init__(
        self,
        input_shape: tuple[int, int],
        n_classes: int = 2,
        patch_size: tuple[int, int] = (16, 16),
        patch_stride: tuple[int, int] = (16, 16),
        embed_dim: int = 192,
        num_heads: int = 6,
        depth: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        height, width = input_shape
        patch_h, patch_w = patch_size
        stride_h, stride_w = patch_stride

        if height < patch_h or width < patch_w:
            raise ValueError(f"Input shape {input_shape} is smaller than patch size {patch_size}")

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.patch_embed = nn.Conv2d(
            1,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_stride,
        )

        num_patches_h = (height - patch_h) // stride_h + 1
        num_patches_w = (width - patch_w) // stride_w + 1
        num_patches = num_patches_h * num_patches_w

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=depth,
                norm=nn.LayerNorm(embed_dim),
            )

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, n_classes),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        batch_size = x.shape[0]

        # (B, 1, H, W) -> (B, embed_dim, patch_h, patch_w)
        x = self.patch_embed(x)

        # Flatten the spatial patch grid into a token sequence.
        # (B, D, H', W') -> (B, H' * W', D)
        x = x.flatten(start_dim=2).transpose(1, 2)

        # Prepend the classification token.
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls, x), dim=1)

        if x.shape[1] != self.pos_embed.shape[1]:
            raise ValueError(
                "Input spectrogram dimensions differ from the dimensions used to initialise ASTClassifier."
            )

        x = self.dropout(x + self.pos_embed)
        x = self.transformer(x)

        # The classification token represents the entire spectrogram.
        return self.classifier(x[:, 0])


if __name__ == "__main__":
    fit("ast", lambda shape, _: ASTClassifier(shape), batch_size=8, lr=3e-4)
