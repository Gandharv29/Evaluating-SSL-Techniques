import torch
import torch.nn as nn

from models.cnn import CNNEncoder


class ConvAutoencoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        self.encoder = CNNEncoder(
            embedding_dim=embedding_dim
        )

        # Decoder:
        # 128-d embedding -> reconstructed 3x32x32 image
        self.decoder = nn.Sequential(
            nn.Linear(
                embedding_dim,
                128 * 8 * 8
            ),

            nn.ReLU(),

            nn.Unflatten(
                1,
                (128, 8, 8)
            ),

            nn.ConvTranspose2d(
                128,
                64,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.ConvTranspose2d(
                64,
                32,
                kernel_size=4,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                32,
                3,
                kernel_size=3,
                padding=1
            ),

            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.encoder(x)

        reconstruction = self.decoder(
            features
        )

        return reconstruction