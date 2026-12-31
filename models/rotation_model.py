import torch.nn as nn

from models.cnn import CNNEncoder


class RotationModel(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        self.encoder = CNNEncoder(
            embedding_dim=embedding_dim
        )

        self.rotation_head = nn.Linear(
            embedding_dim,
            4
        )

    def forward(self, x):
        features = self.encoder(x)

        rotation_logits = self.rotation_head(
            features
        )

        return rotation_logits