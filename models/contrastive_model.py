
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cnn import CNNEncoder


class SimCLRModel(nn.Module):
    def __init__(self, embedding_dim=128, projection_dim=64):
        super().__init__()

        self.encoder = CNNEncoder(
            embedding_dim=embedding_dim
        )

        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, projection_dim)
        )

    def forward(self, x):

        h = self.encoder(x)

        z = self.projector(h)

        z = F.normalize(z, dim=1)

        return h, z
