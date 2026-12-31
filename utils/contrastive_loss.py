

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):

        batch_size = z1.shape[0]
        device = z1.device

        z = torch.cat([z1, z2], dim=0)

        # Calculate pairwise cosine similarity
        similarity = torch.matmul(z, z.T)

        similarity = similarity / self.temperature

        # Exclude self-similarity from the denominator
        mask = torch.eye(
            2 * batch_size,
            dtype=torch.bool,
            device=device
        )

        similarity = similarity.masked_fill(
            mask,
            float("-inf")
        )

        # Positive-pair indices
        targets = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(0, batch_size)
        ]).to(device)

        # Cross-entropy contrastive loss
        loss = F.cross_entropy(similarity, targets)

        return loss
