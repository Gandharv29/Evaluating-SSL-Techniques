import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc = nn.Linear(128, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class CIFAR10Classifier(nn.Module):
    def __init__(self, embedding_dim=128, num_classes=10):
        super().__init__()

        self.encoder = CNNEncoder(embedding_dim)

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x