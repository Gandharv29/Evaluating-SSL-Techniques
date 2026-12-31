import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.cnn import CIFAR10Classifier


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=False,
        transform=transform
    )

    # Use only 256 samples for a quick smoke test
    small_subset = Subset(train_dataset, range(256))

    train_loader = DataLoader(
        small_subset,
        batch_size=32,
        shuffle=True
    )

    model = CIFAR10Classifier().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        print(
            f"Batch {batch_idx + 1} | "
            f"Loss: {loss.item():.4f} | "
            f"Output shape: {outputs.shape}"
        )

        # Only run 3 batches
        if batch_idx == 2:
            break

    print("\nSmoke test completed successfully.")


if __name__ == "__main__":
    main()