import os
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.autoencoder import ConvAutoencoder


BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3
SEED = 42
VAL_FRACTION = 0.10


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data"
)

CHECKPOINT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "checkpoints"
)

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

BEST_ENCODER_PATH = os.path.join(
    CHECKPOINT_DIR,
    "reconstruction_encoder.pt"
)

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "reconstruction_model_best.pt"
)


transform = transforms.ToTensor()

base_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=transform
)


num_samples = len(base_dataset)

indices = np.arange(num_samples)

rng = np.random.default_rng(SEED)
rng.shuffle(indices)

num_val = int(
    num_samples * VAL_FRACTION
)

val_indices = indices[:num_val]
train_indices = indices[num_val:]

train_subset = Subset(
    base_dataset,
    train_indices
)

val_subset = Subset(
    base_dataset,
    val_indices
)

print(
    "SSL training images:",
    len(train_subset)
)

print(
    "SSL validation images:",
    len(val_subset)
)


train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


model = ConvAutoencoder().to(
    device
)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def evaluate_reconstruction(
    model,
    loader
):
    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        for images, _ in loader:

            images = images.to(device)

            reconstructed = model(images)

            loss = criterion(
                reconstructed,
                images
            )

            running_loss += (
                loss.item()
            )

    return (
        running_loss
        / len(loader)
    )


best_val_loss = float("inf")
best_epoch = -1


for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for images, _ in train_loader:

        images = images.to(device)

        optimizer.zero_grad()

        reconstructed = model(images)

        loss = criterion(
            reconstructed,
            images
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
        )

    train_loss = (
        running_loss
        / len(train_loader)
    )

    val_loss = evaluate_reconstruction(
        model,
        val_loader
    )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Train Loss: {train_loss:.6f} "
        f"| Val Loss: {val_loss:.6f}"
    )

    # Save checkpoint with LOWEST validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict":
                    model.state_dict(),
                "val_loss":
                    best_val_loss
            },
            BEST_MODEL_PATH
        )

        torch.save(
            model.encoder.state_dict(),
            BEST_ENCODER_PATH
        )

        print(
            "  -> Saved new best reconstruction checkpoint"
        )


print("\n" + "=" * 60)
print("RECONSTRUCTION SSL PRETRAINING COMPLETE")
print("=" * 60)

print(
    f"Best epoch: {best_epoch}"
)

print(
    f"Best validation reconstruction loss: "
    f"{best_val_loss:.6f}"
)

print(
    "\nBest encoder saved to:"
)

print(
    BEST_ENCODER_PATH
)