
import os
import csv
import torch
import torch.optim as optim

from torch.utils.data import DataLoader, Subset

from models.contrastive_model import SimCLRModel
from utils.contrastive_dataset import (
    CIFAR10ContrastiveDataset,
    ContrastiveTransform
)
from utils.contrastive_loss import NTXentLoss


ROOT = "./data"

BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 0.001
TEMPERATURE = 0.5

TRAIN_SIZE = 45000
VAL_SIZE = 5000

SEED = 42
NUM_WORKERS = 0

CHECKPOINT_DIR = "results/checkpoints"
RESULTS_DIR = "results"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


train_dataset = CIFAR10ContrastiveDataset(
    root=ROOT,
    train=True,
    download=True,
    transform=ContrastiveTransform()
)

# Same augmentation pipeline as training.
# Validation randomness will be controlled inside validate().
val_dataset = CIFAR10ContrastiveDataset(
    root=ROOT,
    train=True,
    download=True,
    transform=ContrastiveTransform()
)


# Generate a fixed 45,000 / 5,000 split.
generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(train_dataset),
    generator=generator
).tolist()

train_indices = indices[:TRAIN_SIZE]
val_indices = indices[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(val_dataset, val_indices)



train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
    drop_last=True
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
    drop_last=True
)

print("Training images:", len(train_subset))
print("Validation images:", len(val_subset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


model = SimCLRModel(
    embedding_dim=128,
    projection_dim=64
).to(device)

criterion = NTXentLoss(
    temperature=TEMPERATURE
)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_samples = 0

    for view1, view2 in train_loader:

        view1 = view1.to(device)
        view2 = view2.to(device)

        images = torch.cat([view1, view2], dim=0)

        optimizer.zero_grad()

        _, projections = model(images)

        z1, z2 = projections.chunk(2, dim=0)

        loss = criterion(z1, z2)

        loss.backward()
        optimizer.step()

        batch_size = view1.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def validate():

    model.eval()

    total_loss = 0.0
    total_samples = 0

    # Preserve the current random-number generator state.
    rng_state = torch.get_rng_state()

    cuda_rng_states = None

    if torch.cuda.is_available():
        cuda_rng_states = torch.cuda.get_rng_state_all()

    # Reset the random seed to generate identical
    # validation augmentations at every epoch.
    torch.manual_seed(SEED + 10000)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + 10000)

    try:

        with torch.no_grad():

            for view1, view2 in val_loader:

                view1 = view1.to(device)
                view2 = view2.to(device)

                images = torch.cat([view1, view2], dim=0)

                _, projections = model(images)

                z1, z2 = projections.chunk(2, dim=0)

                loss = criterion(z1, z2)

                batch_size = view1.size(0)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

    finally:

        # Restore training random-number generator states.
        torch.set_rng_state(rng_state)

        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

    return total_loss / total_samples


best_val_loss = float("inf")
history = []

for epoch in range(EPOCHS):

    train_loss = train_one_epoch()

    val_loss = validate()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    # Select checkpoint using validation contrastive loss.
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        # Save encoder separately for downstream fine-tuning.
        torch.save(
            model.encoder.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                "contrastive_encoder.pt"
            )
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "train_loss": train_loss
            },
            os.path.join(
                CHECKPOINT_DIR,
                "contrastive_model_best.pt"
            )
        )

        print("Best contrastive checkpoint saved.")


csv_path = os.path.join(
    RESULTS_DIR,
    "contrastive_pretraining_metrics.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "epoch",
            "train_loss",
            "val_loss"
        ]
    )

    writer.writeheader()
    writer.writerows(history)


print("\nContrastive pretraining completed.")

print("Best validation loss:", best_val_loss)

print(
    "Training metrics saved to:",
    csv_path
)

print(
    "Encoder checkpoint saved to:",
    os.path.join(CHECKPOINT_DIR, "contrastive_encoder.pt")
)

print(
    "Full model checkpoint saved to:",
    os.path.join(CHECKPOINT_DIR, "contrastive_model_best.pt")
)
