import os
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from utils.rotation_dataset import RotationDataset
from models.rotation_model import RotationModel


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


PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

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
    "rotation_encoder.pt"
)

BEST_MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "rotation_model_best.pt"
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


print(
    f"SSL training images: {len(train_indices)}"
)

print(
    f"SSL validation images: {len(val_indices)}"
)


# RotationDataset randomly chooses:
# 0 -> 0 degrees
# 1 -> 90 degrees
# 2 -> 180 degrees
# 3 -> 270 degrees
# every time an image is loaded.

train_base_subset = Subset(
    base_dataset,
    train_indices
)

rotation_train_dataset = RotationDataset(
    train_base_subset
)


# For validation we do NOT want the rotation of an image to
# randomly change every epoch.
# Therefore each validation image gets one fixed rotation.

class FixedRotationDataset(Dataset):

    def __init__(
        self,
        base_dataset,
        seed=42
    ):

        self.base_dataset = base_dataset

        rng = np.random.default_rng(seed)

        self.rotation_labels = rng.integers(
            low=0,
            high=4,
            size=len(base_dataset)
        )

    def __len__(self):

        return len(
            self.base_dataset
        )

    def __getitem__(
        self,
        index
    ):

        image, _ = self.base_dataset[index]

        rotation_label = int(
            self.rotation_labels[index]
        )

        rotated_image = torch.rot90(
            image,
            k=rotation_label,
            dims=[1, 2]
        )

        return (
            rotated_image,
            rotation_label
        )


val_base_subset = Subset(
    base_dataset,
    val_indices
)

rotation_val_dataset = FixedRotationDataset(
    val_base_subset,
    seed=SEED
)


train_loader = DataLoader(
    rotation_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    rotation_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


model = RotationModel().to(
    device
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def evaluate_rotation(
    model,
    loader
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += (
                labels.size(0)
            )

    average_loss = (
        running_loss
        / len(loader)
    )

    accuracy = (
        correct / total
    )

    return (
        average_loss,
        accuracy
    )


best_val_accuracy = -1.0
best_epoch = -1


for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0


    for images, rotation_labels in train_loader:

        images = images.to(
            device
        )

        rotation_labels = rotation_labels.to(
            device
        )

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            rotation_labels
        )

        loss.backward()

        optimizer.step()


        running_loss += (
            loss.item()
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            predictions
            == rotation_labels
        ).sum().item()


        total += (
            rotation_labels.size(0)
        )


    train_loss = (
        running_loss
        / len(train_loader)
    )

    train_accuracy = (
        correct / total
    )


    val_loss, val_accuracy = evaluate_rotation(
        model,
        val_loader
    )


    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Acc: {train_accuracy:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Val Acc: {val_accuracy:.4f}"
    )


    if val_accuracy > best_val_accuracy:

        best_val_accuracy = (
            val_accuracy
        )

        best_epoch = (
            epoch + 1
        )


        torch.save(
            {
                "epoch":
                    best_epoch,

                "model_state_dict":
                    model.state_dict(),

                "val_accuracy":
                    best_val_accuracy,

                "val_loss":
                    val_loss
            },
            BEST_MODEL_PATH
        )


        # Save encoder separately.
        # This is what we will later use
        # for CIFAR-10 classification.
        torch.save(
            model.encoder.state_dict(),
            BEST_ENCODER_PATH
        )


        print(
            "  -> Saved new best "
            "rotation checkpoint"
        )


print("\n" + "=" * 60)

print(
    "ROTATION SSL PRETRAINING COMPLETE"
)

print("=" * 60)

print(
    f"Best epoch: {best_epoch}"
)

print(
    f"Best validation rotation accuracy: "
    f"{best_val_accuracy:.4f}"
)

print(
    "\nBest encoder saved to:"
)

print(
    BEST_ENCODER_PATH
)