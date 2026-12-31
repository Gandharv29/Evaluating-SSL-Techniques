import os
import csv
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score

from models.cnn import CIFAR10Classifier


BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 1e-3

SUBSETS = [
    "1pct",
    "5pct",
    "10pct",
    "25pct"
]


PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data"
)

SPLIT_DIR = os.path.join(
    PROJECT_ROOT,
    "splits"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

CHECKPOINT_DIR = os.path.join(
    RESULTS_DIR,
    "checkpoints"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

eval_transform = transforms.Compose([
    transforms.ToTensor()
])


# training dataset gets augmentation
train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=train_transform
)


# validation dataset uses same images,
# but WITHOUT random augmentation
val_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=eval_transform
)


test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=eval_transform
)


test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro"
    )

    return accuracy, f1


def train_one_subset(subset_name):

    print("\n" + "=" * 60)
    print(f"Training baseline: {subset_name}")
    print("=" * 60)

    train_indices = np.load(
        os.path.join(
            SPLIT_DIR,
            f"{subset_name}_train.npy"
        )
    )

    val_indices = np.load(
        os.path.join(
            SPLIT_DIR,
            f"{subset_name}_val.npy"
        )
    )

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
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

    # Fresh model for every subset
    model = CIFAR10Classifier().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_accuracy = -1.0
    best_epoch = -1

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"baseline_{subset_name}.pt"
    )

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        average_loss = (
            running_loss /
            len(train_loader)
        )

        val_accuracy, val_f1 = evaluate(
            model,
            val_loader
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Val Acc: {val_accuracy:.4f} "
            f"| Val F1: {val_f1:.4f}"
        )

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "val_accuracy":
                        best_val_accuracy,
                    "subset":
                        subset_name
                },
                checkpoint_path
            )

            print(
                f"  -> Saved new best checkpoint"
            )


    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )


    test_accuracy, test_f1 = evaluate(
        model,
        test_loader
    )

    print("\nBest model:")
    print("Best epoch:", best_epoch)
    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )
    print(
        f"Test accuracy: "
        f"{test_accuracy:.4f}"
    )
    print(
        f"Test macro F1: "
        f"{test_f1:.4f}"
    )

    return {
        "method": "baseline",
        "label_fraction": subset_name,
        "best_epoch": best_epoch,
        "best_val_accuracy":
            best_val_accuracy,
        "test_accuracy":
            test_accuracy,
        "test_macro_f1":
            test_f1
    }


if __name__ == "__main__":

    results = []

    for subset_name in SUBSETS:

        result = train_one_subset(
            subset_name
        )

        results.append(result)


    csv_path = os.path.join(
        RESULTS_DIR,
        "baseline_metrics.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        fieldnames = [
            "method",
            "label_fraction",
            "best_epoch",
            "best_val_accuracy",
            "test_accuracy",
            "test_macro_f1"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print("\n" + "=" * 60)
    print("FINAL BASELINE RESULTS")
    print("=" * 60)

    for result in results:

        print(
            f"{result['label_fraction']:6s} "
            f"| Best epoch: "
            f"{result['best_epoch']:2d} "
            f"| Val Acc: "
            f"{result['best_val_accuracy']:.4f} "
            f"| Test Acc: "
            f"{result['test_accuracy']:.4f} "
            f"| Test F1: "
            f"{result['test_macro_f1']:.4f}"
        )

    print(
        "\nMetrics saved to:",
        csv_path
    )