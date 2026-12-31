import os
import csv
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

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

ROTATION_ENCODER_PATH = os.path.join(
    CHECKPOINT_DIR,
    "rotation_encoder.pt"
)

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Using device:", device)


train_transform = transforms.Compose([
    transforms.RandomCrop(
        32,
        padding=4
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.ToTensor()
])


# Both datasets refer to the same CIFAR-10 training images.
# train_dataset -> augmentation enabled
# val_dataset   -> no random augmentation

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=train_transform
)

val_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=val_transform
)


def evaluate_validation(model, loader):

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

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        accuracy,
        precision,
        recall,
        f1
    )


def finetune_one_subset(subset_name):

    print("\n" + "=" * 65)
    print(
        f"Rotation SSL fine-tuning: {subset_name}"
    )
    print("=" * 65)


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


    print(
        f"Training images: {len(train_subset)}"
    )

    print(
        f"Validation images: {len(val_subset)}"
    )


    model = CIFAR10Classifier().to(
        device
    )


    encoder_state_dict = torch.load(
        ROTATION_ENCODER_PATH,
        map_location=device
    )

    model.encoder.load_state_dict(
        encoder_state_dict
    )

    print(
        "Loaded rotation-pretrained encoder."
    )


    # Encoder is NOT frozen.
    # This is full supervised fine-tuning.

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )


    best_val_accuracy = -1.0
    best_val_precision = 0.0
    best_val_recall = 0.0
    best_val_f1 = 0.0
    best_epoch = -1

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"rotation_finetuned_{subset_name}.pt"
    )


    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0


        for images, labels in train_loader:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

            optimizer.zero_grad()

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
            )


        average_loss = (
            running_loss
            / len(train_loader)
        )


        (
            val_accuracy,
            val_precision,
            val_recall,
            val_f1
        ) = evaluate_validation(
            model,
            val_loader
        )


        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Train Loss: {average_loss:.4f} "
            f"| Val Acc: {val_accuracy:.4f} "
            f"| Val F1: {val_f1:.4f}"
        )


        if val_accuracy > best_val_accuracy:

            best_val_accuracy = (
                val_accuracy
            )

            best_val_precision = (
                val_precision
            )

            best_val_recall = (
                val_recall
            )

            best_val_f1 = (
                val_f1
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

                    "val_precision":
                        best_val_precision,

                    "val_recall":
                        best_val_recall,

                    "val_f1":
                        best_val_f1,

                    "subset":
                        subset_name,

                    "pretraining":
                        "rotation"
                },
                checkpoint_path
            )

            print(
                "  -> Saved new best checkpoint"
            )


    print("\nBest checkpoint:")
    print(
        f"Epoch: {best_epoch}"
    )

    print(
        f"Validation accuracy: "
        f"{best_val_accuracy:.4f}"
    )

    print(
        f"Validation precision: "
        f"{best_val_precision:.4f}"
    )

    print(
        f"Validation recall: "
        f"{best_val_recall:.4f}"
    )

    print(
        f"Validation F1: "
        f"{best_val_f1:.4f}"
    )

    print(
        f"Saved to: {checkpoint_path}"
    )


    return {
        "method":
            "rotation_ssl",

        "label_fraction":
            subset_name,

        "best_epoch":
            best_epoch,

        "best_val_accuracy":
            best_val_accuracy,

        "best_val_precision":
            best_val_precision,

        "best_val_recall":
            best_val_recall,

        "best_val_macro_f1":
            best_val_f1
    }


if __name__ == "__main__":

    results = []


    for subset_name in SUBSETS:

        result = finetune_one_subset(
            subset_name
        )

        results.append(
            result
        )


    csv_path = os.path.join(
        RESULTS_DIR,
        "rotation_finetune_validation_metrics.csv"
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
            "best_val_precision",
            "best_val_recall",
            "best_val_macro_f1"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            results
        )


    print("\n" + "=" * 80)
    print(
        "ROTATION SSL FINE-TUNING COMPLETE"
    )
    print("=" * 80)


    for result in results:

        print(
            f"{result['label_fraction']:6s} "
            f"| Epoch: {result['best_epoch']:2d} "
            f"| Val Acc: "
            f"{result['best_val_accuracy']:.4f} "
            f"| Precision: "
            f"{result['best_val_precision']:.4f} "
            f"| Recall: "
            f"{result['best_val_recall']:.4f} "
            f"| F1: "
            f"{result['best_val_macro_f1']:.4f}"
        )


    print(
        "\nValidation metrics saved to:",
        csv_path
    )

    print(
        "\nNo CIFAR-10 test images were used "
        "during this script."
    )