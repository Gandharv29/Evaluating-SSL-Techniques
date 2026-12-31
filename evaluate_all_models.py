
import os
import csv
import torch
import pandas as pd

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from models.cnn import CIFAR10Classifier


ROOT = "./data"
CHECKPOINT_DIR = "results/checkpoints"
RESULTS_DIR = "results"

BATCH_SIZE = 128
NUM_WORKERS = 0

SUBSETS = ["1pct", "5pct", "10pct", "25pct"]

METHODS = {
    "rotation_ssl": "rotation",
    "reconstruction_ssl": "reconstruction",
    "contrastive_ssl": "contrastive"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(RESULTS_DIR, exist_ok=True)


test_transform = transforms.Compose([
    transforms.ToTensor()
])

test_dataset = datasets.CIFAR10(
    root=ROOT,
    train=False,
    download=True,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("=" * 65)
print("FINAL CIFAR-10 TEST EVALUATION")
print("=" * 65)

print("Device:", DEVICE)
print("Test images:", len(test_dataset))


def evaluate_model(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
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

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "test_accuracy": accuracy,
        "test_macro_precision": precision,
        "test_macro_recall": recall,
        "test_macro_f1": macro_f1
    }


results = []

for method_name, checkpoint_prefix in METHODS.items():

    print("\n" + "=" * 65)
    print("METHOD:", method_name)
    print("=" * 65)

    for subset in SUBSETS:

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            f"{checkpoint_prefix}_finetuned_{subset}.pt"
        )

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        print(f"\nEvaluating {subset}...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        model = CIFAR10Classifier()

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(DEVICE)

        metrics = evaluate_model(
            model,
            test_loader
        )

        result = {
            "method": method_name,
            "label_fraction": subset,
            "best_epoch": checkpoint["epoch"],
            "best_val_accuracy": checkpoint["val_accuracy"],
            "best_val_precision": checkpoint["val_precision"],
            "best_val_recall": checkpoint["val_recall"],
            "best_val_macro_f1": checkpoint["val_f1"],
            **metrics
        }

        results.append(result)

        print(
            f"Test Accuracy: {metrics['test_accuracy']:.4f}"
        )

        print(
            f"Test Macro F1: {metrics['test_macro_f1']:.4f}"
        )

        del model
        del checkpoint


baseline_path = os.path.join(
    RESULTS_DIR,
    "baseline_metrics.csv"
)

if not os.path.exists(baseline_path):
    raise FileNotFoundError(
        "Baseline metrics CSV not found."
    )

baseline_df = pd.read_csv(baseline_path)

required_columns = {
    "method",
    "label_fraction",
    "best_epoch",
    "best_val_accuracy",
    "test_accuracy",
    "test_macro_f1"
}

missing_columns = required_columns - set(baseline_df.columns)

if missing_columns:
    raise ValueError(
        f"Missing baseline columns: {missing_columns}"
    )

baseline_df = baseline_df[
    baseline_df["method"] == "baseline"
].copy()

if set(baseline_df["label_fraction"]) != set(SUBSETS):
    raise ValueError(
        "Baseline CSV must contain exactly the four label fractions."
    )

baseline_df["test_macro_precision"] = float("nan")
baseline_df["test_macro_recall"] = float("nan")
baseline_df["best_val_precision"] = float("nan")
baseline_df["best_val_recall"] = float("nan")
baseline_df["best_val_macro_f1"] = float("nan")


ssl_df = pd.DataFrame(results)

final_df = pd.concat(
    [baseline_df, ssl_df],
    ignore_index=True
)

final_df = final_df.sort_values(
    by=["label_fraction", "method"],
    key=lambda col: col.map({
        "1pct": 1,
        "5pct": 5,
        "10pct": 10,
        "25pct": 25
    }) if col.name == "label_fraction" else col
)

output_path = os.path.join(
    RESULTS_DIR,
    "final_test_results.csv"
)

final_df.to_csv(
    output_path,
    index=False
)


print("\n" + "=" * 65)
print("FINAL EVALUATION COMPLETE")
print("=" * 65)

print(
    final_df[
        [
            "method",
            "label_fraction",
            "test_accuracy",
            "test_macro_f1"
        ]
    ].to_string(index=False)
)

print("\nSaved results to:", output_path)

print("\nTotal models in final comparison:", len(final_df))
