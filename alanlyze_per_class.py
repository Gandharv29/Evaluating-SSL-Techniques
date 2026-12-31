
import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from models.cnn import CIFAR10Classifier


ROOT = "./data"
CHECKPOINT_DIR = "results/checkpoints"
OUTPUT_DIR = "results/class_analysis"

BATCH_SIZE = 128
NUM_WORKERS = 0

SUBSETS = ["1pct", "5pct", "10pct", "25pct"]

METHODS = {
    "baseline": "baseline",
    "rotation_ssl": "rotation_finetuned",
    "reconstruction_ssl": "reconstruction_finetuned",
    "contrastive_ssl": "contrastive_finetuned"
}

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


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

print("=" * 70)
print("CIFAR-10 PER-CLASS PERFORMANCE ANALYSIS")
print("=" * 70)

print("Device:", DEVICE)
print("Test images:", len(test_dataset))
print("Classes:", CLASS_NAMES)


def evaluate_model(model):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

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

    return all_labels, all_predictions


per_class_results = []
overall_results = []

for method_name, checkpoint_prefix in METHODS.items():

    print("\n" + "=" * 70)
    print("METHOD:", method_name)
    print("=" * 70)

    for subset in SUBSETS:

        checkpoint_name = (
            f"{checkpoint_prefix}_{subset}.pt"
        )

        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            checkpoint_name
        )

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        print(f"\nEvaluating {method_name} - {subset}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        if "model_state_dict" not in checkpoint:
            raise ValueError(
                f"Unexpected checkpoint format: {checkpoint_path}"
            )

        model = CIFAR10Classifier()

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(DEVICE)

        y_true, y_pred = evaluate_model(model)


        accuracy = accuracy_score(y_true, y_pred)

        macro_precision = precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        macro_recall = recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        overall_results.append({
            "method": method_name,
            "label_fraction": subset,
            "test_accuracy": accuracy,
            "test_macro_precision": macro_precision,
            "test_macro_recall": macro_recall,
            "test_macro_f1": macro_f1
        })


        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=list(range(10)),
                average=None,
                zero_division=0
            )
        )

        for i, class_name in enumerate(CLASS_NAMES):

            per_class_results.append({
                "method": method_name,
                "label_fraction": subset,
                "class": class_name,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": support[i]
            })


        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(10))
        )

        plt.figure(figsize=(10, 8))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES
        )

        plt.title(
            f"Confusion Matrix: {method_name} - {subset}"
        )

        plt.xlabel("Predicted Class")
        plt.ylabel("Actual Class")

        plt.tight_layout()

        image_name = (
            f"{method_name}_{subset}_confusion_matrix.png"
        )

        plt.savefig(
            os.path.join(OUTPUT_DIR, image_name),
            dpi=200
        )

        plt.close()


        cm_df = pd.DataFrame(
            cm,
            index=CLASS_NAMES,
            columns=CLASS_NAMES
        )

        cm_df.index.name = "Actual"

        cm_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"{method_name}_{subset}_confusion_matrix.csv"
            )
        )

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Macro F1: {macro_f1:.4f}"
        )

        del model
        del checkpoint


per_class_df = pd.DataFrame(per_class_results)

per_class_path = os.path.join(
    OUTPUT_DIR,
    "per_class_metrics.csv"
)

per_class_df.to_csv(
    per_class_path,
    index=False
)


overall_df = pd.DataFrame(overall_results)

overall_path = os.path.join(
    OUTPUT_DIR,
    "overall_metrics.csv"
)

overall_df.to_csv(
    overall_path,
    index=False
)


f1_comparison = per_class_df.pivot(
    index=["label_fraction", "class"],
    columns="method",
    values="f1"
).reset_index()

f1_comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "classwise_f1_comparison.csv"
    ),
    index=False
)


print("\n" + "=" * 70)
print("PER-CLASS ANALYSIS COMPLETE")
print("=" * 70)

print("\nOverall test metrics:")

print(
    overall_df[
        [
            "method",
            "label_fraction",
            "test_accuracy",
            "test_macro_f1"
        ]
    ].to_string(index=False)
)

print("\nFiles saved in:", OUTPUT_DIR)

print("Confusion matrices generated:", len(METHODS) * len(SUBSETS))
print("Per-class metric rows:", len(per_class_df))
