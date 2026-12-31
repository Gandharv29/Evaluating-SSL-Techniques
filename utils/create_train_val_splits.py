import os
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SUBSET_DIR = os.path.join(PROJECT_ROOT, "subsets")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "splits")

os.makedirs(SPLIT_DIR, exist_ok=True)


def main():
    dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=transforms.ToTensor()
    )

    targets = np.array(dataset.targets)

    subset_names = [
        "1pct",
        "5pct",
        "10pct",
        "25pct"
    ]

    for subset_name in subset_names:

        subset_indices = np.load(
            os.path.join(
                SUBSET_DIR,
                f"{subset_name}.npy"
            )
        )

        subset_labels = targets[subset_indices]

        train_indices, val_indices = train_test_split(
            subset_indices,
            test_size=0.10,
            random_state=42,
            stratify=subset_labels
        )

        np.save(
            os.path.join(
                SPLIT_DIR,
                f"{subset_name}_train.npy"
            ),
            train_indices
        )

        np.save(
            os.path.join(
                SPLIT_DIR,
                f"{subset_name}_val.npy"
            ),
            val_indices
        )

        print(f"\n{subset_name}")
        print("Train:", len(train_indices))
        print("Validation:", len(val_indices))


if __name__ == "__main__":
    main()