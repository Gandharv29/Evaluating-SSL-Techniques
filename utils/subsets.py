import os
import numpy as np
from torchvision import datasets, transforms


def create_nested_stratified_subsets(targets, fractions, seed=42):
    """
    Creates nested, class-balanced subsets.

    Example:
    1% subset is fully contained in 5%
    5% subset is fully contained in 10%
    10% subset is fully contained in 25%
    """

    rng = np.random.default_rng(seed)

    targets = np.array(targets)
    classes = np.unique(targets)

    # Store shuffled indices separately for every class
    class_indices = {}

    for class_id in classes:
        indices = np.where(targets == class_id)[0]

        # Shuffle once only
        rng.shuffle(indices)

        class_indices[class_id] = indices

    subsets = {}

    for name, fraction in fractions.items():

        selected_indices = []

        for class_id in classes:
            indices = class_indices[class_id]

            n_samples = int(len(indices) * fraction)

            # Always take from the START of the same shuffled list.
            # This guarantees nesting.
            selected_indices.extend(indices[:n_samples])

        selected_indices = np.array(selected_indices)

        # Shuffle final subset so classes are mixed
        rng.shuffle(selected_indices)

        subsets[name] = selected_indices

    return subsets


def main():

    transform = transforms.ToTensor()

    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=False,
        transform=transform
    )

    save_dir = "./subsets"
    os.makedirs(save_dir, exist_ok=True)

    fractions = {
        "1pct": 0.01,
        "5pct": 0.05,
        "10pct": 0.10,
        "25pct": 0.25
    }

    subsets = create_nested_stratified_subsets(
        train_dataset.targets,
        fractions,
        seed=42
    )

    targets = np.array(train_dataset.targets)

    for name, indices in subsets.items():

        save_path = os.path.join(
            save_dir,
            f"{name}.npy"
        )

        np.save(save_path, indices)

        selected_targets = targets[indices]

        unique, counts = np.unique(
            selected_targets,
            return_counts=True
        )

        print(f"\n{name}")
        print(f"Total samples: {len(indices)}")
        print("Samples per class:")

        for class_id, count in zip(unique, counts):
            print(
                f"  {class_id} "
                f"({train_dataset.classes[class_id]}): "
                f"{count}"
            )

        print(f"Saved to: {save_path}")

    # Verify nesting
    print("\nChecking nested subsets...")

    subset_1 = set(subsets["1pct"])
    subset_5 = set(subsets["5pct"])
    subset_10 = set(subsets["10pct"])
    subset_25 = set(subsets["25pct"])

    print("1% inside 5%  :", subset_1.issubset(subset_5))
    print("5% inside 10% :", subset_5.issubset(subset_10))
    print("10% inside 25%:", subset_10.issubset(subset_25))


if __name__ == "__main__":
    main()