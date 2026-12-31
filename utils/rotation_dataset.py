import random
import torch
from torch.utils.data import Dataset


class RotationDataset(Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        image, _ = self.base_dataset[index]

        # Choose one of 4 rotations:
        # 0 -> 0 degrees
        # 1 -> 90 degrees
        # 2 -> 180 degrees
        # 3 -> 270 degrees
        rotation_label = random.randint(0, 3)

        rotated_image = torch.rot90(
            image,
            k=rotation_label,
            dims=[1, 2]
        )

        return rotated_image, rotation_label