import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils.rotation_dataset import RotationDataset


transform = transforms.ToTensor()

base_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

rotation_dataset = RotationDataset(base_dataset)

loader = DataLoader(
    rotation_dataset,
    batch_size=8,
    shuffle=True
)

images, rotation_labels = next(iter(loader))

print("Image batch shape:", images.shape)
print("Rotation labels:", rotation_labels)

print("Unique labels in batch:", torch.unique(rotation_labels))