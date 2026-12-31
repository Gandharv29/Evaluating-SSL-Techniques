
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import Dataset


class ContrastiveTransform:
    """Creates two independently augmented views of one image."""

    def __init__(self):
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(
                size=32,
                scale=(0.2, 1.0)
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(
                    brightness=0.4,
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.1
                )
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor()
        ])

    def __call__(self, image):
        view1 = self.transform(image)
        view2 = self.transform(image)
        return view1, view2


class FixedContrastiveTransform:
    """Creates two deterministic views for validation."""

    def __init__(self):
        self.to_tensor = transforms.ToTensor()

    def __call__(self, image):
        view1 = self.to_tensor(image)
        flipped_image = transforms.functional.hflip(image)
        view2 = self.to_tensor(flipped_image)

        return view1, view2


class CIFAR10ContrastiveDataset(Dataset):

    def __init__(
        self,
        root="./data",
        train=True,
        download=True,
        transform=None
    ):
        if transform is None:
            transform = ContrastiveTransform()

        self.dataset = CIFAR10(
            root=root,
            train=train,
            download=download,
            transform=transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        (view1, view2), _ = self.dataset[index]

        return view1, view2
