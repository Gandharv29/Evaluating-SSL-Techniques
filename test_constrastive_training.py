
import torch

from torch.utils.data import DataLoader
from models.contrastive_model import SimCLRModel
from utils.contrastive_dataset import CIFAR10ContrastiveDataset
from utils.contrastive_loss import NTXentLoss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = CIFAR10ContrastiveDataset(
    root="./data",
    train=True,
    download=True
)

loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

model = SimCLRModel().to(device)
criterion = NTXentLoss(temperature=0.5)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

view1, view2 = next(iter(loader))

view1 = view1.to(device)
view2 = view2.to(device)

images = torch.cat([view1, view2], dim=0)

_, projections = model(images)

z1, z2 = projections.chunk(2, dim=0)

loss = criterion(z1, z2)

optimizer.zero_grad()
loss.backward()
optimizer.step()

print("Device:", device)
print("Input batch:", images.shape)
print("Projection batch:", projections.shape)
print("Contrastive loss:", loss.item())
print("Backward pass: successful")
print("Optimizer update: successful")
