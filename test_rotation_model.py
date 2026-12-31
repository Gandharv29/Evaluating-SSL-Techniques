import torch
from models.rotation_model import RotationModel


model = RotationModel()

# Fake batch of 8 CIFAR-10 images
images = torch.randn(8, 3, 32, 32)

outputs = model(images)

print("Output shape:", outputs.shape)
print("Sample output:", outputs[0])