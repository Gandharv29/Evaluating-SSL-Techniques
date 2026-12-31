import torch

from models.autoencoder import ConvAutoencoder


model = ConvAutoencoder()

# Fake batch of 8 CIFAR-10 images
images = torch.randn(8, 3, 32, 32)

reconstructed = model(images)

print("Input shape:", images.shape)
print("Reconstructed shape:", reconstructed.shape)