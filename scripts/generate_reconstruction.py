import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from model import VAE
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--index', type=int, required=True)
args = parser.parse_args()

dataset = datasets.MNIST('./data', train=False, transform=transforms.ToTensor())

img, _ = dataset[args.index]

model = VAE()
model.load_state_dict(torch.load("models/vae.pt"))
model.eval()

with torch.no_grad():
    recon, _, _ = model(img.unsqueeze(0))

# Save images
plt.imsave(f"results/original_{args.index}.png", img.squeeze(), cmap='gray')
plt.imsave(f"results/reconstructed_{args.index}.png", recon.squeeze(), cmap='gray')

heatmap = abs(img - recon.squeeze())
plt.imsave(f"results/heatmap_{args.index}.png", heatmap, cmap='hot')