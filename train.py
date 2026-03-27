import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import pandas as pd

from model import VAE
import torch.nn.functional as F
def loss_function(recon_x, x, mu, logvar, beta):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return BCE + beta * KLD, BCE, KLD
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = datasets.MNIST('./data', train=True, download=True,
                         transform=transforms.ToTensor())

loader = DataLoader(dataset, batch_size=128, shuffle=True)

model = VAE(latent_dim=10).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 10
anneal_epochs = 10

log_data = []

for epoch in range(epochs):
    model.train()
    total_bce = 0
    total_kld = 0

    beta = min(1.0, epoch / anneal_epochs)

    for x, _ in loader:
        x = x.to(device)

        optimizer.zero_grad()
        recon, mu, logvar = model(x)

        loss, bce, kld = loss_function(recon, x, mu, logvar, beta)

        loss.backward()
        optimizer.step()

        total_bce += bce.item()
        total_kld += kld.item()

    log_data.append([epoch, total_bce, total_kld])



# Save logs
df = pd.DataFrame(log_data, columns=["epoch", "reconstruction_loss", "kl_divergence"])
df.to_csv("results/training_log.csv", index=False)

# Save model
torch.save(model.state_dict(), "models/vae.pt")