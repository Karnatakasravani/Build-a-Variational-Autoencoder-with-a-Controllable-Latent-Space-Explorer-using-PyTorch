import streamlit as st
import torch
from model import VAE

model = VAE(latent_dim=10)
model.load_state_dict(torch.load("models/vae.pt"))
model.eval()

st.title("VAE Latent Space Explorer")

# Sliders
z = []
for i in range(10):
    val = st.slider(f"z{i}", -3.0, 3.0, 0.0)
    z.append(val)

z = torch.tensor(z).float().unsqueeze(0)

with torch.no_grad():
    img = model.decoder(z).squeeze().numpy()

st.image(img, caption="Generated Image")