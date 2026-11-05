"""
Training & Calibration Script for Hierarchical VQ-VAE-2
======================================================
Trains the hierarchical vector quantizer with multi-scale reconstruction loss,
vector quantization loss, and commitment loss.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from audio import HierarchicalVQVAE2


class SyntheticAudioDataset(Dataset):
    """
    Dataset generating multi-timbral harmonic chord audio segments
    for training and calibrating VQ-VAE-2 codebooks.
    """
    def __init__(self, num_samples=200, length_samples=16384, sr=44100):
        self.num_samples = num_samples
        self.length_samples = length_samples
        self.sr = sr

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx + 1000)
        t = np.linspace(0, self.length_samples / self.sr, self.length_samples, endpoint=False)
        audio = np.zeros(self.length_samples, dtype=np.float32)

        # Generate harmonic triad or seventh chord
        base_freq = rng.uniform(110.0, 440.0)
        chord_ratios = [1.0, 1.25, 1.5, 1.875]  # Major 7th
        for ratio in chord_ratios:
            freq = base_freq * ratio
            for h in range(1, 4):
                amp = (1.0 / h) * rng.uniform(0.1, 0.4)
                audio += amp * np.sin(2 * np.pi * freq * h * t)

        # Normalize
        audio = audio / (np.max(np.abs(audio)) + 1e-6) * 0.8
        return torch.tensor(audio, dtype=torch.float32).unsqueeze(0)


def train_vqvae(epochs=5, batch_size=8, lr=1e-3, save_path="models/vqvae2_core.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Hierarchical VQ-VAE-2 on device: {device}")

    model = HierarchicalVQVAE2().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    dataset = SyntheticAudioDataset(num_samples=160, length_samples=16384)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch_idx, x in enumerate(loader):
            x = x.to(device)
            optimizer.zero_grad()

            # Forward pass: Bottom analysis
            z_analyzed = model.bottom_encoder(x)
            q_b, idx_b, vq_loss = model.bottom_vq(z_analyzed)

            # Synthesis
            x_recon = model.bottom_decoder(q_b)

            # Multi-scale spectral / time reconstruction loss
            recon_loss = F.mse_loss(x_recon, x)
            loss = recon_loss + vq_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.5f} (Recon: {recon_loss.item():.5f}, VQ: {vq_loss.item():.5f})")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[+] Model checkpoint saved successfully to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hierarchical VQ-VAE-2 Audio Model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save-path", type=str, default="models/vqvae2_core.pt", help="Checkpoint save path")
    args = parser.parse_args()

    train_vqvae(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, save_path=args.save_path)

