"""Small baseline models for the remaining Phase 3 logo experiments."""

import torch
from torch import nn
from torch.nn import functional as F


def foreground(images):
    """RGB images in [0, 1] -> binary 1-channel foreground."""
    return (images.mean(dim=1, keepdim=True) < 0.5).float()


def logos64(binary):
    """Binary foreground -> 64x64 RGB logos in [0, 1]."""
    white_background = 1.0 - binary
    return F.interpolate(white_background.repeat(1, 3, 1, 1), size=64, mode="nearest")


class MaskedConv2d(nn.Conv2d):
    """A sees earlier pixels; B also sees the current hidden feature."""

    def __init__(self, mask_type, in_channels, out_channels, kernel_size, padding):
        super().__init__(in_channels, out_channels, kernel_size, padding=padding)
        mask = torch.ones_like(self.weight)
        center = kernel_size // 2
        mask[:, :, center + 1 :, :] = 0
        mask[:, :, center, center + (mask_type == "B") :] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class PixelCNN(nn.Module):
    """Small masked-convolution autoregressive model for 16x16 binary logos."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            MaskedConv2d("A", 1, 64, 5, 2), nn.ReLU(),
            MaskedConv2d("B", 64, 64, 5, 2), nn.ReLU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def sample(self, count, device):
        x = torch.zeros(count, 1, 16, 16, device=device)
        for row in range(16):
            for col in range(16):
                probability = torch.sigmoid(self(x)[:, :, row, col])
                x[:, :, row, col] = torch.bernoulli(probability)
        return x


class NADE(nn.Module):
    """Neural autoregressive distribution estimator for 16x16 binary logos."""

    def __init__(self, pixels=256, hidden=128):
        super().__init__()
        self.pixels = pixels
        self.W = nn.Parameter(torch.randn(pixels, hidden) * 0.01)
        self.V = nn.Parameter(torch.randn(pixels, hidden) * 0.01)
        self.b = nn.Parameter(torch.zeros(pixels))
        self.c = nn.Parameter(torch.zeros(hidden))

    def forward(self, x):
        x = x.reshape(-1, self.pixels)
        previous = x.unsqueeze(-1) * self.W
        hidden = torch.sigmoid(self.c + torch.cumsum(previous, dim=1) - previous)
        return (hidden * self.V).sum(dim=-1) + self.b

    @torch.no_grad()
    def sample(self, count, device):
        x = torch.zeros(count, self.pixels, device=device)
        hidden_input = self.c.unsqueeze(0).expand(count, -1).clone()
        for pixel in range(self.pixels):
            probability = torch.sigmoid(
                (torch.sigmoid(hidden_input) * self.V[pixel]).sum(dim=1) + self.b[pixel]
            )
            x[:, pixel] = torch.bernoulli(probability)
            hidden_input += x[:, pixel : pixel + 1] * self.W[pixel]
        return x.view(count, 1, 16, 16)


class ConvVAE(nn.Module):
    """Convolutional VAE for 64x64 RGB logos."""

    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
        )
        self.mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.logvar = nn.Linear(256 * 4 * 4, latent_dim)
        self.from_z = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh(),
        )

    def encode(self, x):
        features = self.encoder(x)
        return self.mu(features), self.logvar(features)

    def decode(self, z):
        features = self.from_z(z).view(-1, 256, 4, 4)
        return self.decoder(features)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


class DCGANDiscriminator(nn.Module):
    """Standard image-only discriminator for an unconditional DCGAN."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, 1, 0),
        )

    def forward(self, x):
        return self.net(x).flatten()
