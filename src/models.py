"""
Shared neural network architectures across notebooks and the Gradio GUI (app.py).
Matches the exact layer names saved in checkpoints:
  - checkpoints/cgan_latest.pt      (ConditionalGenerator, ConditionalDiscriminator)
  - checkpoints/bigan_training.pt   (BiGANGenerator)
  - checkpoints/rl_latent_policy.pt (LatentRLPolicy)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalGenerator(nn.Module):
    def __init__(self, latent_dim: int = 128, num_classes: int = 7, embed_dim: int = 64, base_ch: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        in_dim = latent_dim + embed_dim

        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_dim, base_ch * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(base_ch * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(True),
            nn.ConvTranspose2d(base_ch, 3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(labels)
        x = torch.cat([z, c], dim=1).unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 7, image_size: int = 64, base_ch: int = 64) -> None:
        super().__init__()
        self.image_size = image_size
        self.label_emb = nn.Embedding(num_classes, image_size * image_size)
        sn = nn.utils.spectral_norm

        self.conv_early = nn.Sequential(
            sn(nn.Conv2d(4, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            sn(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.gradcam_layer = nn.Sequential(
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
        )
        self.conv_head = nn.Sequential(
            sn(nn.Conv2d(base_ch * 4, base_ch * 8, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=False),
            sn(nn.Conv2d(base_ch * 8, 1, kernel_size=4, stride=1, padding=0)),
        )

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cond_map = self.label_emb(labels).view(-1, 1, self.image_size, self.image_size)
        x = torch.cat([images, cond_map], dim=1)
        x = self.conv_early(x)
        x = self.gradcam_layer(x)
        logits = self.conv_head(x)
        return logits.view(-1)


class BiGANGenerator(nn.Module):
    """Matches Student C's BiGAN Generator saved in bigan_training.pt."""

    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.reshape(-1, self.latent_dim, 1, 1))


class LatentRLPolicy(nn.Module):
    """
    Gaussian RL Policy pi_theta(delta_z | z0, y) for Phase 3 RL-Guided Logo Optimization.
    Takes an initial latent vector z0 and target brand category y, and outputs a
    learned Gaussian distribution over residual refinements delta_z.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        num_classes: int = 7,
        embed_dim: int = 32,
        hidden_dim: int = 256,
        step_scale: float = 0.6,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.step_scale = step_scale
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        self.backbone = nn.Sequential(
            nn.Linear(latent_dim + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(True),
        )
        self.mean_head = nn.Linear(hidden_dim, latent_dim)
        # Initialize near zero so RL starts cleanly from the pretrained Generator manifold
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        self.log_std = nn.Parameter(torch.full((latent_dim,), -1.2))

    def get_distribution(self, z0: torch.Tensor, labels: torch.Tensor) -> torch.distributions.Normal:
        h = self.backbone(torch.cat([z0, self.label_emb(labels)], dim=1))
        mean = torch.tanh(self.mean_head(h)) * self.step_scale
        std = torch.exp(self.log_std.clamp(-3.0, 0.0)).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def apply_action(self, z0: torch.Tensor, delta_z: torch.Tensor) -> torch.Tensor:
        """Apply residual latent refinement while keeping z on the Gaussian hypersphere."""
        z_new = z0 + delta_z
        target_norm = (self.latent_dim ** 0.5)
        return F.normalize(z_new, dim=-1) * target_norm

    @torch.no_grad()
    def refine_deterministic(self, z0: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = self.get_distribution(z0, labels)
        return self.apply_action(z0, dist.mean)
