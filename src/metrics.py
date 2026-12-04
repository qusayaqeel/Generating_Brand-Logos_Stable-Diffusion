"""
Unified evaluation metrics (FID, Inception Score, KID) for fair comparison
across all three generative models (Student B, C, D).
"""

import json
from pathlib import Path
from typing import Dict, Optional

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance

from src.config import RESULTS_DIR


def to_uint8_images(tensor: torch.Tensor, value_range: str = "neg1_1") -> torch.Tensor:
    """
    Convert float image batch (N, C, H, W) to uint8 [0, 255] required by torchmetrics.
    value_range:
      - "neg1_1": input in [-1, 1] (e.g., GAN Tanh output)
      - "0_1"   : input in [0, 1]  (e.g., VAE / Diffusion / PIL ToTensor)
    """
    x = tensor.detach().float()
    if value_range == "neg1_1":
        x = (x + 1.0) / 2.0
    x = x.clamp(0.0, 1.0)
    return (x * 255.0).round().to(torch.uint8)


@torch.no_grad()
def evaluate_generative_model(
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    model_name: str,
    real_range: str = "neg1_1",
    fake_range: str = "neg1_1",
    batch_size: int = 64,
    device: Optional[str] = None,
    save_json: bool = True,
) -> Dict[str, float]:
    """
    Compute FID, Inception Score (IS), and KID between real test logos and generated logos.
    Both real_images and fake_images should be (N, 3, H, W) tensors.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    real_u8 = to_uint8_images(real_images, real_range)
    fake_u8 = to_uint8_images(fake_images, fake_range)

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    isc = InceptionScore(normalize=False).to(device)
    subset_size = min(100, len(real_u8) // 2, len(fake_u8) // 2)
    kid = KernelInceptionDistance(subset_size=max(subset_size, 10), normalize=False).to(device)

    for i in range(0, len(real_u8), batch_size):
        batch = real_u8[i : i + batch_size].to(device)
        fid.update(batch, real=True)
        kid.update(batch, real=True)

    for i in range(0, len(fake_u8), batch_size):
        batch = fake_u8[i : i + batch_size].to(device)
        fid.update(batch, real=False)
        kid.update(batch, real=False)
        isc.update(batch)

    fid_val = float(fid.compute().item())
    is_mean, is_std = isc.compute()
    kid_mean, kid_std = kid.compute()

    results = {
        "model_name": model_name,
        "num_real": int(len(real_u8)),
        "num_fake": int(len(fake_u8)),
        "FID": round(fid_val, 4),
        "IS_mean": round(float(is_mean.item()), 4),
        "IS_std": round(float(is_std.item()), 4),
        "KID_mean": round(float(kid_mean.item()), 6),
        "KID_std": round(float(kid_std.item()), 6),
    }

    print(f"\n=== Evaluation Results: {model_name} ===")
    for k, v in results.items():
        print(f"  {k:12s}: {v}")

    if save_json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / f"metrics_{model_name.lower().replace(' ', '_')}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[Saved] {out_path}")

    return results
