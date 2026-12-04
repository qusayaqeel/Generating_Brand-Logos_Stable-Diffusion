"""
Unified dataset loading and Google Drive sync utilities for all team members.
"""

import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    GDRIVE_PROCESSED_ZIP_ID,
    PROCESSED_DATA_DIR,
    PROCESSED_ZIP_PATH,
    SPLITS_DIR,
    ensure_directories,
)


def ensure_data_ready(
    zip_path: Optional[Path] = None,
    extract_dir: Optional[Path] = None,
    gdrive_file_id: Optional[str] = None,
) -> Path:
    """
    Ensure processed logo images exist locally (fast SSD on Colab).
    Checks in order:
      1. Already extracted in extract_dir
      2. Available as a zip on Google Drive (zip_path)
      3. Downloadable via gdown using gdrive_file_id
    """
    ensure_directories()
    zip_path = Path(zip_path) if zip_path else PROCESSED_ZIP_PATH
    extract_dir = Path(extract_dir) if extract_dir else PROCESSED_DATA_DIR
    gdrive_file_id = gdrive_file_id or GDRIVE_PROCESSED_ZIP_ID

    existing_images = list(extract_dir.glob("*.png")) + list(extract_dir.glob("*.jpg"))
    if len(existing_images) > 100:
        print(f"[OK] Found {len(existing_images)} processed images in {extract_dir}")
        return extract_dir

    if not zip_path.exists() and gdrive_file_id:
        import gdown

        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading processed_logos.zip via gdown (ID={gdrive_file_id})...")
        gdown.download(id=gdrive_file_id, output=str(zip_path), quiet=False)

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Processed dataset zip not found at {zip_path}.\n"
            "Run notebooks/01_data_preparation.ipynb first, or mount Google Drive / set GDRIVE_PROCESSED_ZIP_ID."
        )

    print(f"Extracting {zip_path} -> {extract_dir} ...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    extracted = list(extract_dir.glob("*.png")) + list(extract_dir.glob("*.jpg"))
    print(f"[OK] Extracted {len(extracted)} images to {extract_dir}")
    return extract_dir


def get_transforms(
    image_size: int = 64,
    normalize_range: Tuple[float, float] = (-1.0, 1.0),
    augment: bool = False,
) -> transforms.Compose:
    """
    Build standard image transforms.
    - For GANs (cGAN, BiGAN): normalize_range=(-1.0, 1.0) matches Tanh output.
    - For VAEs or metrics: normalize_range=(0.0, 1.0) matches Sigmoid output.
    """
    ops = [transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)]
    if augment:
        # Careful: avoid heavy flips/rotations that distort letter-based logos
        ops.append(transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05))
    ops.append(transforms.ToTensor())

    if normalize_range == (-1.0, 1.0):
        ops.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))
    elif normalize_range != (0.0, 1.0):
        raise ValueError(f"Unsupported normalize_range: {normalize_range}. Use (-1.0, 1.0) or (0.0, 1.0).")

    return transforms.Compose(ops)


class LogoDataset(Dataset):
    """
    Unified PyTorch Dataset reading split CSVs produced by Student A.
    Expected CSV columns: filename, label_id, category, text
    """

    def __init__(
        self,
        split: str = "train",
        image_size: int = 64,
        normalize_range: Tuple[float, float] = (-1.0, 1.0),
        augment: bool = False,
        return_text: bool = False,
        splits_dir: Optional[Path] = None,
        images_dir: Optional[Path] = None,
    ) -> None:
        self.splits_dir = Path(splits_dir) if splits_dir else SPLITS_DIR
        self.images_dir = Path(images_dir) if images_dir else PROCESSED_DATA_DIR
        self.return_text = return_text

        csv_path = self.splits_dir / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {csv_path}")

        self.df = pd.read_csv(csv_path)
        self.transform = get_transforms(
            image_size=image_size,
            normalize_range=normalize_range,
            augment=(augment and split == "train"),
        )
        self.num_classes = int(self.df["label_id"].nunique())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.images_dir / row["filename"]
        img = Image.open(img_path).convert("RGB")
        tensor = self.transform(img)
        label = torch.tensor(int(row["label_id"]), dtype=torch.long)

        if self.return_text:
            return tensor, label, str(row["text"])
        return tensor, label


def get_dataloaders(
    image_size: int = 64,
    batch_size: int = 64,
    normalize_range: Tuple[float, float] = (-1.0, 1.0),
    augment_train: bool = False,
    return_text: bool = False,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    """Return train, val, and test DataLoaders with consistent configuration."""
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        ds = LogoDataset(
            split=split,
            image_size=image_size,
            normalize_range=normalize_range,
            augment=augment_train,
            return_text=return_text,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=(split == "train"),
        )
    return loaders
