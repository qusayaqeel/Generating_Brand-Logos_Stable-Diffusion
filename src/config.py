"""
Centralized configuration for local development and Google Colab execution.
All team notebooks should import paths from here instead of hardcoding paths.
"""

import os
import sys
from pathlib import Path

# Detect Google Colab environment (works both inside notebooks and `!python app.py` subprocesses)
IN_COLAB: bool = (
    "google.colab" in sys.modules
    or "COLAB_RELEASE_TAG" in os.environ
    or Path("/content/drive/MyDrive").exists()
)

# Repository root (works both locally and inside /content/<repo> on Colab)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# GitHub-tracked paths (small files: splits CSVs, stats JSON, report figures)
DATA_DIR: Path = PROJECT_ROOT / "data"
SPLITS_DIR: Path = DATA_DIR / "splits"
FIGURES_DIR: Path = PROJECT_ROOT / "report" / "figures"

# Shared Google Drive folder name (change via env var if needed)
DRIVE_FOLDER_NAME: str = os.environ.get("DRIVE_FOLDER_NAME", "GAN_Logo_Project")
DRIVE_MOUNT_POINT: Path = Path("/content/drive/MyDrive")
DRIVE_PROJECT_DIR: Path = DRIVE_MOUNT_POINT / DRIVE_FOLDER_NAME
LOGO_STORAGE_ROOT: str = os.environ.get("LOGO_STORAGE_ROOT", "")

# Optional: After Student A uploads processed_logos.zip to Google Drive and shares it,
# paste the Google Drive File ID here so teammates can auto-download via gdown.
GDRIVE_PROCESSED_ZIP_ID: str = os.environ.get("GDRIVE_PROCESSED_ZIP_ID", "16ScJtyOqWbLOtY503_f_ybjjDeHNNS6R")

# Dataset source on Hugging Face
HF_DATASET_NAME: str = "iamkaikai/amazing_logos"

# Standard settings across the team
SEED: int = 42
PROCESSED_IMAGE_SIZE: int = 256  # Stored size on disk (resize per model in DataLoader)

if IN_COLAB:
    # Extract processed images to Colab's fast local SSD for speedy GPU training
    PROCESSED_DATA_DIR: Path = Path("/content/data_local/processed")
    if LOGO_STORAGE_ROOT:
        storage = Path(LOGO_STORAGE_ROOT)
        PROCESSED_ZIP_PATH: Path = storage / "processed_logos.zip"
        CHECKPOINTS_DIR: Path = storage / "checkpoints"
        RESULTS_DIR: Path = storage / "results"
    else:
        PROCESSED_ZIP_PATH: Path = DRIVE_PROJECT_DIR / "data" / "processed_logos.zip"
        CHECKPOINTS_DIR: Path = DRIVE_PROJECT_DIR / "checkpoints"
        RESULTS_DIR: Path = DRIVE_PROJECT_DIR / "results"
else:
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    PROCESSED_ZIP_PATH: Path = DATA_DIR / "processed_logos.zip"
    CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
    RESULTS_DIR: Path = PROJECT_ROOT / "outputs"


def ensure_directories() -> None:
    """Create all necessary directories if they do not exist."""
    dirs = [SPLITS_DIR, FIGURES_DIR, PROCESSED_DATA_DIR]
    # Only create Drive directories if Drive is actually mounted (or running locally)
    if not IN_COLAB or LOGO_STORAGE_ROOT or DRIVE_MOUNT_POINT.exists():
        dirs.extend([PROCESSED_ZIP_PATH.parent, CHECKPOINTS_DIR, RESULTS_DIR])
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def print_config_summary() -> None:
    """Print active paths for quick debugging in notebooks."""
    env_label = "Google Colab" if IN_COLAB else "Local Machine"
    print(f"Environment        : {env_label}")
    print(f"PROJECT_ROOT       : {PROJECT_ROOT}")
    print(f"SPLITS_DIR         : {SPLITS_DIR}")
    print(f"PROCESSED_DATA_DIR : {PROCESSED_DATA_DIR}")
    print(f"PROCESSED_ZIP_PATH : {PROCESSED_ZIP_PATH}")
    print(f"CHECKPOINTS_DIR    : {CHECKPOINTS_DIR}")
    print(f"RESULTS_DIR        : {RESULTS_DIR}")
