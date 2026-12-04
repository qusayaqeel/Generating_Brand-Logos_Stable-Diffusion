# Brand Logo Dataset Documentation (Student A)

## Source Dataset
- **Name:** [`iamkaikai/amazing_logos`](https://huggingface.co/datasets/iamkaikai/amazing_logos)
- **Original Size:** ~6,866 image-text logo pairs
- **Features:** `image` (vector-style brand logo) + `text` (structured company/style description)

## Preprocessing Pipeline (`notebooks/01_data_preparation.ipynb`)
1. Removed missing/corrupted images, empty captions, and logos smaller than `32×32`.
2. Composited transparent logos (`RGBA`, `LA`, `P`) onto a solid white RGB background.
3. Padded non-square logos to square (preserving aspect ratio) and resized to `256×256` PNG.
4. Removed exact duplicate logos via MD5 hash.
5. Extracted structured visual/geometric categories (`label_id`) for Conditional GAN training while keeping full captions (`text`) for Stable Diffusion LoRA.
6. Split stratified by `label_id` into **Train (80%) / Validation (10%) / Test (10%)** (`data/splits/train.csv`, `val.csv`, `test.csv`).

## Shared Processed Dataset (Google Drive)
- **Location on Drive:** `MyDrive/GAN_Logo_Project/data/processed_logos.zip`
- **Google Drive Share Link:** *(Student A: paste link here after running `01_data_preparation.ipynb`)*
- **Google Drive File ID:** *(Paste into `src/config.py` → `GDRIVE_PROCESSED_ZIP_ID`)*

## How Teammates Load the Data on Colab
```python
from src.data_utils import ensure_data_ready, get_dataloaders

ensure_data_ready()  # Automatically extracts from Drive or downloads via gdown
loaders = get_dataloaders(image_size=64, batch_size=64, normalize_range=(-1.0, 1.0))
```
