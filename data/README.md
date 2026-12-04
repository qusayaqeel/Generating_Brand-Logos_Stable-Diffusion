# Brand Logo Dataset Documentation (Student A)

## Source Dataset
- **Name:** [`iamkaikai/amazing_logos`](https://huggingface.co/datasets/iamkaikai/amazing_logos)
- **Raw Size:** `6,866` image-text logo pairs
- **Cleaned Size:** `6,781` unique logo pairs (`85` exact duplicate images removed)
- **Features:** `image` (minimalist vector-style brand logo) + `text` (structured company/visual/style description)

## Preprocessing Pipeline (`notebooks/01_data_preparation.ipynb`)
1. Verified no missing/corrupted images or empty captions; filtered any image `< 32×32`.
2. Composited transparent logos (`RGBA`, `LA`, `P`) onto a solid white RGB background.
3. Padded non-square logos to square (preserving aspect ratio) and resized to `256×256` PNG.
4. Removed `85` exact duplicate logos via MD5 hash of pixel content.
5. Extracted **7 structured visual/geometric categories** (`label_id` `0`–`6`) from captions for Conditional GAN training while keeping full captions (`text`) for Stable Diffusion LoRA.
6. Split stratified by `label_id` into **Train (5,424 / 80%)**, **Validation (678 / 10%)**, and **Test (679 / 10%)** (`data/splits/train.csv`, `val.csv`, `test.csv`).
7. Computed training-set pixel statistics (`[0, 1]`): `mean = [0.7319, 0.7319, 0.7319]`, `std = [0.4365, 0.4365, 0.4365]`.

## Shared Processed Dataset (Google Drive)
- **Google Drive Share Link:** https://drive.google.com/file/d/16ScJtyOqWbLOtY503_f_ybjjDeHNNS6R/view
- **Google Drive File ID:** `16ScJtyOqWbLOtY503_f_ybjjDeHNNS6R` (already set as default in `src/config.py`)

## How Teammates Load the Data on Colab
```python
from src.data_utils import ensure_data_ready, get_dataloaders

ensure_data_ready()  # Automatically extracts from Drive or downloads via gdown
loaders = get_dataloaders(image_size=64, batch_size=64, normalize_range=(-1.0, 1.0))
```
