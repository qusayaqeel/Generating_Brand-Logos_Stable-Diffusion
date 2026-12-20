# Generating High-Quality Brand Logos using Generative Models

For the final ZIP contents and the working GUI, start with [SUBMISSION_README.md](SUBMISSION_README.md).

**Course:** Generative Adversarial Networks  
**Inspiration:** Stanford CS236 — *Generating High-Quality Brand Logos using Stable Diffusion* (Megan Dass, Pete Rushton, Myra Deng)

---

## 1. Project Overview

Phase 2 built three logo generators: cGAN, BiGAN, and Stable Diffusion + LoRA. The team's latest Phase 3 scope is seven models in total: Autoregressive PixelCNN, NADE, VAE, three GAN types (cGAN, BiGAN, DCGAN), and Diffusion. At least five distinct XAI methods are applied across them. All quantitative comparisons use the held-out test logos and the shared FID, Inception Score, and KID implementation; see each notebook for its image resolution and sampling details.

See [PHASE3_RUN.md](PHASE3_RUN.md) for the short run order and where outputs are saved.

### Phase 2 Team Roles & Deliverables

| Role | Responsibility | Model & XAI Technique | Notebook |
| :--- | :--- | :--- | :--- |
| **Student A** | Dataset Preparation, Cleaning, Preprocessing, Splits & Final Report Assembly | Unified Dataset & Evaluation Pipeline | `notebooks/01_data_preparation.ipynb` ✅ |
| **Student B** | Generative Model 1 + XAI 1 | **Conditional GAN (cGAN)** + **Grad-CAM on Discriminator** | `notebooks/02_model1_cgan_xai.ipynb` |
| **Student C** | Generative Model 2 + XAI 2 | **BiGAN (GAN with Encoder)** + **Latent Space Walk & t-SNE/UMAP** | `notebooks/03_model2_bigan_xai.ipynb` |
| **Student D** | Generative Model 3 + XAI 3 | **Stable Diffusion + LoRA** + **Prompt Ablation** | `notebooks/03_model3_LoRA_xai.ipynb` |

---

## 2. Dataset Summary (Prepared by Student A ✅)

* **Source:** [`iamkaikai/amazing_logos`](https://huggingface.co/datasets/iamkaikai/amazing_logos) (Hugging Face — Logobook minimalist vector brand logos).
* **Raw → Cleaned:** `6,866` raw logos → **`6,781` unique cleaned logos** (`85` exact duplicate images removed).
* **Format & Resolution:** `256 × 256` RGB PNGs (transparent logos composited onto clean white backgrounds; non-square logos padded to square to preserve aspect ratio).
* **Pixel Statistics (Train Set, `[0, 1]`):** `mean = [0.7319, 0.7319, 0.7319]`, `std = [0.4365, 0.4365, 0.4365]` (clean high-contrast minimalist/monochrome logos on white backgrounds).
* **Features per Sample (in `data/splits/*.csv`):**
  * `filename`: Image filename (e.g., `logo_05071.png`).
  * `category` & `label_id`: One of **7 visual/geometric logo categories** (`0`–`6`) extracted from captions — ready for **Conditional GAN (cGAN)**.
  * `text`: Full descriptive prompt (company, visual concepts, style tags) — ready for **Stable Diffusion + LoRA**.

### Stratified Splits (80% Train / 10% Validation / 10% Test)

| `label_id` | Category | Train | Val | Test | Total |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | `abstract_other` | 724 | 90 | 91 | 905 |
| `1` | `circle_round` | 1,862 | 233 | 233 | 2,328 |
| `2` | `letter_monogram` | 157 | 20 | 19 | 196 |
| `3` | `lines_waves` | 961 | 120 | 121 | 1,202 |
| `4` | `nature_animal` | 156 | 20 | 19 | 195 |
| `5` | `square_cube` | 1,048 | 131 | 131 | 1,310 |
| `6` | `triangle_arrow` | 516 | 64 | 65 | 645 |
| **Total** | **All 7 Classes** | **5,424** | **678** | **679** | **6,781** |

### Where Are the Files Stored?
* **Metadata & Splits (on GitHub):** `data/splits/train.csv`, `val.csv`, `test.csv`, `label_map.json`, `dataset_stats.json`.
* **Processed Images (`processed_logos.zip` on Google Drive):**  
  [Download `processed_logos.zip` from Google Drive](https://drive.google.com/file/d/16ScJtyOqWbLOtY503_f_ybjjDeHNNS6R/view)  
  *(File ID `16ScJtyOqWbLOtY503_f_ybjjDeHNNS6R` is already configured in `src/config.py`, so teammates do **not** need to download it manually!)*

---

## 3. Quick Start Guide for Teammates (Student B, C, D) on Google Colab

This section documents the older Phase 2 notebooks. For notebooks `06`–`10`, follow [PHASE3_RUN.md](PHASE3_RUN.md); their setup cells use Colab temporary storage and do not mount Google Drive.

Because local machines cannot train deep generative models efficiently, **all training runs on Google Colab (T4 GPU)** while code is version-controlled on **GitHub**.

### Step 1: Open Your Notebook in Colab
1. Go to [Google Colab](https://colab.research.google.com/) → **GitHub** tab → enter `qusayaqeel/Generating_Brand-Logos_Stable-Diffusion`.
2. Switch runtime to GPU: **Runtime → Change runtime type → T4 GPU**.

### Step 2: Paste This Setup Cell at the Top of Your Notebook
This cell automatically clones/updates the repo, mounts your Google Drive (to save checkpoints safely), downloads & extracts `processed_logos.zip` to Colab's fast local SSD, and loads the exact same data splits as the rest of the team:

```python
import os, sys

IN_COLAB = 'google.colab' in sys.modules
REPO_URL = 'https://github.com/qusayaqeel/Generating_Brand-Logos_Stable-Diffusion.git'
REPO_NAME = 'Generating_Brand-Logos_Stable-Diffusion'

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    repo_path = f'/content/{REPO_NAME}'
    if not os.path.exists(repo_path):
        !git clone {REPO_URL} {repo_path}
    else:
        !git -C {repo_path} pull
    os.chdir(repo_path)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    !pip install -q gdown torchmetrics[image] torch-fidelity

from src.config import CHECKPOINTS_DIR, RESULTS_DIR, FIGURES_DIR, ensure_directories, print_config_summary
from src.data_utils import ensure_data_ready, get_dataloaders

ensure_directories()
ensure_data_ready()  # Automatically downloads & extracts processed_logos.zip!
print_config_summary()
```

### Step 3: Load Data Using the Shared `DataLoader`
* **For GANs (Student B – cGAN, Student C – BiGAN):**
  ```python
  loaders = get_dataloaders(image_size=64, batch_size=64, normalize_range=(-1.0, 1.0))
  train_loader = loaders['train']  # yields (images in [-1, 1], label_ids 0..6)
  ```
* **For Stable Diffusion + LoRA (Student D):**
  ```python
  loaders = get_dataloaders(image_size=256, batch_size=16, normalize_range=(0.0, 1.0), return_text=True)
  train_loader = loaders['train']  # yields (images in [0, 1], label_ids, captions)
  ```

### Step 4: Evaluate Your Model with the Unified Metrics Script
Every student **must** evaluate their generated logos against `loaders['test']` using `src/metrics.py` so the final report comparison table is 100% fair:

```python
from src.metrics import evaluate_generative_model

# real_images: (N, 3, H, W) tensor from loaders['test']
# fake_images: (N, 3, H, W) tensor generated by your model (same N, e.g., 679)
metrics = evaluate_generative_model(
    real_images=real_test_images,
    fake_images=generated_images,
    model_name="cGAN",          # or "BiGAN" / "StableDiffusion_LoRA"
    real_range="neg1_1",        # "neg1_1" for [-1, 1] or "0_1" for [0, 1]
    fake_range="neg1_1",
)
```
Results are automatically saved to `RESULTS_DIR` on Google Drive as `metrics_<model_name>.json`!

---

## 4. Repository Structure

```text
Generating_Brand-Logos_Stable-Diffusion/
├── .gitignore                        # Excludes large images & checkpoints from GitHub
├── README.md                         # Project guide, dataset info & Colab instructions
├── requirements.txt                  # Shared dependencies
├── src/
│   ├── config.py                     # Automatic path handling (Local vs. Colab + Drive)
│   ├── data_utils.py                 # Auto-download zip + unified LogoDataset & DataLoader
│   └── metrics.py                    # Unified FID, Inception Score (IS), and KID evaluator
├── data/
│   ├── splits/                       # train.csv, val.csv, test.csv, label_map.json, dataset_stats.json
│   └── README.md                     # Detailed dataset documentation
├── notebooks/
│   ├── 01_data_preparation.ipynb     # Student A: EDA, cleaning, labeling, splitting, exporting
│   ├── 02_model1_cgan_xai.ipynb      # Student B: Conditional GAN + XAI 1
│   ├── 03_model2_bigan_xai.ipynb     # Student C: BiGAN + XAI 2
│   ├── 03_model3_LoRA_xai.ipynb   # Student D: Stable Diffusion LoRA
│   ├── 05_phase3_rl_and_xai5.ipynb # Existing RL bonus and occlusion XAI
│   ├── 06_autoregressive_pixelcnn.ipynb # Autoregressive baseline
│   ├── 07_nade.ipynb              # NADE baseline
│   ├── 08_vae.ipynb               # VAE baseline
│   ├── 09_dcgan.ipynb             # Third GAN type
│   └── 10_finish_diffusion.ipynb # Finish LoRA evaluation
└── report/
    ├── figures/                      # Report plots, generated grids, and XAI visualizations
    └── final_report.md               # Formal academic report combining all team findings
```

---

## 5. Git Workflow Rules for the Team
* **Never commit** raw/processed images (`.png`, `.zip`) or model weights (`.pt`, `.pth`, `.safetensors`) to GitHub — `.gitignore` already blocks them; keep them on Google Drive.
* **Always commit** your finished notebook (`notebooks/...`), your final report figures (`report/figures/...`), and your evaluation metrics JSON (`metrics_*.json`) so Student A can compile `report/final_report.md`.
* Work on your own branch (e.g., `model1-cgan`, `model2-bigan`, `model3-sd`) and merge into `main` when ready.
