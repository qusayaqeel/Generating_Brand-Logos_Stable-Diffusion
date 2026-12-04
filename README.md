# Generating High-Quality Brand Logos using Generative Models

Course Project — **Generative Adversarial Networks**  
Inspired by Stanford CS236: *Generating High-Quality Brand Logos using Stable Diffusion* (Megan Dass, Pete Rushton, Myra Deng).

---

## Project Overview

This project implements, compares, and explains **three distinct Generative Models** trained on a unified brand logo dataset ([`iamkaikai/amazing_logos`](https://huggingface.co/datasets/iamkaikai/amazing_logos)), integrates **three Explainable AI (XAI)** techniques, and evaluates all models using standardized quantitative metrics (**FID**, **Inception Score**, and **KID**).

### Team Roles & Deliverables

| Role | Task | Model & XAI Technique | Notebook |
| :--- | :--- | :--- | :--- |
| **Student A** | Dataset Preparation, Cleaning, Preprocessing, Splits & Final Report Assembly | Unified Dataset & Evaluation Pipeline | `notebooks/01_data_preparation.ipynb` |
| **Student B** | Generative Model 1 + XAI 1 | **Conditional GAN (cGAN)** + **Grad-CAM on Discriminator** | `notebooks/02_model1_cgan_xai.ipynb` |
| **Student C** | Generative Model 2 + XAI 2 | **BiGAN (GAN with Encoder)** + **Latent Space Walk & t-SNE/UMAP** | `notebooks/03_model2_bigan_xai.ipynb` |
| **Student D** | Generative Model 3 + XAI 3 | **Stable Diffusion + LoRA** + **Cross-Attention Maps** | `notebooks/04_model3_sd_lora_xai.ipynb` |

---

## Repository Structure

```text
Generating_Brand-Logos_Stable-Diffusion/
├── .gitignore                        # Prevents large images & checkpoints from being pushed
├── README.md                         # Project documentation & Colab workflow
├── requirements.txt                  # Shared Python dependencies
├── src/
│   ├── __init__.py
│   ├── config.py                     # Automatic path handling (Local vs. Colab + Google Drive)
│   ├── data_utils.py                 # Unified PyTorch LogoDataset & DataLoader + Drive sync
│   └── metrics.py                    # Unified FID, Inception Score (IS), and KID evaluator
├── data/
│   ├── splits/                       # train.csv, val.csv, test.csv, dataset_stats.json (on GitHub)
│   └── README.md                     # Dataset documentation & shared Google Drive link
├── notebooks/
│   ├── 01_data_preparation.ipynb     # Student A: EDA, cleaning, labeling, splitting, exporting
│   ├── 02_model1_cgan_xai.ipynb      # Student B: Conditional GAN + XAI 1
│   ├── 03_model2_bigan_xai.ipynb     # Student C: BiGAN + XAI 2
│   └── 04_model3_sd_lora_xai.ipynb   # Student D: Stable Diffusion LoRA + XAI 3
└── report/
    ├── figures/                      # Final report plots, grids, and XAI visualizations
    └── final_report.md               # Formal academic report combining all team findings
```

---

## How to Run on Google Colab (Team Workflow)

1. **Develop locally** (edit notebooks/code in VS Code) and push to your feature branch on GitHub:
   ```bash
   git checkout -b feature/your-task
   git add .
   git commit -m "Update notebook"
   git push origin feature/your-task
   ```
2. **Open on Google Colab:**
   * Go to [Google Colab](https://colab.research.google.com/) → **GitHub** tab → enter `qusayaqeel/Generating_Brand-Logos_Stable-Diffusion` → select your branch and notebook.
   * Enable GPU: **Runtime → Change runtime type → T4 GPU**.
3. **Zero Path Issues:**
   * Every notebook starts with the same setup cell that clones/pulls the repo, mounts Google Drive, and imports `src/config.py`.
   * Processed images are loaded from **Google Drive** (fast local extraction to `/content/data_local` for speedy GPU training), while **checkpoints and results are saved directly to Google Drive** so nothing is lost if Colab disconnects.
