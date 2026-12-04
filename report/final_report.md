# Generating High-Quality Brand Logos using Generative Models

**Course:** Generative Adversarial Networks  
**Team Members:** Student A, Student B, Student C, Student D  

---

## 1. Abstract
*(To be finalized after Student C and Student D complete Models 2 and 3. Summarize the goal of generating high-quality brand logos, the three generative models compared, the three XAI techniques applied, the evaluation metrics used, and the best-performing model.)*

## 2. Introduction & Problem Statement
Generating professional brand logos is a challenging domain for deep generative models: unlike natural photographs, minimalist logos require crisp geometric boundaries, high foreground–background contrast, visual balance, and adherence to semantic or categorical design constraints. Inspired by the Stanford CS236 project *Generating High-Quality Brand Logos using Stable Diffusion* (Dass et al., 2023), this study implements, evaluates, and explains three distinct generative model families on a unified brand logo dataset.

---

## 3. Dataset & Preprocessing (Student A)
- **Source Dataset:** [`iamkaikai/amazing_logos`](https://huggingface.co/datasets/iamkaikai/amazing_logos) (Hugging Face — minimalist vector-style brand logos with structured text descriptions).
- **Cleaning & Deduplication:** Starting from **6,866** raw image–text pairs, we verified image integrity and caption completeness, composited transparent logos (`RGBA`/`LA`/`P`) onto solid white RGB backgrounds, padded non-square logos to square to preserve aspect ratios, resized to **`256 × 256`** PNG, and removed **85** exact duplicate images via MD5 pixel hashing, yielding **6,781 unique logos**.
- **Category Extraction:** To support class-conditional generation alongside text-to-image synthesis, structured visual/geometric rules extracted **7 mutually exclusive categories** (`abstract_other`, `circle_round`, `letter_monogram`, `lines_waves`, `nature_animal`, `square_cube`, `triangle_arrow`) while preserving full text captions.
- **Stratified Splits (80% / 10% / 10%):**
  - **Train:** `5,424` logos | **Validation:** `678` logos | **Test:** `679` logos (stratified by `label_id`).
- **Normalization:** Training-set pixel statistics in `[0, 1]` are `mean = [0.7319, 0.7319, 0.7319]` and `std = [0.4365, 0.4365, 0.4365]` (reflecting high-contrast minimalist monochrome logos on white backgrounds). Images are normalized to `[-1, 1]` for GAN architectures (`Tanh` outputs) and `[0, 1]` for diffusion/evaluation pipelines.
- **Figures:**
  - `figures/eda_raw_samples.png`
  - `figures/eda_class_distribution.png`
  - `figures/eda_preprocessed_batch.png`

---

## 4. Methodology: Generative Models & XAI Integration

### 4.1 Model 1: Conditional GAN (cGAN) + XAI 1 (Student B)
- **Architecture & Training:**
  - **Generator (`4.33M` params):** Concatenates latent noise $z \in \mathbb{R}^{128}$ with a learned class embedding $e(y) \in \mathbb{R}^{64}$ and upsamples via 5 transposed convolution blocks (`4×4 → 64×64`) with BatchNorm, ReLU, and `Tanh`.
  - **Discriminator (`2.79M` params):** Projects the class label into a `1 × 64 × 64` spatial conditioning map concatenated with the RGB logo (`4` input channels), followed by **Spectral-Normalized** convolutional blocks (`LeakyReLU(0.2)`) and an exposed `8 × 8` feature layer (`gradcam_layer`) for XAI.
  - **Optimization:** Trained for **100 epochs** (`19.19 min` on Colab Tesla T4 GPU) with Adam (`lr = 2e-4`, $\beta_1 = 0.5, \beta_2 = 0.999$), BCEWithLogitsLoss with one-sided real label smoothing (`0.9`), and Generator Exponential Moving Average (**EMA**, `decay = 0.995`).
  - **Training Dynamics (`figures/cgan_training_curves.png`):** Training remained stable without divergence (`D_loss`: `0.8789 → 0.6612`, `G_loss`: `1.9498 → 2.5569`, final `D(real) = 0.76`, `D(fake) = 0.14`).
- **Qualitative Analysis (`figures/cgan_generated_grid.png` & `figures/cgan_latent_walk.png`):**
  - Well-represented categories (`circle_round`: 1,862 train samples; `square_cube`: 1,048 samples) produced recognizable circular/ring and square/blocky logo silhouettes with smooth **SLERP latent space interpolations**.
  - Under-represented categories (`letter_monogram`: 157 samples; `nature_animal`: 156 samples; `triangle_arrow`: 516 samples) exhibited **partial intra-class mode collapse**, producing repetitive shapes across random latent seeds and static SLERP trajectories.
- **XAI Technique 1 — Discriminator Grad-CAM (`figures/cgan_xai_gradcam.png`):**
  - **Real vs. Generated Attribution:** On real test logos, Grad-CAM concentrated on **crisp geometric contours and negative-space boundaries**, whereas on generated logos (`mean D(fake) = 0.124`), attention shifted toward blurry interior artifacts and irregular edges that betrayed synthetic origin.
  - **Counterfactual Class Attribution:** Feeding real logos with a mismatched wrong class yielded `mean D(real, wrong_class) = 0.888` vs. `mean D(real, correct_class) = 0.801`, with nearly identical Grad-CAM maps. This XAI experiment directly reveals a key architectural insight: **input-channel concatenation conditioning is weak in the Discriminator**, causing `D` to rely primarily on edge sharpness/realism rather than strict class–shape consistency—motivating stronger conditioning mechanisms (such as Projection Discriminators or Text-Conditioned Diffusion).

### 4.2 Model 2: BiGAN (GAN with Encoder) + XAI 2 (Student C)
- **Architecture & Training:** *(To be filled by Student C)*
- **XAI Technique 2 (Latent Space Walk & t-SNE/UMAP):** *(To be filled by Student C)*

### 4.3 Model 3: Stable Diffusion + LoRA + XAI 3 (Student D)
- **Architecture & Training:** *(To be filled by Student D)*
- **XAI Technique 3 (Cross-Attention Maps):** *(To be filled by Student D)*

---

## 5. Quantitative Evaluation & Model Comparison

All models are evaluated on the exact same **`679` held-out test logos** (`data/splits/test.csv`) using the shared `src/metrics.py` pipeline:

| Model | FID (↓ lower is better) | Inception Score (↑ higher is better) | KID (↓ lower is better) | Training Time (Colab T4) |
| :--- | :---: | :---: | :---: | :---: |
| **Model 1: Conditional GAN (cGAN)** | `223.2598` | `3.1114 ± 0.2319` | `0.129315 ± 0.008776` | `19.19 min` |
| **Model 2: BiGAN** | TBD | TBD | TBD | TBD |
| **Model 3: Stable Diffusion (LoRA)** | TBD | TBD | TBD | TBD |

---

## 6. Discussion & Conclusion
*(To be completed by Student A once Models 2 and 3 results are integrated. Compare visual fidelity, mode collapse under class imbalance, controllability, XAI insights, and identify the best-performing model.)*

## 7. References
1. Dass, M., Rushton, P., & Deng, M. (2023). *Generating High-Quality Brand Logos using Stable Diffusion*. Stanford CS236.
2. Mirza, M., & Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
3. Donahue, J., Krähenbühl, P., & Darrell, T. (2016). *Adversarial Feature Learning (BiGAN)*.
4. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
5. Rombach, R., et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*.
