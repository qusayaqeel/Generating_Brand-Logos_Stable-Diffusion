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
- **Architecture & Training:** Unconditional BiGAN with a 128-dimensional latent vector, 64×64 RGB generation, an encoder, and a joint image–latent discriminator. Trained for 100 epochs on the shared training set (batch size 64, Adam learning rate `2e-4`).
- **XAI Technique 2 — Encoder latent analysis:** t-SNE visualized the 679 encoded test logos. The silhouette score on standardized 128-dimensional encodings was `-0.0528`, showing weak separation of the seven geometric categories. Moving a circle logo's encoding toward the square-class centroid changed the generated shape but did not reliably create a square; the original logo was not faithfully reconstructed at zero shift. See `figures/bigan_xai_tsne.png` and `figures/bigan_xai_concept_direction.png`.

### 4.3 Model 3: Stable Diffusion + LoRA + XAI 3 (Student D)
- **Architecture & Training:** Stable Diffusion 1.5 with a trained UNet LoRA adapter (300 recorded training steps). The notebook contains baseline and LoRA visual comparisons.
- **XAI Technique 3 — Prompt ablation:** Fixed-seed variants omit color, geometry, or subject words to show which concepts influence the output. The original notebook executed this experiment; `notebooks/10_finish_diffusion.ipynb` saves a compact report figure. Cross-attention and full FID cells in the original notebook do not have completed saved outputs and are not treated as completed evidence.

---

## 5. Quantitative Evaluation & Model Comparison

Completed Phase 2 models have been evaluated on **`679` held-out test logos** (`data/splits/test.csv`) using the shared `src/metrics.py` pipeline. The remaining model results are pending actual Colab runs:

| Model | FID (↓ lower is better) | Inception Score (↑ higher is better) | KID (↓ lower is better) | Training Time (Colab T4) |
| :--- | :---: | :---: | :---: | :---: |
| **Model 1: Conditional GAN (cGAN)** | `223.2598` | `3.1114 ± 0.2319` | `0.129315 ± 0.008776` | `19.19 min` |
| **Model 2: BiGAN** | `149.7580` | `3.4576 ± 0.3533` | `0.080072 ± 0.006579` | Not recorded |
| **Model 3: Stable Diffusion (LoRA)** | TBD | TBD | TBD | TBD |

---

## 6. Phase 3: expanded model coverage

The team's latest scope is seven models: PixelCNN (autoregressive), NADE, VAE, cGAN,
BiGAN, DCGAN, and Stable Diffusion + LoRA. The first two use 16×16 binary logos for
tractable sequential sampling; VAE and all GANs use 64×64 RGB logos. Diffusion samples
at 256×256 and is resized to 64×64 for the shared metric calculation. These resolution
and conditioning differences limit direct quality comparisons and must be considered
alongside FID, IS, KID, and sample grids.

| Model | FID ↓ | IS ↑ | KID ↓ | XAI |
| :--- | :---: | :---: | :---: | :--- |
| PixelCNN | Pending Colab run | Pending | Pending | Input gradient |
| NADE | Pending Colab run | Pending | Pending | Pixel perturbation |
| VAE | Pending Colab run | Pending | Pending | Integrated Gradients |
| cGAN | `223.2598` | `3.1114 ± 0.2319` | `0.129315 ± 0.008776` | Grad-CAM |
| BiGAN | `149.7580` | `3.4576 ± 0.3533` | `0.080072 ± 0.006579` | Encoder latent analysis |
| DCGAN | Pending Colab run | Pending | Pending | Latent interpolation |
| Stable Diffusion + LoRA | Pending Colab run | Pending | Pending | Prompt ablation |

**Bonus work already completed:** The RL latent policy was trained for 250 episodes
and evaluated on 679 test logos. Its recorded FID is `207.1061` and KID is
`0.102627 ± 0.005691`. It is an optimization of cGAN sampling, not an eighth model.
The Gradio interface is implemented in `app.py`; it needs the team's saved checkpoints
to run locally or through a mounted Drive in Colab. Occlusion sensitivity on the cGAN
discriminator is a fifth distinct XAI method and has a saved figure.

## 7. Discussion & Conclusion
The completed BiGAN run improves the recorded cGAN FID and KID, but its encoder does not reliably reconstruct a source logo or isolate the supplied categories. The final seven-model ranking requires the pending Colab evaluations; no values have been estimated for those models. The test set and metric implementation are shared, but the low-resolution binary baselines and diffusion sampling settings are important limitations of a direct numerical ranking.

## 8. References
1. Dass, M., Rushton, P., & Deng, M. (2023). *Generating High-Quality Brand Logos using Stable Diffusion*. Stanford CS236.
2. Mirza, M., & Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
3. Donahue, J., Krähenbühl, P., & Darrell, T. (2016). *Adversarial Feature Learning (BiGAN)*.
4. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
5. Rombach, R., et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*.
