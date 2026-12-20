# Generating High-Quality Brand Logos using Generative Models

**Course:** Generative Adversarial Networks  
**Team Members:**

| Name | Student ID |
| :--- | :--- |
| Marwan Ali Mohamed Bebars | 20230384 |
| Qusay Mohamed Mahmoud Aqeel (قصي محمد محمود عقيل) | 20230722 |
| Moaaz Mohamed Soliman | 20230410 |
| Zeyad Mohamed Arafat | 20230161 |

---

## 1. Abstract
We trained and compared seven logo generation approaches: PixelCNN, NADE, VAE, cGAN, BiGAN, DCGAN, and Stable Diffusion with LoRA. All seven have completed test-set metrics. Because the team's 300-step LoRA adapter was unavailable, we trained a separate 150-step adapter on Colab T4. On the shared 679-logo test set, this Stable Diffusion run has the lowest FID (133.2947) and KID (0.063361). At least five distinct interpretation methods are implemented, including Grad-CAM, latent analysis, prompt ablation, occlusion sensitivity, and Integrated Gradients. The small autoregressive baselines use 16×16 binary images, so their scores need a resolution-aware interpretation.

## 2. Introduction & Problem Statement
Generating professional brand logos is a challenging domain for deep generative models: unlike natural photographs, minimalist logos require crisp geometric boundaries, high foreground–background contrast, visual balance, and adherence to semantic or categorical design constraints. Inspired by the Stanford CS236 project *Generating High-Quality Brand Logos using Stable Diffusion* (Dass et al., 2023), this study implements and explains seven generative approaches on a unified brand logo dataset.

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
- **Architecture & Training:** The original notebook records 300 UNet LoRA training steps, but its saved adapter was unavailable. We trained a separate rank-8 attention LoRA for 150 optimizer steps on 256×256 training logos (batch size 1, learning rate `1e-4`) on Colab T4. The measured results below belong to this new adapter, not the original 300-step run. Generation uses 10 DDIM steps at 256×256, resized to 64×64 for the shared metric pipeline.
- **XAI Technique 3 — Prompt ablation:** Fixed-seed variants omit color, geometry, or subject words to show which concepts influence the output. The original notebook executed this experiment; the new adapter's figure is `figures/diffusion_xai_prompt_ablation.png`. The original notebook’s cross-attention and full FID cells do not have completed saved outputs and are not treated as evidence for this run.

---

## 5. Quantitative Evaluation & Model Comparison

All seven models have been evaluated on **679 held-out test logos** (`data/splits/test.csv`) with the shared `src/metrics.py` pipeline. The four Phase 3 baselines and the new LoRA adapter were trained and evaluated on Colab T4.

| Model | FID (↓ lower is better) | Inception Score (↑ higher is better) | KID (↓ lower is better) | Training Time (Colab T4) |
| :--- | :---: | :---: | :---: | :---: |
| **Model 1: Conditional GAN (cGAN)** | `223.2598` | `3.1114 ± 0.2319` | `0.129315 ± 0.008776` | `19.19 min` |
| **Model 2: BiGAN** | `149.7580` | `3.4576 ± 0.3533` | `0.080072 ± 0.006579` | Not recorded |
| **Model 3: Stable Diffusion (new LoRA)** | `133.2947` | `5.5812 ± 0.5281` | `0.063361 ± 0.005528` | 150 steps |

---

## 6. Phase 3: expanded model coverage

The team's latest scope is seven models: PixelCNN (autoregressive), NADE, VAE, cGAN,
BiGAN, DCGAN, and Stable Diffusion + LoRA. The first two use 16×16 binary logos for
tractable sequential sampling; VAE and all GANs use 64×64 RGB logos. Diffusion samples
at 256×256 and is resized to 64×64 for the shared metric calculation. These resolution
and conditioning differences limit direct quality comparisons and must be considered
alongside FID, IS, KID, and sample grids.

The four new baselines use the same training/test split and metric implementation:

- **PixelCNN:** Two masked convolution layers learn the conditional distribution of 16×16 foreground pixels with binary cross entropy for 15 epochs. An input-gradient map attributes a center-pixel prediction to earlier pixels.
- **NADE:** A 128-unit hidden state estimates each of the 256 binary pixels from preceding pixels. It trains with binary cross entropy for 15 epochs. Pixel perturbation measures how changing an earlier pixel affects a later prediction.
- **VAE:** A convolutional encoder and decoder use a 64-dimensional latent vector at 64×64 RGB resolution. It trains for 30 epochs with mean squared reconstruction loss plus `0.01 × KL`. Integrated Gradients attributes an encoder latent coordinate to input pixels.
- **DCGAN:** A newly trained unconditional image discriminator is paired with the project's existing generator architecture using fresh weights. It trains for 50 epochs at 64×64 RGB resolution. A latent interpolation illustrates how generated images change between noise vectors.

| Model | FID ↓ | IS ↑ | KID ↓ | XAI |
| :--- | :---: | :---: | :---: | :--- |
| PixelCNN | `291.7271` | `1.6511 ± 0.0983` | `0.312973 ± 0.021361` | Input gradient |
| NADE | `510.6939` | `1.1053 ± 0.0663` | `0.740797 ± 0.030957` | Pixel perturbation |
| VAE | `227.6514` | `2.2443 ± 0.1732` | `0.167267 ± 0.007570` | Integrated Gradients |
| cGAN | `223.2598` | `3.1114 ± 0.2319` | `0.129315 ± 0.008776` | Grad-CAM |
| BiGAN | `149.7580` | `3.4576 ± 0.3533` | `0.080072 ± 0.006579` | Encoder latent analysis |
| DCGAN | `251.1043` | `2.7847 ± 0.2833` | `0.208715 ± 0.009670` | Latent interpolation |
| Stable Diffusion + new LoRA | `133.2947` | `5.5812 ± 0.5281` | `0.063361 ± 0.005528` | Prompt ablation |

**Bonus work already completed:** The RL latent policy was trained for 250 episodes
and evaluated on 679 test logos. Its recorded FID is `207.1061` and KID is
`0.102627 ± 0.005691`. It is an optimization of cGAN sampling, not an eighth model.
The Gradio interface in `app.py` generates logos with the four baselines whose weights
are included in the submission package: PixelCNN, NADE, VAE, and DCGAN. The original
cGAN and RL policy checkpoints were not available locally or in the accessible Drive,
so the interface shows the recorded RL results and figures without claiming live RL
generation. Occlusion sensitivity on the cGAN discriminator is a fifth distinct XAI
method and has a saved figure.

## 7. Discussion & Conclusion

The new 150-step Stable Diffusion LoRA run has the lowest FID and KID of the seven evaluated models. Its prompt-ablation figure shows that changing words changes the generated geometry, but the intended lion is not clearly recognizable: the images contain repeated black-and-white fragments. A good FID therefore does not establish useful logo semantics. BiGAN's encoder does not reliably reconstruct source logos or separate the seven categories. VAE is the strongest of the four new baselines by FID (227.6514), although its samples are visibly blurred. DCGAN has a higher Inception Score (2.7847) but worse FID (251.1043); its samples have sharper shapes with visible noise. PixelCNN and NADE are particularly limited by 16×16 binary training and nearest-neighbor upscaling. The original team adapter remains unavailable, so its results cannot be substituted for the newly trained adapter. Its 300-step training record and the new 150-step run should be described separately.

The four new baseline notebooks used Colab source revision `f5663a8`; the LoRA run used revision `b43ab19`. Each metric used 679 real and 679 generated images. PixelCNN was rerun to retrieve its checkpoint and figure; its slightly different rerun metrics are the values shown above. PixelCNN, NADE, VAE, DCGAN, and the new LoRA checkpoints were retrieved locally, with saved sample and XAI figures in `report/figures/`. NADE was rerun to retrieve its files; its metrics matched the original run exactly.

### Selected experimental figures

The saved figures give qualitative evidence alongside the metrics. PixelCNN and NADE
samples show the loss of detail caused by their 16×16 binary resolution. The RL figure
comes from the team's completed bonus experiment; its checkpoint was not included in
the local submission package.

![DCGAN generated logo samples](figures/dcgan_samples.png)

![NADE pixel perturbation](figures/nade_xai_perturbation.png)

![Stable Diffusion prompt ablation](figures/diffusion_xai_prompt_ablation.png)

![RL before and after comparison](figures/rl_before_after_comparison.png)

## 8. References
1. Dass, M., Rushton, P., & Deng, M. (2023). *Generating High-Quality Brand Logos using Stable Diffusion*. Stanford CS236.
2. Mirza, M., & Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
3. Donahue, J., Krähenbühl, P., & Darrell, T. (2016). *Adversarial Feature Learning (BiGAN)*.
4. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
5. Rombach, R., et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*.
