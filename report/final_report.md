# Generating High-Quality Brand Logos using Generative Models

**Course:** Generative Adversarial Networks  
**Team Members:** Student A, Student B, Student C, Student D  

---

## 1. Abstract
*(Summarize the goal of generating high-quality brand logos, the three generative models compared, the three XAI techniques applied, the evaluation metrics used, and the best-performing model.)*

## 2. Introduction & Problem Statement
*(Explain why brand logo generation is a challenging generative modeling problem—requiring crisp edges, symmetry, semantic alignment, and visual simplicity—and cite the Stanford CS236 inspiration project.)*

## 3. Dataset & Preprocessing (Student A)
- **Dataset:** `iamkaikai/amazing_logos` (Hugging Face)
- **EDA & Cleaning:** *(Fill from `data/splits/dataset_stats.json` after running `01_data_preparation.ipynb`)*
- **Splits:** 80% Train / 10% Validation / 10% Test (stratified by logo category)
- **Normalization:** `[-1, 1]` for GAN architectures; `[0, 1]` for evaluation & diffusion pipelines.
- **Figures:** `figures/eda_raw_samples.png`, `figures/eda_class_distribution.png`, `figures/eda_preprocessed_batch.png`

## 4. Methodology: Generative Models & XAI Integration

### 4.1 Model 1: Conditional GAN (cGAN) + XAI 1 (Student B)
- **Architecture & Training:** *(Generator, Discriminator, class embeddings, loss function, hyperparameters)*
- **XAI Technique 1 (Grad-CAM / Saliency on Discriminator):** *(Interpretation of which visual logo regions drive real/fake and class decisions)*

### 4.2 Model 2: BiGAN (GAN with Encoder) + XAI 2 (Student C)
- **Architecture & Training:** *(Generator, Encoder, Joint Discriminator)*
- **XAI Technique 2 (Latent Space Walk & t-SNE/UMAP):** *(Interpretation of latent semantics and smooth logo interpolation)*

### 4.3 Model 3: Stable Diffusion + LoRA + XAI 3 (Student D)
- **Architecture & Training:** *(Base SD checkpoint, LoRA rank/alpha, prompt formatting)*
- **XAI Technique 3 (Cross-Attention Maps):** *(Token-to-pixel attribution showing how text keywords shape logo geometry)*

## 5. Quantitative Evaluation & Model Comparison

| Model | FID (↓ lower is better) | Inception Score (↑ higher is better) | KID (↓ lower is better) | Training Time (Colab T4) |
| :--- | :---: | :---: | :---: | :---: |
| **Model 1: Conditional GAN** | TBD | TBD | TBD | TBD |
| **Model 2: BiGAN** | TBD | TBD | TBD | TBD |
| **Model 3: Stable Diffusion (LoRA)** | TBD | TBD | TBD | TBD |

## 6. Discussion & Conclusion
*(Compare visual fidelity, mode collapse / diversity, controllability, interpretability insights from XAI, limitations, and identify the best-performing model.)*

## 7. References
1. Dass, M., Rushton, P., & Deng, M. (2023). *Generating High-Quality Brand Logos using Stable Diffusion*. Stanford CS236.
2. Mirza, M., & Osindero, S. (2014). *Conditional Generative Adversarial Nets*.
3. Donahue, J., Krähenbühl, P., & Darrell, T. (2016). *Adversarial Feature Learning (BiGAN)*.
4. Rombach, R., et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*.
