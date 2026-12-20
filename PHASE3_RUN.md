# Phase 3: simple run order

The team's existing cGAN, BiGAN, RL policy, and Gradio app remain in place. The five new
notebooks cover the four missing model types and finish the trained LoRA adapter's evaluation.

## Run in Google Colab

1. Push the `phase3-completion` branch to GitHub. Each new notebook clones that branch.
2. Open `06_autoregressive_pixelcnn.ipynb`, `07_nade.ipynb`, `08_vae.ipynb`, and
   `09_dcgan.ipynb` one at a time. Select a GPU runtime and run all cells in order.
3. Open `10_finish_diffusion.ipynb` on the Google account that has
   `MyDrive/GAN_Logo_Project/checkpoints/sd15_lora/final`. It loads the adapter already trained
   by the team; it does not retrain diffusion. Its 679-image generation can be resumed after a
   Colab disconnect because each image is saved on Drive.
4. Copy each `metrics_*.json` and the small PNG figures from
   `MyDrive/GAN_Logo_Project/results/` into `report/` and `report/figures/`. Keep `.pt` weights
   and the 679 diffusion sample PNGs on Drive.
5. Fill the pending metric values and qualitative observations in `report/final_report.md`.

PixelCNN and NADE model 16×16 binary logos for short training and enlarge them to 64×64
for the shared metrics. VAE and DCGAN train directly at 64×64. Diffusion generates at 256×256
with 10 inference steps and is resized to 64×64 for the shared metrics. These choices should
be reported when comparing visual detail or FID values.

## XAI methods

1. cGAN: discriminator Grad-CAM (already completed).
2. BiGAN: encoder latent-space visualization and concept direction (already completed).
3. Diffusion: prompt ablation (`10_finish_diffusion.ipynb`).
4. RL/cGAN: occlusion sensitivity (already completed).
5. VAE: Integrated Gradients on an encoder latent coordinate.

The new autoregressive and NADE notebooks also include input-gradient and pixel-perturbation
explanations; DCGAN includes a latent interpolation. Every one of the seven model notebooks
therefore has an interpretability experiment.

## Bonus status

The RL notebook has an executed training run, saved policy, evaluation, and occlusion figure.
The Gradio interface is implemented in `app.py`. A local run needs the team's cGAN/RL
checkpoints in the configured checkpoints folder; in Colab those paths point to mounted Drive.
