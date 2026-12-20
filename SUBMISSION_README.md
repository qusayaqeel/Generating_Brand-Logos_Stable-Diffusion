# Submission package

This ZIP contains the seven model notebooks, the shared dataset metadata, the
processed image archive, the measured metrics, figures, a report, and the trained
weights for PixelCNN, NADE, VAE, DCGAN, cGAN, BiGAN, and Stable Diffusion LoRA.

## Read the results

Open `report/final_report.md`. The seven-model comparison and the five or more XAI
methods are summarized there. The saved figures are under `report/figures/`.

## Run the GUI

From the project folder:

```bash
python -m pip install -r requirements_gui.txt
python app.py
```

The interface generates with DCGAN, VAE, PixelCNN, NADE, cGAN, and BiGAN
using the packaged checkpoints. cGAN uses the category selector; BiGAN uses
random latent vectors. The results tab shows the
seven-model comparison and saved XAI/RL figures. Diffusion is intentionally kept
out of the live GUI because its base model is large and slow to load on a laptop.
The report still includes its measured results. RL is shown through saved results.

`notebooks/11_train_cgan_for_gui.ipynb` creates the cGAN generator checkpoint on
Colab T4 without mounting Google Drive. The team's BiGAN checkpoint, `bigan_training.pt`, is included in `checkpoints/`.
The cGAN checkpoint from notebook 11 is included. It is a fresh training run
for the GUI; the report's cGAN metrics describe the team's earlier run. Its
sample logos remain rough, so the GUI demonstrates generation rather than
polished logo quality.

`data/processed_logos.zip` holds the cleaned image dataset. The notebooks can also
download it using the configured Drive file ID when run on Colab.

The GitHub repository includes `checkpoints/bigan_generator.pt` (the generator
weights from epoch 100) so the GUI works after `git pull`. The ZIP also contains
the full `checkpoints/bigan_training.pt` with encoder, discriminator, and optimizer
states. The GUI prefers the compact generator file when both are present.
