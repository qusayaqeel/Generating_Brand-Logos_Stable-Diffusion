# Phase 3: simple run order

The team completed cGAN, BiGAN, and the RL experiment. The new notebooks cover PixelCNN, NADE, VAE, and DCGAN. Because the team's original LoRA adapter was unavailable, the diffusion notebook trained and evaluated a separate 150-step adapter. All seven model evaluations are recorded in `report/final_report.md`. See `SUBMISSION_README.md` for the packaged GUI.

## Run on Google Colab T4

1. Open notebooks `06_autoregressive_pixelcnn.ipynb` through `09_dcgan.ipynb` from the `phase3-completion` branch, one at a time. Select **T4 GPU** and run all cells.
2. Each notebook downloads the processed dataset into Colab's temporary storage. It saves the checkpoint, metric JSON, and XAI figure under `/content/logo_project/`. The last cell creates `/content/phase3_results.zip` and requests a browser download. **Verify the ZIP reached your Downloads folder before ending the runtime.** If needed, use Colab's Files sidebar: right-click `phase3_results.zip` → Download.
3. The team's trained adapter was unavailable in the local project, so `10_finish_diffusion.ipynb` trains a new 150-step LoRA adapter on T4 and then evaluates it. Its last cell creates `diffusion_results.zip` with the adapter, metrics, and figure. Verify the ZIP downloads before the runtime ends. Generating 679 images may take a long time.
4. Put the metric JSON files and selected XAI figures into the report. Fill only measured values in `report/final_report.md`.

PixelCNN and NADE train on 16×16 black and white logos enlarged to 64×64 for evaluation. VAE and DCGAN use 64×64 RGB. Diffusion generates at 256×256 and is resized to 64×64. State these differences when comparing image detail and metrics.

## XAI methods

- cGAN: discriminator Grad-CAM (team's existing notebook).
- BiGAN: encoder latent visualization and concept direction (existing notebook).
- Diffusion: prompt ablation (original notebook; new notebook saves a figure).
- RL/cGAN: occlusion sensitivity (executed in existing notebook).
- VAE: Integrated Gradients on an encoder coordinate (new notebook).
- PixelCNN: input gradient; NADE: pixel perturbation; DCGAN: latent interpolation (new notebooks).

## Bonus status

The RL notebook has an executed policy training run and evaluation. Its weights were not available in the accessible Drive, so the submission includes the saved RL metrics and figures. The simpler Gradio interface in `app.py` loads the four packaged baseline checkpoints. It was tested on Colab with the NADE checkpoint: one image was generated and the interface built successfully.
