# Submission package

This ZIP contains the seven model notebooks, the shared dataset metadata, the
processed image archive, the measured metrics, figures, a report, and the trained
weights recovered for PixelCNN, NADE, VAE, DCGAN, and the new Stable Diffusion LoRA.

## Read the results

Open `report/final_report.md`. The seven-model comparison and the five or more XAI
methods are summarized there. The saved figures are under `report/figures/`.

## Run the GUI

From the project folder:

```bash
python -m pip install -r requirements_gui.txt
python app.py
```

The interface generates with DCGAN, VAE, PixelCNN, and NADE using the packaged
checkpoints. Its results tab shows the seven-model comparison and saved XAI/RL
figures. The original cGAN and RL policy checkpoints were not available in the
accessible Drive, so their recorded evaluations are included without live RL
generation. The new Stable Diffusion LoRA was evaluated separately; its base
model is not packaged.

`data/processed_logos.zip` holds the cleaned image dataset. The notebooks can also
download it using the configured Drive file ID when run on Colab.
