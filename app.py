"""Small Gradio demo for the trained logo models included in the submission ZIP."""

import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.models import BiGANGenerator, ConditionalGenerator
from src.phase3_models import ConvVAE, NADE, PixelCNN, logos64


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "checkpoints"
REPORT = ROOT / "report"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CATEGORIES = [
    "abstract_other", "circle_round", "letter_monogram", "lines_waves",
    "nature_animal", "square_cube", "triangle_arrow",
]
MODEL_NAMES = ["PixelCNN", "NADE", "VAE", "cGAN", "BiGAN", "DCGAN"]


def load_models():
    """Load models whose trained weights are packaged with this project."""
    models = {}
    bigan_file = "bigan_generator.pt" if (WEIGHTS / "bigan_generator.pt").is_file() else "bigan_training.pt"
    choices = {
        "DCGAN": (BiGANGenerator(128), "dcgan.pt", "G"),
        "BiGAN": (BiGANGenerator(128), bigan_file, "G"),
        "cGAN": (ConditionalGenerator(), "cgan_latest.pt", "G_ema"),
        "VAE": (ConvVAE(), "vae.pt", None),
        "PixelCNN": (PixelCNN(), "pixelcnn.pt", None),
        "NADE": (NADE(), "nade.pt", None),
    }
    for name, (model, filename, key) in choices.items():
        path = WEIGHTS / filename
        if not path.is_file():
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        if name == "cGAN" and "G_ema" not in state:
            key = "G"
        model.load_state_dict(state[key] if key else state)
        models[name] = model.to(DEVICE).eval()
    return models


MODELS = load_models()


@torch.no_grad()
def generate(model_name, count, seed, category):
    """Sample trained models and convert their output to displayable RGB images."""
    if model_name not in MODELS:
        filename = "cgan_latest.pt" if model_name == "cGAN" else "bigan_generator.pt"
        return [], f"{model_name} needs checkpoints/{filename}. Saved results remain in the report."
    torch.manual_seed(int(seed))
    count = int(count)
    model = MODELS[model_name]
    if model_name == "cGAN":
        labels = torch.full((count,), CATEGORIES.index(category), device=DEVICE, dtype=torch.long)
        images = (model(torch.randn(count, 128, device=DEVICE), labels) + 1) / 2
    elif model_name in ("DCGAN", "BiGAN"):
        images = (model(torch.randn(count, 128, device=DEVICE)) + 1) / 2
    elif model_name == "VAE":
        images = (model.decode(torch.randn(count, 64, device=DEVICE)) + 1) / 2
    else:
        images = logos64(model.sample(count, DEVICE))
    gallery = []
    for i, image in enumerate(images.clamp(0, 1).cpu()):
        pixels = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        gallery.append((Image.fromarray(pixels).resize((256, 256)), f"{model_name} #{i + 1}"))
    return gallery, f"Generated {count} logos with {model_name} (seed {seed})."


def results_table():
    names = ["PixelCNN", "NADE", "VAE", "cGAN", "BiGAN", "DCGAN", "StableDiffusion_LoRA"]
    lines = ["| Model | FID ↓ | IS ↑ | KID ↓ |", "|---|---:|---:|---:|"]
    for name in names:
        path = REPORT / f"metrics_{name.lower()}.json"
        if not path.is_file():
            continue
        scores = json.loads(path.read_text())
        lines.append(f"| {name} | {scores['FID']:.2f} | {scores['IS_mean']:.2f} | {scores['KID_mean']:.4f} |")
    return "\n".join(lines)


def figures():
    labels = {
        "cgan_xai_gradcam.png": "cGAN: Grad-CAM",
        "bigan_xai_tsne.png": "BiGAN: latent analysis",
        "diffusion_xai_prompt_ablation.png": "Diffusion: prompt ablation",
        "xai5_occlusion_vs_gradcam.png": "cGAN: occlusion sensitivity",
        "vae_xai_integrated_gradients.png": "VAE: Integrated Gradients",
        "rl_before_after_comparison.png": "RL: before and after",
    }
    return [(str(REPORT / "figures" / file), label) for file, label in labels.items()
            if (REPORT / "figures" / file).is_file()]


def build_ui():
    with gr.Blocks(title="Brand Logo Studio") as demo:
        gr.Markdown("# Brand Logo Studio\nGenerate logos from the trained weights in this package.")
        with gr.Tab("Generate"):
            gr.Markdown("Choose a model. cGAN uses the category; the other models sample from random noise. Missing checkpoints are reported below.")
            model = gr.Dropdown(MODEL_NAMES, value="DCGAN", label="Model")
            count = gr.Slider(1, 4, value=4, step=1, label="Number of logos")
            seed = gr.Number(value=42, precision=0, label="Seed")
            category = gr.Dropdown(CATEGORIES, value=CATEGORIES[0], label="cGAN category")
            button = gr.Button("Generate")
            gallery = gr.Gallery(label="Generated logos", columns=4)
            status = gr.Markdown()
            button.click(generate, [model, count, seed, category], [gallery, status])
        with gr.Tab("Results and explanations"):
            gr.Markdown(results_table())
            gr.Markdown("The RL bonus was trained and evaluated (FID 207.11). Its policy weights are not in this package, so RL is shown through saved results rather than live generation. Diffusion results are shown in the report; live Diffusion generation is outside this lightweight demo.")
            gr.Gallery(value=figures(), label="Saved XAI and RL figures", columns=3)
    return demo


if __name__ == "__main__":
    build_ui().launch()
