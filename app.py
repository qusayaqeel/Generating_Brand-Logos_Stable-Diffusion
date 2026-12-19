"""
Phase 3 Bonus GUI (+1 mark): Interactive Brand Logo Studio (Gradio)

Works seamlessly on BOTH:
  - Local machine (CPU):  C:\\Users\\qusay\\miniconda3\\python.exe app.py
  - Google Colab (GPU):   python app.py --share
"""

import argparse
import json
from typing import Dict, List, Optional, Tuple

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.config import CHECKPOINTS_DIR, FIGURES_DIR, IN_COLAB, SPLITS_DIR
from src.models import BiGANGenerator, ConditionalDiscriminator, ConditionalGenerator, LatentRLPolicy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 64
LATENT_DIM = 128

with open(SPLITS_DIR / "label_map.json", "r", encoding="utf-8") as f:
    LABEL_MAP: Dict[str, int] = json.load(f)
INV_LABEL_MAP: Dict[int, str] = {int(v): k for k, v in LABEL_MAP.items()}
CATEGORY_NAMES: List[str] = [INV_LABEL_MAP[i] for i in range(len(LABEL_MAP))]
NUM_CLASSES = len(CATEGORY_NAMES)


class ModelRegistry:
    """Loads any available checkpoints from CHECKPOINTS_DIR cleanly."""

    def __init__(self) -> None:
        self.cgan_G: Optional[ConditionalGenerator] = None
        self.cgan_D: Optional[ConditionalDiscriminator] = None
        self.rl_policy: Optional[LatentRLPolicy] = None
        self.bigan_G: Optional[BiGANGenerator] = None
        self.status_lines: List[str] = []
        self._load_all()

    def _load_all(self) -> None:
        cgan_path = CHECKPOINTS_DIR / "cgan_latest.pt"
        if cgan_path.exists():
            ckpt = torch.load(cgan_path, map_location=DEVICE, weights_only=False)
            self.cgan_G = ConditionalGenerator(LATENT_DIM, NUM_CLASSES, 64, 64).to(DEVICE).eval()
            self.cgan_D = ConditionalDiscriminator(NUM_CLASSES, IMAGE_SIZE, 64).to(DEVICE).eval()
            self.cgan_G.load_state_dict(ckpt["G_ema"])
            self.cgan_D.load_state_dict(ckpt["D"])
            self.status_lines.append(f"✅ **cGAN** loaded (`{cgan_path.name}`)")
        else:
            self.status_lines.append(f"⚠️ **cGAN** missing (`{cgan_path}`)")

        rl_path = CHECKPOINTS_DIR / "rl_latent_policy.pt"
        if rl_path.exists() and self.cgan_G is not None:
            ckpt = torch.load(rl_path, map_location=DEVICE, weights_only=False)
            self.rl_policy = LatentRLPolicy(LATENT_DIM, NUM_CLASSES, step_scale=0.7).to(DEVICE).eval()
            self.rl_policy.load_state_dict(ckpt["policy"])
            self.status_lines.append(f"✅ **RL Latent Policy** loaded (`{rl_path.name}`)")
        else:
            self.status_lines.append(f"⚠️ **RL Policy** missing (`{rl_path}`)")

        bigan_path = CHECKPOINTS_DIR / "bigan_training.pt"
        if bigan_path.exists():
            ckpt = torch.load(bigan_path, map_location=DEVICE, weights_only=False)
            self.bigan_G = BiGANGenerator(LATENT_DIM).to(DEVICE).eval()
            self.bigan_G.load_state_dict(ckpt["G"])
            self.status_lines.append(f"✅ **BiGAN** loaded (`{bigan_path.name}`)")
        else:
            self.status_lines.append(f"ℹ️ **BiGAN** optional (`{bigan_path}` not placed locally)")


MODELS = ModelRegistry()


def tensor_to_pil(t: torch.Tensor, upscale: int = 256) -> Image.Image:
    arr = ((t.detach().cpu().permute(1, 2, 0).numpy() + 1.0) / 2.0).clip(0.0, 1.0)
    img = Image.fromarray((arr * 255).astype(np.uint8)).resize((upscale, upscale), Image.Resampling.BICUBIC)
    return ImageOps.expand(img, border=6, fill="white")


def overlay_heatmap(base_t: torch.Tensor, heatmap: np.ndarray, cmap_name: str = "jet", alpha: float = 0.48) -> Image.Image:
    base = ((base_t.detach().cpu().permute(1, 2, 0).numpy() + 1.0) / 2.0).clip(0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    colored = cmap(heatmap)[..., :3]
    blended = ((1.0 - alpha) * base + alpha * colored).clip(0.0, 1.0)
    img = Image.fromarray((blended * 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BICUBIC)
    return ImageOps.expand(img, border=6, fill="white")


@torch.no_grad()
def generate_logos(model_choice: str, category: str, num_images: int, seed: int, rl_strength: float):
    torch.manual_seed(int(seed))
    cls_id = LABEL_MAP[category]
    z = torch.randn(int(num_images), LATENT_DIM, device=DEVICE)
    labels = torch.full((int(num_images),), cls_id, dtype=torch.long, device=DEVICE)

    if model_choice == "BiGAN (Unconditional)":
        if MODELS.bigan_G is None:
            return [], "❌ Place `bigan_training.pt` inside `checkpoints/` to use BiGAN."
        imgs = MODELS.bigan_G(z)
        return [(tensor_to_pil(img), f"BiGAN #{i+1}") for i, img in enumerate(imgs)], f"Generated **{num_images}** logos with **BiGAN** (seed `{seed}`)."

    if MODELS.cgan_G is None:
        return [], "❌ `cgan_latest.pt` not found in `checkpoints/`."

    if model_choice == "Compare: cGAN vs. cGAN + RL (Same Seeds)":
        if MODELS.rl_policy is None:
            return [], "❌ `rl_latent_policy.pt` not found in `checkpoints/`."
        imgs_before = MODELS.cgan_G(z, labels)
        s_before = torch.sigmoid(MODELS.cgan_D(imgs_before, labels)).cpu().numpy()
        dist = MODELS.rl_policy.get_distribution(z, labels)
        z_rl = MODELS.rl_policy.apply_action(z, dist.mean * float(rl_strength))
        imgs_after = MODELS.cgan_G(z_rl, labels)
        s_after = torch.sigmoid(MODELS.cgan_D(imgs_after, labels)).cpu().numpy()

        gallery = []
        for i in range(int(num_images)):
            gallery.append((tensor_to_pil(imgs_before[i]), f"#{i+1} Before RL (D={s_before[i]:.2f})"))
            gallery.append((tensor_to_pil(imgs_after[i]), f"#{i+1} After RL (D={s_after[i]:.2f})"))
        info = (
            f"**Category:** `{category}` | **Mean Realism Score `D(x, y)`:** "
            f"Before RL = `{s_before.mean():.3f}` → After RL = **`{s_after.mean():.3f}`**"
        )
        return gallery, info

    if model_choice == "Conditional GAN + RL Policy":
        if MODELS.rl_policy is None:
            return [], "❌ `rl_latent_policy.pt` not found in `checkpoints/`."
        dist = MODELS.rl_policy.get_distribution(z, labels)
        z_used = MODELS.rl_policy.apply_action(z, dist.mean * float(rl_strength))
        tag = f"cGAN + RL Policy (strength={rl_strength:.1f})"
    else:
        z_used = z
        tag = "Conditional GAN (cGAN)"

    imgs = MODELS.cgan_G(z_used, labels)
    scores = torch.sigmoid(MODELS.cgan_D(imgs, labels)).cpu().numpy()
    gallery = [(tensor_to_pil(img), f"Logo #{i+1} | D={s:.2f}") for i, (img, s) in enumerate(zip(imgs, scores))]
    info = f"**Model:** {tag} | **Category:** `{category}` | **Mean Discriminator Realism:** `{scores.mean():.3f}`"
    return gallery, info


def run_live_xai(category: str, seed: int, use_rl: bool):
    if MODELS.cgan_G is None or MODELS.cgan_D is None:
        return None, None, None, "❌ Load `cgan_latest.pt` into `checkpoints/` first."

    torch.manual_seed(int(seed))
    cls_id = LABEL_MAP[category]
    z = torch.randn(1, LATENT_DIM, device=DEVICE)
    lbl = torch.tensor([cls_id], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        if use_rl and MODELS.rl_policy is not None:
            z = MODELS.rl_policy.refine_deterministic(z, lbl)
        img_t = MODELS.cgan_G(z, lbl)[0]

    # 1. Grad-CAM (XAI #1 — Gradient-based)
    acts, grads = [], []
    h1 = MODELS.cgan_D.gradcam_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = MODELS.cgan_D.gradcam_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    MODELS.cgan_D.zero_grad()
    inp = img_t.unsqueeze(0).to(DEVICE).detach().requires_grad_(True)
    logit = MODELS.cgan_D(inp, lbl)
    base_prob = torch.sigmoid(logit).item()
    logit.backward()
    h1.remove()
    h2.remove()

    weights = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts[0]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # 2. Occlusion Sensitivity (XAI #5 — Perturbation-based)
    patch_size, stride = 8, 4
    occ_batch, coords = [], []
    with torch.no_grad():
        base_b = img_t.unsqueeze(0).to(DEVICE)
        for y in range(0, IMAGE_SIZE - patch_size + 1, stride):
            for x in range(0, IMAGE_SIZE - patch_size + 1, stride):
                occ = base_b.clone()
                occ[:, :, y : y + patch_size, x : x + patch_size] = 0.0
                occ_batch.append(occ)
                coords.append((y, x))
        occ_probs = torch.sigmoid(MODELS.cgan_D(torch.cat(occ_batch, dim=0), lbl.repeat(len(coords)))).cpu().numpy()

    occ_map = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    counts = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for (y, x), p in zip(coords, occ_probs):
        occ_map[y : y + patch_size, x : x + patch_size] += max(0.0, base_prob - float(p))
        counts[y : y + patch_size, x : x + patch_size] += 1.0
    occ_map /= np.maximum(counts, 1.0)
    occ_map = (occ_map - occ_map.min()) / (occ_map.max() - occ_map.min() + 1e-8)

    corr = float(np.corrcoef(cam.flatten(), occ_map.flatten())[0, 1])
    clean_img = tensor_to_pil(img_t)
    gradcam_img = overlay_heatmap(img_t, cam, cmap_name="jet", alpha=0.45)
    occ_img = overlay_heatmap(img_t, occ_map, cmap_name="inferno", alpha=0.55)
    mode = "cGAN + RL Policy" if (use_rl and MODELS.rl_policy is not None) else "cGAN"
    summary = (
        f"**Model:** {mode} | **Category:** `{category}` | "
        f"**Discriminator Realism `D(x, y)`:** `{base_prob:.3f}` | "
        f"**Spatial Correlation `r(Grad-CAM, Occlusion)`:** `{corr:.2f}`"
    )
    return clean_img, gradcam_img, occ_img, summary


@torch.no_grad()
def run_slerp_walk(category: str, seed_a: int, seed_b: int, steps: int = 7):
    if MODELS.cgan_G is None:
        return []
    cls_id = LABEL_MAP[category]
    lbl = torch.tensor([cls_id], dtype=torch.long, device=DEVICE)
    torch.manual_seed(int(seed_a))
    z1 = torch.randn(1, LATENT_DIM, device=DEVICE)
    torch.manual_seed(int(seed_b))
    z2 = torch.randn(1, LATENT_DIM, device=DEVICE)

    z1_n = F.normalize(z1, dim=-1)
    z2_n = F.normalize(z2, dim=-1)
    omega = torch.acos((z1_n * z2_n).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999))
    sin_o = torch.sin(omega)

    out = []
    for t in np.linspace(0.0, 1.0, int(steps)):
        zt = (torch.sin((1.0 - t) * omega) / sin_o) * z1 + (torch.sin(t * omega) / sin_o) * z2
        img = MODELS.cgan_G(zt, lbl)[0]
        out.append((tensor_to_pil(img, upscale=192), f"t = {t:.2f}"))
    return out


def load_dashboard_figures() -> List[Tuple[str, str]]:
    candidates = [
        ("cgan_generated_grid.png", "Model 1: Conditional GAN"),
        ("bigan_generated_grid.png", "Model 2: BiGAN"),
        ("rl_reward_curve.png", "Phase 3 RL: Reward Progression"),
        ("rl_before_after_comparison.png", "Phase 3 RL: Before vs. After RL"),
        ("cgan_xai_gradcam.png", "XAI #1: Discriminator Grad-CAM"),
        ("cgan_latent_walk.png", "XAI #2: SLERP Latent Space Walk"),
        ("bigan_xai_tsne.png", "XAI #3: BiGAN t-SNE Latent Space"),
        ("xai5_occlusion_vs_gradcam.png", "XAI #5: Occlusion vs. Grad-CAM"),
    ]
    return [(str(FIGURES_DIR / fn), title) for fn, title in candidates if (FIGURES_DIR / fn).exists()]


def build_ui() -> gr.Blocks:
    status_md = "\n".join(f"- {line}" for line in MODELS.status_lines)

    with gr.Blocks(title="Brand Logo Generative AI Studio") as demo:
        gr.Markdown(
            "# 🎨 Brand Logo Generative AI Studio (Phase 3)\n"
            "Generate minimalist brand logos, compare **cGAN vs. RL-Refined cGAN**, "
            "and inspect live **Explainable AI (Grad-CAM, Occlusion Sensitivity & SLERP Walk)**."
        )

        with gr.Accordion("Runtime & Loaded Models Status", open=False):
            gr.Markdown(f"**Device:** `{DEVICE}` | **Checkpoints:** `{CHECKPOINTS_DIR}`\n\n{status_md}")

        with gr.Tab("1. Generate & Compare (RL Bonus)"):
            gr.Markdown(
                "**How to use:** Pick a model (try **Compare: cGAN vs. cGAN + RL** to see the RL improvement side-by-side!), "
                "choose a category (`circle_round` and `square_cube` have the cleanest results), and click **Generate**."
            )
            with gr.Row():
                with gr.Column(scale=1, min_width=280):
                    model_dd = gr.Dropdown(
                        choices=[
                            "Compare: cGAN vs. cGAN + RL (Same Seeds)",
                            "Conditional GAN + RL Policy",
                            "Conditional GAN (cGAN)",
                            "BiGAN (Unconditional)",
                        ],
                        value="Compare: cGAN vs. cGAN + RL (Same Seeds)" if MODELS.rl_policy else "Conditional GAN (cGAN)",
                        label="Mode / Model",
                    )
                    cat_dd = gr.Dropdown(choices=CATEGORY_NAMES, value="circle_round", label="Brand Logo Category")
                    num_sl = gr.Slider(1, 4, value=4, step=1, label="Number of Seeds")
                    seed_num = gr.Number(value=42, precision=0, label="Random Seed")
                    rl_sl = gr.Slider(0.0, 1.5, value=1.0, step=0.1, label="RL Refinement Strength")
                    gen_btn = gr.Button("✨ Generate Logos", variant="primary")
                with gr.Column(scale=2):
                    gen_gallery = gr.Gallery(label="Generated Brand Logos (64×64 Upscaled)", columns=4, object_fit="contain", height=400)
                    gen_info = gr.Markdown()

            gen_btn.click(
                fn=generate_logos,
                inputs=[model_dd, cat_dd, num_sl, seed_num, rl_sl],
                outputs=[gen_gallery, gen_info],
            )

        with gr.Tab("2. Live XAI Inspector"):
            gr.Markdown(
                "**How to use:** Click **Explain Logo** to see *where* the Discriminator focuses using two complementary XAI methods: "
                "**Grad-CAM** (gradient-based) and **Occlusion Sensitivity** (perturbation-based)."
            )
            with gr.Row():
                xai_cat = gr.Dropdown(choices=CATEGORY_NAMES, value="circle_round", label="Category")
                xai_seed = gr.Number(value=42, precision=0, label="Seed")
                xai_rl = gr.Checkbox(value=True if MODELS.rl_policy else False, label="Use RL Policy Refinement")
                xai_btn = gr.Button("🔍 Explain Logo", variant="primary")
            with gr.Row():
                xai_clean = gr.Image(label="Generated Logo", height=270)
                xai_gcam = gr.Image(label="XAI #1: Grad-CAM Heatmap", height=270)
                xai_occ = gr.Image(label="XAI #5: Occlusion Sensitivity", height=270)
            xai_summary = gr.Markdown()
            xai_btn.click(fn=run_live_xai, inputs=[xai_cat, xai_seed, xai_rl], outputs=[xai_clean, xai_gcam, xai_occ, xai_summary])

            gr.Markdown("---\n### XAI #2: Live Walking on the Latent Space (SLERP)")
            with gr.Row():
                walk_cat = gr.Dropdown(choices=CATEGORY_NAMES, value="square_cube", label="Category")
                seed_a = gr.Number(value=10, precision=0, label="Seed A")
                seed_b = gr.Number(value=99, precision=0, label="Seed B")
                walk_btn = gr.Button("🌊 Run SLERP Walk")
            walk_gallery = gr.Gallery(label="Smooth Latent Space Interpolation", columns=7, object_fit="contain", height=210)
            walk_btn.click(fn=run_slerp_walk, inputs=[walk_cat, seed_a, seed_b], outputs=[walk_gallery])

        with gr.Tab("3. Model Comparison Dashboard"):
            gr.Markdown(
                "### Quantitative Evaluation on Shared Test Set (`679` Brand Logos)\n"
                "| Model | FID (↓) | Inception Score (↑) | KID (↓) | Notes |\n"
                "| :--- | :---: | :---: | :---: | :--- |\n"
                "| **Model 1: Conditional GAN (cGAN)** | `223.26` | `3.11 ± 0.23` | `0.1293 ± 0.0088` | Baseline 64×64 cGAN |\n"
                "| **Phase 3 Bonus: cGAN + RL Policy** | **`207.11`** | `2.91 ± 0.21` | **`0.1026 ± 0.0057`** | **-16.15 FID, -20.6% KID, ~2× Realism** |\n"
                "| **Model 2: BiGAN** | **`149.76`** | **`3.46 ± 0.35`** | **`0.0801 ± 0.0066`** | Best GAN diversity |\n"
                "| **Model 3: Stable Diffusion + LoRA** | *(Pending Cell 19)* | *(Pending)* | *(Pending)* | 512×512 Text-to-Image |"
            )
            gr.Gallery(value=load_dashboard_figures(), label="Experimental & XAI Figures", columns=3, object_fit="contain", height=520)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = build_ui()
    app.launch(share=(args.share or IN_COLAB), server_port=args.port, theme=gr.themes.Soft())
