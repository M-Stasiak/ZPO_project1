from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MEAN, STD


def get_last_conv_layer(model):
    for layer in reversed(list(model.modules())):
        if isinstance(layer, nn.Conv2d): return layer
    raise ValueError("The model has no Conv2d layer")


def generate_grad_cam(model, image, target_layer, class_idx):
    activations = None

    def save_activations(module, inputs, output):
        nonlocal activations
        activations = output

    handle = target_layer.register_forward_hook(save_activations)
    device = next(model.parameters()).device

    try:
        with torch.enable_grad():
            x = image.unsqueeze(0).to(device).detach().requires_grad_(True)
            logits = model(x)
            score = logits[0, class_idx]

            gradients = torch.autograd.grad(score, activations)[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0].detach().cpu()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            return cam.numpy()
    finally:
        handle.remove()


def denormalize(image):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    image = image.detach().cpu() * std + mean
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def plot_qualitative_panel(model, dataloader, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device
    target_layer = get_last_conv_layer(model)

    class_names = ["Poprawny", "Wadliwy"]
    cases = {
        (0, 0): "TN",
        (0, 1): "FP",
        (1, 0): "FN",
        (1, 1): "TP",
    }
    examples = {}

    with torch.no_grad():
        for x, y in dataloader:
            probabilities = torch.softmax(model(x.to(device)), dim=1)
            confidences, predictions = probabilities.max(dim=1)

            for image, label, prediction, confidence in zip(x, y, predictions, confidences):
                key = (int(label.item()), int(prediction.item()))
                if key not in examples:
                    examples[key] = (image.cpu(), float(confidence.item()))

            if len(examples) == len(cases): break

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))

    for column, (key, case) in enumerate(cases.items()):
        top, bottom = axes[0, column], axes[1, column]
        top.axis("off")
        bottom.axis("off")

        if key not in examples:
            top.set_title(case)
            top.text(0.5, 0.5, "Brak przykładu", ha="center", va="center", transform=top.transAxes)
            continue

        true_label, prediction = key
        image, confidence = examples[key]
        rgb = denormalize(image)
        cam = generate_grad_cam(model, image, target_layer, prediction)

        top.imshow(rgb)
        top.set_title(
            f"{case}: Rzeczywisty: {class_names[true_label]}\n"
            f"Predykcja: {class_names[prediction]} ({confidence:.1%})"
        )
        bottom.imshow(rgb)
        bottom.imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        bottom.set_title(f"Grad-CAM: {class_names[prediction]}")

    fig.tight_layout()
    fig.savefig(output_dir / "qualitative_panel.png", dpi=200)
    plt.close(fig)
