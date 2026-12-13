import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def plot_metrics(log_dir, output_dir):
    metrics_path = Path(log_dir) / "metrics.csv"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    def get_metric(name):
        values = {}
        for row in rows:
            if row.get(name) and row.get("epoch"):
                epoch = int(row["epoch"]) + 1
                values.setdefault(epoch, float(row[name]))
        return sorted(values.items())

    f1 = get_metric("val_f1")
    if not f1: raise ValueError("No val_f1 in metrics.csv")
    best_epoch, best_f1 = max(f1, key=lambda point: point[1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    def plot_metric(ax, name, label):
        points = get_metric(name)
        if points:
            epochs, values = zip(*points)
            ax.plot(epochs, values, label=label)

    plot_metric(axes[0], "train_loss", "Train loss")
    plot_metric(axes[0], "val_loss", "Validation loss")
    axes[0].set_title("Krzywe uczenia")
    axes[0].set_ylabel("Loss")

    for name, label in [
        ("val_accuracy", "Accuracy"),
        ("val_precision", "Precision"),
        ("val_recall", "Recall"),
        ("val_f1", "F1-score"),
    ]:
        plot_metric(axes[1], name, label)

    axes[1].set_title(f"Metryki walidacyjne (najlepszy F1 = {best_f1:.4f})")
    axes[1].set_ylabel("Wartość metryki")
    axes[1].set_ylim(0, 1.05)
    axes[1].scatter(best_epoch, best_f1, zorder=5, color="black")

    for ax in axes:
        ax.axvline(best_epoch, linestyle="--", color="gray", label=f"Najlepsza epoka: {best_epoch}")
        ax.set_xlabel("Epoka")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrix(model, dataloader, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    device = next(model.parameters()).device
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in dataloader:
            logits = model(x.to(device))
            predictions = logits.argmax(dim=1)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Poprawny", "Wadliwy"])

    fig, ax = plt.subplots(figsize=(5, 4))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Macierz pomyłek – zbiór walidacyjny")
    ax.set_xlabel("Klasa przewidywana")
    ax.set_ylabel("Klasa rzeczywista")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

