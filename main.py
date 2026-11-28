from pathlib import Path

import torch
import torchvision
from torchvision import transforms

from sklearn.model_selection import train_test_split
from torch.utils.data import random_split, Subset
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "data" / "wool_pipes_dataset"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class WoolInsulationPipesDataset(torchvision.datasets.ImageFolder):

    def find_classes(self, directory):
        return ["good", "defect"], {"good": 0, "defect": 1}


if __name__ == "__main__":

    convert_to_tensor = torchvision.transforms.ToTensor()
    dataset = WoolInsulationPipesDataset(root=DATASET_DIR, transform=convert_to_tensor)

    train_indices, val_indices = train_test_split(range(len(dataset)), test_size=0.2, random_state=42, stratify=dataset.targets)
    train_dataset, val_dataset = Subset(dataset, train_indices), Subset(dataset, val_indices)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

    images, labels = next(iter(train_loader))

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].permute(1, 2, 0))
        ax.set_title(dataset.classes[labels[i].item()])
        ax.axis("off")

    plt.tight_layout()
    plt.show()