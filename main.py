from pathlib import Path

import torch
import torch.nn as nn
import torchvision
import lightning as L
# from torchvision import transforms

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR / "data" / "wool_pipes_dataset"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class WoolInsulationPipesDataset(torchvision.datasets.ImageFolder):

    def find_classes(self, directory):
        return ["good", "defect"], {"good": 0, "defect": 1}


class LitClassifier(L.LightningModule):
    def __init__(self, model: nn.Module, learning_rate: float = 1e-3):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch

        y_hat = self(x)
        loss = self.loss(y_hat, y)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch

        y_hat = self.model(x)
        loss = self.loss(y_hat, y)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        return optimizer


class BasicCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, num_classes)
        )

    def forward(self, x):
        return self.layers(x)

if __name__ == "__main__":

    convert_to_tensor = torchvision.transforms.ToTensor()
    dataset = WoolInsulationPipesDataset(root=DATASET_DIR, transform=convert_to_tensor)

    train_indices, val_indices = train_test_split(range(len(dataset)), test_size=0.2, random_state=42, stratify=dataset.targets)
    train_dataset, val_dataset = Subset(dataset, train_indices), Subset(dataset, val_indices)

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

    # torch.set_float32_matmul_precision("high")

    cnn = BasicCNN(num_classes=2)
    model = LitClassifier(cnn, learning_rate=1e-3)
    trainer = L.Trainer(max_epochs=10, accelerator="auto", devices=1)
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    trainer.validate(model=model, dataloaders=val_dataloader)

    # images, labels = next(iter(train_loader))

    # fig, axes = plt.subplots(4, 8, figsize=(16, 8))

    # for i, ax in enumerate(axes.flat):
    #     ax.imshow(images[i].permute(1, 2, 0))
    #     ax.set_title(dataset.classes[labels[i].item()])
    #     ax.axis("off")

    # plt.tight_layout()
    # plt.show()