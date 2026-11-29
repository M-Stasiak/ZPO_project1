import torch
import torch.nn as nn
import lightning as L
import torchmetrics


class LitClassifier(L.LightningModule):
    def __init__(self, model: nn.Module, learning_rate: float = 1e-3, class_weights: list[float] | None = None):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])

        self.model = model

        weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        self.loss = nn.CrossEntropyLoss(weight=weights)
        self.val_loss = nn.CrossEntropyLoss()

        self.val_accuracy = torchmetrics.Accuracy(task="binary")
        self.val_precision = torchmetrics.Precision(task="binary")
        self.val_recall = torchmetrics.Recall(task="binary")
        self.val_f1 = torchmetrics.F1Score(task="binary")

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

        y_hat = self(x)
        loss = self.val_loss(y_hat, y)

        preds = torch.argmax(y_hat, dim=1)
        self.val_accuracy.update(preds, y)
        self.val_precision.update(preds, y)
        self.val_recall.update(preds, y)
        self.val_f1.update(preds, y)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_accuracy", self.val_accuracy, prog_bar=True)
        self.log("val_precision", self.val_precision, prog_bar=True)
        self.log("val_recall", self.val_recall, prog_bar=True)
        self.log("val_f1", self.val_f1, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        return optimizer