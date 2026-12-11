from pathlib import Path

import torch
import torchvision
import lightning as L

import matplotlib.pyplot as plt

from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import transforms

from config import (PROJECT_DIR, DATASET_DIR, ACCELERATOR, BATCH_SIZE, EPOCHS, LEARNING_RATE, RANDOM_SEED, VAL_SIZE, CLASS_WEIGHTS)
from dataset import WoolInsulationPipesDataset
from lit_classifier import LitClassifier
from models.basic_cnn import BasicCNN

if __name__ == "__main__":

    L.seed_everything(RANDOM_SEED)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = WoolInsulationPipesDataset(root=DATASET_DIR, transform=train_transform)
    val_dataset = WoolInsulationPipesDataset(root=DATASET_DIR, transform=val_transform)

    train_indices, val_indices = train_test_split(range(len(train_dataset)), test_size=VAL_SIZE, random_state=RANDOM_SEED, stratify=train_dataset.targets)
    train_dataset, val_dataset = Subset(train_dataset, train_indices), Subset(val_dataset, val_indices)

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # torch.set_float32_matmul_precision("high")

    # early_stopping = EarlyStopping(monitor="val_f1", mode="max", patience=20)
    checkpoint = ModelCheckpoint(monitor="val_f1", mode="max", save_top_k=1)

    cnn = BasicCNN(num_classes=2)
    model = LitClassifier(cnn, learning_rate=LEARNING_RATE, class_weights=CLASS_WEIGHTS)
    trainer = L.Trainer(max_epochs=EPOCHS, accelerator=ACCELERATOR, devices=1, callbacks=[checkpoint], log_every_n_steps=1)

    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    trainer.validate(model=model, dataloaders=val_dataloader, ckpt_path="best")

    print("Best model:", checkpoint.best_model_path)
    print("Best F1:", checkpoint.best_model_score)