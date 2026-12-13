from torch import nn
from torchvision import models


def create_resnet18(num_classes: int = 2, pretrained: bool = False):
    
    weights = (models.ResNet18_Weights.DEFAULT if pretrained else None)
    resnet18 = models.resnet18(weights=weights)
    resnet18.fc = nn.Linear(resnet18.fc.in_features, num_classes)

    return resnet18