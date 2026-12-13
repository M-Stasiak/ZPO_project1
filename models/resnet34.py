from torch import nn
from torchvision import models


def create_resnet34(num_classes: int = 2, pretrained: bool = False):

    weights = models.ResNet34_Weights.DEFAULT if pretrained else None
    resnet34 = models.resnet34(weights=weights)
    resnet34.fc = nn.Linear(resnet34.fc.in_features, num_classes)

    return resnet34