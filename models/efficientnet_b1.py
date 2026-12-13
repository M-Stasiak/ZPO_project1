from torch import nn
from torchvision import models


def create_efficientnet_b1(num_classes: int = 2, pretrained: bool = False):

    weights = models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
    efficientnet_b1 = models.efficientnet_b1(weights=weights)
    efficientnet_b1.classifier[1] = nn.Linear(efficientnet_b1.classifier[1].in_features, num_classes)

    return efficientnet_b1