from torch import nn
from torchvision import models


def create_efficientnet_b0(num_classes: int = 2, pretrained: bool = False):

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    efficientnet_b0 = models.efficientnet_b0(weights=weights)
    efficientnet_b0.classifier[1] = nn.Linear(efficientnet_b0.classifier[1].in_features, num_classes)

    return efficientnet_b0