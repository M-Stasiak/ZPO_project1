from torch import nn
from torchvision import models


def create_mobilenet_v3_large(num_classes: int = 2, pretrained: bool = False):

    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    mobilenet_v3_large = models.mobilenet_v3_large(weights=weights)
    mobilenet_v3_large.classifier[3] = nn.Linear(mobilenet_v3_large.classifier[3].in_features, num_classes)

    return mobilenet_v3_large