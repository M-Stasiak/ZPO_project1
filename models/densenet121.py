from torch import nn
from torchvision import models


def create_densenet121(num_classes: int = 2, pretrained: bool = False):
    
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    densenet121 = models.densenet121(weights=weights)
    densenet121.classifier = nn.Linear(densenet121.classifier.in_features, num_classes)

    return densenet121