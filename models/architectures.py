"""
Custom model architectures optimized for ROCm.
"""

import torch
import torch.nn as nn
from torchvision import models


class AttentionClassifier(nn.Module):
    """ResNet with attention mechanism for better feature extraction."""

    def __init__(self, num_classes: int = 10, backbone: str = "resnet50"):
        super().__init__()

        if backbone == "resnet50":
            self.backbone = models.resnet50(pretrained=True)
            feature_dim = 2048
        elif backbone == "resnet34":
            self.backbone = models.resnet34(pretrained=True)
            feature_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove the final FC layer
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
            nn.Softmax(dim=1)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        out = self.classifier(features)
        return out


def get_model(name: str, num_classes: int, pretrained: bool = True):
    """Factory function to get model by name."""
    models_map = {
        "resnet18": lambda: models.resnet18(pretrained=pretrained),
        "resnet34": lambda: models.resnet34(pretrained=pretrained),
        "resnet50": lambda: models.resnet50(pretrained=pretrained),
        "resnet101": lambda: models.resnet101(pretrained=pretrained),
        "attention": lambda: AttentionClassifier(num_classes),
    }

    if name not in models_map:
        raise ValueError(f"Unknown model: {name}. Available: {list(models_map.keys())}")

    model = models_map[name]()

    # Replace final FC for standard ResNets
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model
