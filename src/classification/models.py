"""Create a torchvision model with a new multilabel classification head."""
from __future__ import annotations

from torch import nn
from torchvision import models

MODEL_NAMES = ("resnet50", "efficientnet_b0", "convnext_tiny")


def classifier_head(model: nn.Module, model_name: str) -> nn.Module:
    if model_name == "resnet50":
        return model.fc
    if model_name in ("efficientnet_b0", "convnext_tiny"):
        return model.classifier
    raise ValueError(f"Unknown model: {model_name}")


def create_model(model_name: str, num_classes: int, pretrained: bool = True,
                 freeze_backbone: bool = False) -> nn.Module:
    if model_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif model_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Choose one of {MODEL_NAMES}")

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in classifier_head(model, model_name).parameters():
            p.requires_grad_(True)
    return model
