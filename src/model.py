import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB4BinaryClassifier(nn.Module):
    """
    Baseline binary classifier using EfficientNet-B4.

    Output:
        logits of shape [B]
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.4):
        super().__init__()

        if pretrained:
            weights = models.EfficientNet_B4_Weights.DEFAULT
        else:
            weights = None

        backbone = models.efficientnet_b4(weights=weights)

        in_features = backbone.classifier[1].in_features

        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )

        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)          # [B, 1]
        logits = logits.squeeze(1)         # [B]
        return logits


def build_model(
    model_name: str = "efficientnet_b4",
    pretrained: bool = True,
    dropout: float = 0.4,
) -> nn.Module:
    model_name = model_name.lower()

    if model_name == "efficientnet_b4":
        return EfficientNetB4BinaryClassifier(
            pretrained=pretrained,
            dropout=dropout,
        )

    raise ValueError(f"Unsupported model_name: {model_name}")