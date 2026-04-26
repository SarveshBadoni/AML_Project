from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class EfficientNetB4Backbone4Stages(nn.Module):
    """
    Same stage split used during AFFS initialization and AFFS training.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        if pretrained:
            weights = models.EfficientNet_B4_Weights.DEFAULT
        else:
            weights = None

        backbone = models.efficientnet_b4(weights=weights)

        self.stem_and_stage1 = nn.Sequential(*backbone.features[:3])
        self.stage2 = nn.Sequential(*backbone.features[3:5])
        self.stage3 = nn.Sequential(*backbone.features[5:7])
        self.stage4 = nn.Sequential(*backbone.features[7:9])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stem_and_stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class AFFSFeatureSelector(nn.Module):
    """
    Selects precomputed channel indices from each stage.
    """

    def __init__(self, selected_indices: Dict[str, torch.Tensor]):
        super().__init__()

        for layer_name, idx in selected_indices.items():
            self.register_buffer(f"{layer_name}_idx", idx.long())

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        selected = []
        for i, feat in enumerate(features):
            idx = getattr(self, f"layer_{i+1}_idx")
            selected.append(feat[:, idx, :, :])
        return selected


class FPNFusion(nn.Module):
    """
    Simple FPN-style fusion:
    - project each stage to a common width
    - upsample all to the highest spatial resolution among selected stages
    - sum and smooth
    """

    def __init__(self, in_channels_list: List[int], fpn_dim: int = 128):
        super().__init__()

        self.proj = nn.ModuleList([
            nn.Conv2d(in_ch, fpn_dim, kernel_size=1)
            for in_ch in in_channels_list
        ])

        self.smooth = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        projected = [proj(feat) for proj, feat in zip(self.proj, features)]

        target_h, target_w = projected[0].shape[-2:]
        resized = [
            F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            if feat.shape[-2:] != (target_h, target_w) else feat
            for feat in projected
        ]

        fused = resized[0]
        for feat in resized[1:]:
            fused = fused + feat

        fused = self.smooth(fused)
        return fused


class AFFSRCRBinaryClassifier(nn.Module):
    """
    EfficientNet-B4 + AFFS channel selection + FPN fusion + binary classifier.

    Returns:
      logits: [B]
      fused_feature: [B, fpn_dim, H, W]

    The fused feature is what RCR will regularize.
    """

    def __init__(
        self,
        selected_indices: Dict[str, torch.Tensor],
        pretrained_backbone: bool = True,
        fpn_dim: int = 128,
        dropout: float = 0.4,
    ):
        super().__init__()

        self.backbone = EfficientNetB4Backbone4Stages(pretrained=pretrained_backbone)
        self.selector = AFFSFeatureSelector(selected_indices)

        in_channels_list = [
            int(selected_indices["layer_1"].numel()),
            int(selected_indices["layer_2"].numel()),
            int(selected_indices["layer_3"].numel()),
            int(selected_indices["layer_4"].numel()),
        ]

        self.fpn = FPNFusion(
            in_channels_list=in_channels_list,
            fpn_dim=fpn_dim,
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(fpn_dim, 1),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        feats = self.selector(feats)
        fused = self.fpn(feats)
        return fused

    def forward(self, x: torch.Tensor):
        fused = self.forward_features(x)
        logits = self.head(fused).squeeze(1)
        return logits, fused


def load_affs_indices(indices_path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(indices_path, map_location="cpu")
    return payload


def build_affs_rcr_model(
    indices_path: Path,
    pretrained_backbone: bool = True,
    fpn_dim: int = 128,
    dropout: float = 0.4,
) -> nn.Module:
    selected_indices = load_affs_indices(indices_path)
    model = AFFSRCRBinaryClassifier(
        selected_indices=selected_indices,
        pretrained_backbone=pretrained_backbone,
        fpn_dim=fpn_dim,
        dropout=dropout,
    )
    return model