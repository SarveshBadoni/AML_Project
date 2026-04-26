from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB4FeatureExtractor(nn.Module):
    """
    Returns 4 feature stages for AFFS/FPN construction.

    We split EfficientNet-B4 features into 4 progressively deeper blocks.
    This is our implementation mapping for the paper's 2nd/3rd/4th/5th layers.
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


def normalize_and_resize_feature_map(
    feature_map_2d: torch.Tensor,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """
    feature_map_2d: [H, W]
    Returns normalized + resized tensor [out_h, out_w]
    """
    x = feature_map_2d.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    x = torch.nn.functional.interpolate(
        x,
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
    )
    x = x.squeeze(0).squeeze(0)

    x_min = x.min()
    x_max = x.max()
    if (x_max - x_min) > 1e-6:
        x = (x - x_min) / (x_max - x_min)
    else:
        x = torch.zeros_like(x)

    return x


@torch.no_grad()
def compute_affs_channel_scores_for_layer(
    real_feats: torch.Tensor,
    fake_feats: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    """
    Compute AFFS scores for one layer.

    Inputs:
      real_feats: [B, C, H, W]
      fake_feats: [B, C, H, W]
      masks:      [B, 1, HM, WM] in [0,1]

    Returns:
      scores: [C]  (lower is better)
    """
    b, c, _, _ = real_feats.shape
    _, _, hm, wm = masks.shape

    scores = []

    for k in range(c):
        per_sample_losses = []

        for n in range(b):
            diff_map = real_feats[n, k] - fake_feats[n, k]
            diff_map = normalize_and_resize_feature_map(diff_map, hm, wm)

            mask_map = masks[n, 0]
            loss = torch.mean((diff_map - mask_map) ** 2)
            per_sample_losses.append(loss)

        channel_score = torch.stack(per_sample_losses).mean()
        scores.append(channel_score)

    scores = torch.stack(scores)  # [C]
    return scores


def select_top_channels(
    scores: torch.Tensor,
    top_m: int,
) -> torch.Tensor:
    """
    Lower score is better.
    Returns selected channel indices sorted by score ascending.
    """
    top_m = min(top_m, scores.numel())
    indices = torch.argsort(scores, descending=False)[:top_m]
    return indices


def load_mask_as_tensor(mask_path: Path) -> torch.Tensor:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    mask = mask.astype(np.float32) / 255.0
    mask = torch.from_numpy(mask).unsqueeze(0)  # [1,H,W]
    return mask


def save_affs_indices(
    save_path: Path,
    selected_indices: Dict[str, torch.Tensor],
):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.cpu() for k, v in selected_indices.items()}
    torch.save(payload, save_path)


def load_affs_indices(save_path: Path) -> Dict[str, torch.Tensor]:
    return torch.load(save_path, map_location="cpu")