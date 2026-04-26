from pathlib import Path
from typing import Optional, Dict

import torch
import torch.nn as nn
from torchvision import models

from src.frequency_utils import rgb_to_fft_magnitude, rgb_to_high_frequency_fft


class FrequencyBranch(nn.Module):
    """
    Lightweight CNN for FFT magnitude maps.

    We keep this branch small because the RGB branch already uses EfficientNet-B4.
    This makes the frequency novelty practical on RTX 3060 12 GB.
    """

    def __init__(self, out_dim: int = 256):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),

            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),

            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, freq: torch.Tensor) -> torch.Tensor:
        x = self.features(freq)
        x = torch.flatten(x, 1)
        return x


class FrequencyAwareEfficientNetB4(nn.Module):
    """
    RGB + FFT frequency-aware binary classifier.

    RGB branch:
        EfficientNet-B4 feature extractor.

    Frequency branch:
        Lightweight CNN over FFT log-magnitude maps.

    Fusion:
        concat([rgb_feature, frequency_feature]) -> classifier.

    Output:
        logits: [B]
    """

    def __init__(
        self,
        pretrained_backbone: bool = True,
        freq_dim: int = 256,
        dropout: float = 0.4,
        frequency_mode: str = "fft",
    ):
        super().__init__()

        if frequency_mode not in ["fft", "high_fft"]:
            raise ValueError(
                f"frequency_mode must be either 'fft' or 'high_fft', got {frequency_mode}"
            )

        self.frequency_mode = frequency_mode

        if pretrained_backbone:
            weights = models.EfficientNet_B4_Weights.DEFAULT
        else:
            weights = None

        efficientnet = models.efficientnet_b4(weights=weights)

        self.rgb_features = efficientnet.features
        self.rgb_pool = nn.AdaptiveAvgPool2d(1)
        self.rgb_dim = efficientnet.classifier[1].in_features

        self.freq_branch = FrequencyBranch(out_dim=freq_dim)

        fusion_dim = self.rgb_dim + freq_dim

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fusion_dim, 512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 1),
        )

    def compute_frequency(self, images: torch.Tensor) -> torch.Tensor:
        if self.frequency_mode == "fft":
            return rgb_to_fft_magnitude(images)
        elif self.frequency_mode == "high_fft":
            return rgb_to_high_frequency_fft(images, keep_ratio=0.25)
        else:
            raise RuntimeError(f"Unsupported frequency_mode: {self.frequency_mode}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        rgb_feat = self.rgb_features(images)
        rgb_feat = self.rgb_pool(rgb_feat)
        rgb_feat = torch.flatten(rgb_feat, 1)

        freq = self.compute_frequency(images)
        freq_feat = self.freq_branch(freq)

        fused = torch.cat([rgb_feat, freq_feat], dim=1)
        logits = self.classifier(fused).squeeze(1)

        return logits


def build_frequency_model(
    pretrained_backbone: bool = True,
    freq_dim: int = 256,
    dropout: float = 0.4,
    frequency_mode: str = "fft",
) -> FrequencyAwareEfficientNetB4:
    return FrequencyAwareEfficientNetB4(
        pretrained_backbone=pretrained_backbone,
        freq_dim=freq_dim,
        dropout=dropout,
        frequency_mode=frequency_mode,
    )


def load_rgb_branch_from_baseline(
    model: FrequencyAwareEfficientNetB4,
    baseline_ckpt_path: Path,
    device: str = "cpu",
) -> Dict[str, int]:
    """
    Best-effort loading of RGB EfficientNet feature weights from a baseline checkpoint.

    This does not require classifier compatibility. It only tries to load matching
    RGB feature tensors.

    It is safe if your baseline model naming differs; unmatched keys are skipped.
    """
    if not baseline_ckpt_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_ckpt_path}")

    ckpt = torch.load(baseline_ckpt_path, map_location=device)

    if "model_state_dict" not in ckpt:
        raise KeyError(f"'model_state_dict' not found in {baseline_ckpt_path}")

    src_state = ckpt["model_state_dict"]
    dst_state = model.state_dict()

    matched = {}
    skipped = 0

    candidate_prefixes = [
        ("backbone.features.", "rgb_features."),
        ("features.", "rgb_features."),
        ("model.features.", "rgb_features."),
        ("rgb_features.", "rgb_features."),
    ]

    for src_key, src_value in src_state.items():
        loaded = False

        for old_prefix, new_prefix in candidate_prefixes:
            if src_key.startswith(old_prefix):
                dst_key = new_prefix + src_key[len(old_prefix):]

                if dst_key in dst_state and dst_state[dst_key].shape == src_value.shape:
                    matched[dst_key] = src_value
                    loaded = True
                    break

        if not loaded:
            skipped += 1

    dst_state.update(matched)
    model.load_state_dict(dst_state)

    return {
        "matched": len(matched),
        "skipped": skipped,
    }