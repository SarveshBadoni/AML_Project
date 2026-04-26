import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DeconvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FaceAutoEncoder(nn.Module):
    """
    Lightweight convolutional autoencoder for cropped face reconstruction.

    Input size expected: 3 x 224 x 224
    Output size: same as input
    """

    def __init__(self, latent_channels: int = 512):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBlock(3, 32, stride=1),      # 224
            ConvBlock(32, 64, stride=2),     # 112
            ConvBlock(64, 128, stride=2),    # 56
            ConvBlock(128, 256, stride=2),   # 28
            ConvBlock(256, latent_channels, stride=2),  # 14
            ConvBlock(latent_channels, latent_channels, stride=1),
        )

        self.decoder = nn.Sequential(
            DeconvBlock(latent_channels, 256),  # 28
            DeconvBlock(256, 128),              # 56
            DeconvBlock(128, 64),               # 112
            DeconvBlock(64, 32),                # 224
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out