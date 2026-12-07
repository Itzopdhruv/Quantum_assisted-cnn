"""Classical 3D building blocks of the QA-CNN encoder and decoder."""

from typing import Tuple

import torch
import torch.nn as nn


class ChannelAttention3D(nn.Module):
    """Squeeze-and-excitation style channel attention for 3D feature maps.

    ``ChannelAttention(x) = sigmoid(MLP(GlobalAvgPool3D(x))) * x``
    """

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        weights = self.mlp(self.avg_pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * weights


def double_conv3d(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two ``Conv3d(3x3x3) -> BatchNorm3d -> ReLU`` layers."""
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm3d(out_channels),
        nn.ReLU(inplace=True),
    )


class EncoderBlock3D(nn.Module):
    """Double convolution, then channel attention, then 2x max-pooling.

    Returns the down-sampled features and the full-resolution skip features.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = double_conv3d(in_channels, out_channels)
        self.att = ChannelAttention3D(out_channels)
        self.down = nn.MaxPool3d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = self.att(self.conv(x))
        return self.down(skip), skip


class DecoderBlock3D(nn.Module):
    """2x transposed-convolution upsampling, skip concatenation, double convolution."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = double_conv3d(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([self.up(x), skip], dim=1))
