"""Classical 3D building blocks of the QA-CNN encoder and decoder."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_GROUPS = 8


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


class EncoderBlock3D(nn.Module):
    """Residual double convolution, channel attention, then 2x max-pooling."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(NUM_GROUPS, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(NUM_GROUPS, out_channels),
        )
        self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.att = ChannelAttention3D(out_channels)
        self.down = nn.MaxPool3d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv(x) + self.shortcut(x))
        return self.down(self.att(x))


class DecoderBlock3D(nn.Module):
    """2x transposed-convolution upsampling, optional skip concatenation, convolution."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(NUM_GROUPS, out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv = nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)
