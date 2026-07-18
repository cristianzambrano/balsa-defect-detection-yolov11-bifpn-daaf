from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class BiFPNFusion(nn.Module):
    """
    Shape-preserving adaptive fusion applied AFTER Ultralytics Concat.

    Unlike the previous implementation, this module does not assume fixed
    source splits such as (1024, 512). It receives the already-concatenated
    tensor and learns channel-wise and spatial fusion weights while preserving
    BCHW dimensions. Therefore, it is compatible with YOLO11 width scaling.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        channels = int(channels)
        hidden = max(channels // int(reduction), 8)

        self.channels = channels
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"BiFPNFusion expects BCHW input, received {tuple(x.shape)}")
        if x.shape[1] != self.channels:
            raise ValueError(
                f"BiFPNFusion configured for {self.channels} channels, "
                f"received {x.shape[1]}. Check the YAML channel argument."
            )

        weighted = x * self.channel_gate(x) * self.spatial_gate(x)
        return x + self.residual_scale * self.refine(weighted)


class SEAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(int(channels) // int(reduction), 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gate(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        avg = self.shared(F.adaptive_avg_pool2d(x, 1))
        maximum = self.shared(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + maximum)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        avg = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat((avg, maximum), dim=1)))


class CBAMAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: Tensor) -> Tensor:
        y = x * self.channel(x)
        return y * self.spatial(y)


class CoordinateAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(hidden, channels, 1)
        self.conv_w = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        y = torch.cat((x_h, x_w), dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.transpose(2, 3)
        return x * torch.sigmoid(self.conv_h(y_h)) * torch.sigmoid(self.conv_w(y_w))


class EMAAttention(nn.Module):
    def __init__(self, channels: int, factor: int = 8) -> None:
        super().__init__()
        groups = min(int(factor), int(channels))
        while channels % groups and groups > 1:
            groups -= 1
        self.groups = groups
        gc = channels // groups
        self.local = nn.Conv2d(gc, gc, 3, padding=1, groups=gc, bias=False)
        self.global_proj = nn.Conv2d(gc, gc, 1)
        self.norm = nn.GroupNorm(1, gc)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        y = x.reshape(b * self.groups, c // self.groups, h, w)
        local = self.norm(self.local(y))
        global_context = self.global_proj(F.adaptive_avg_pool2d(y, 1))
        y = y * torch.sigmoid(local + global_context)
        return y.reshape(b, c, h, w)


class DAAFAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)
        hidden = max(channels // reduction, 8)
        self.branch_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, 2, 1),
            nn.Softmax(dim=1),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        channel_branch = x * self.channel(x)
        spatial_branch = x * self.spatial(x)
        weights = self.branch_gate(x)
        fused = channel_branch * weights[:, :1] + spatial_branch * weights[:, 1:2]
        return x + self.residual_scale * self.refine(fused)


SE = SEAttention
CBAM = CBAMAttention
CoordAtt = CoordinateAttention
EMA = EMAAttention
DAAF = DAAFAttention
