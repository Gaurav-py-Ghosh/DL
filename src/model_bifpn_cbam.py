from __future__ import annotations

import torch
import torch.nn as nn
from ultralytics.nn.modules import C2f


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.act(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        fused = torch.cat([avg_out, max_out], dim=1)
        return self.act(self.conv(fused))


class CBAM(nn.Module):
    """Lightweight CBAM block used inside the custom YOLO neck."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction=reduction)
        self.spatial = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual attention avoids over-suppressing pretrained features early in finetuning.
        attn = self.channel(x) * self.spatial(x)
        return x + x * attn


class C2fCBAM(C2f):
    """C2f followed by residual CBAM, keeping C2f weights compatible with baseline checkpoints."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5) -> None:
        super().__init__(c1, c2, n=n, shortcut=shortcut, g=g, e=e)
        self.cbam = CBAM(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        return self.cbam(y)


def register_custom_modules() -> None:
    """Register custom modules so Ultralytics YAML parser can resolve custom blocks."""

    import ultralytics.nn.modules as ul_modules
    import ultralytics.nn.tasks as ul_tasks

    ul_modules.CBAM = CBAM
    ul_modules.C2fCBAM = C2fCBAM
    ul_tasks.CBAM = CBAM
    ul_tasks.C2fCBAM = C2fCBAM
