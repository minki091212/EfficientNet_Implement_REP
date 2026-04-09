# blocks.py
import torch.nn as nn
from torch import Tensor
 
 
class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""
    def __init__(self, in_channels: int, squeeze_channels: int):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, squeeze_channels, 1),
            nn.SiLU(),
            nn.Conv2d(squeeze_channels, in_channels, 1),
            nn.Sigmoid(),
        )
 
    def forward(self, x: Tensor) -> Tensor:
        return x * self.se(x)
 
 
class MBConvBlock(nn.Module):
    """Mobile Inverted Bottleneck Conv Block with SE"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        mid_channels = in_channels * expand_ratio
        self.use_residual = (stride == 1 and in_channels == out_channels)
        padding = (kernel_size - 1) // 2
 
        layers = []
 
        # 1. Expansion phase
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.SiLU(),
            ]
 
        # 2. Depthwise Conv
        layers += [
            nn.Conv2d(mid_channels, mid_channels, kernel_size,
                      stride=stride, padding=padding,
                      groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(),
        ]
 
        # 3. SE Block
        squeeze_channels = max(1, int(in_channels * se_ratio))
        layers.append(SEBlock(mid_channels, squeeze_channels))
 
        # 4. Pointwise projection
        layers += [
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
 
        self.block = nn.Sequential(*layers)
 
    def forward(self, x: Tensor) -> Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out