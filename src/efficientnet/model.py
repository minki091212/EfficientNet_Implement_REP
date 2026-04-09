# model.py
import math
import torch.nn as nn
from torch import Tensor
from .blocks import MBConvBlock
from .config import EfficientNetConfig
 
 
def _scale_channels(channels: int, width: float, divisor: int = 8) -> int:
    new_ch = channels * width
    rounded = max(divisor, int(new_ch + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * new_ch:
        rounded += divisor
    return rounded
 
 
def _scale_layers(layers: int, depth: float) -> int:
    return int(math.ceil(layers * depth))
 
 
class EfficientNet(nn.Module):
    def __init__(self, config: EfficientNetConfig, num_classes: int = 1000):
        super().__init__()
        w = config.width_coefficient
        d = config.depth_coefficient
 
        # Stage 1: Stem
        stem_out = _scale_channels(32, w)
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_out),
            nn.SiLU(),
        )
 
        # Stage 2~8: MBConv blocks
        self.blocks = nn.Sequential()
        in_ch = stem_out
        for i, stage in enumerate(config.stages):
            out_ch = _scale_channels(stage.out_channels, w)
            num_layers = _scale_layers(stage.num_layers, d)
 
            for j in range(num_layers):
                stride = stage.stride if j == 0 else 1
                self.blocks.add_module(
                    f"stage{i+2}_layer{j+1}",
                    MBConvBlock(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=stage.kernel_size,
                        stride=stride,
                        expand_ratio=stage.expand_ratio,
                    )
                )
                in_ch = out_ch
 
        # Stage 9: Head
        head_out = _scale_channels(1280, w)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, head_out, 1, bias=False),
            nn.BatchNorm2d(head_out),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(head_out, num_classes),
        )
 
    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x