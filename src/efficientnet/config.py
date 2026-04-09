# config.py
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class MBConvConfig:
    expand_ratio: int       # expansion factor (1 or 6)
    kernel_size: int        # 3 or 5
    stride: int             # 1 or 2
    in_channels: int
    out_channels: int
    num_layers: int         # 해당 스테이지의 레이어 수

# B0 기준 스테이지 설정 (Table 1 기반)
B0_STAGES: List[MBConvConfig] = [
    MBConvConfig(1, 3, 1, 32,  16,  1),  # Stage 2
    MBConvConfig(6, 3, 2, 16,  24,  2),  # Stage 3
    MBConvConfig(6, 5, 2, 24,  40,  2),  # Stage 4
    MBConvConfig(6, 3, 2, 40,  80,  3),  # Stage 5
    MBConvConfig(6, 5, 1, 80,  112, 3),  # Stage 6
    MBConvConfig(6, 5, 2, 112, 192, 4),  # Stage 7
    MBConvConfig(6, 3, 1, 192, 320, 1),  # Stage 8
]

@dataclass
class EfficientNetConfig:
    width_coefficient: float    # 채널 수 스케일
    depth_coefficient: float    # 레이어 수 스케일
    resolution: int             # 입력 해상도
    dropout_rate: float
    stages: List[MBConvConfig]

EFFICIENTNET_CONFIGS = {
    "b0": EfficientNetConfig(1.0, 1.0, 224, 0.2, B0_STAGES),
    "b1": EfficientNetConfig(1.0, 1.1, 240, 0.2, B0_STAGES),  # 나중에 추가
}