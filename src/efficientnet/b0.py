#b0.py
from .model import EfficientNet
from .config import EFFICIENTNET_CONFIGS


def efficientnet_b0(num_classes: int = 1000) -> EfficientNet:
    return EfficientNet(EFFICIENTNET_CONFIGS["b0"], num_classes)

