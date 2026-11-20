"""The MobileNetV2 architecture used in the study."""

from torchvision.models import mobilenet_v2


def build_model(num_classes):
    return mobilenet_v2(weights=None, num_classes=num_classes)
