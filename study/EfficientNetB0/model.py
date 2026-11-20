"""The EfficientNetB0 architecture used in the study."""

from torchvision.models import efficientnet_b0


def build_model(num_classes):
    return efficientnet_b0(weights=None, num_classes=num_classes)
