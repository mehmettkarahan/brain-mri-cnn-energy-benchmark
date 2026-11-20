"""The DenseNet121 architecture used in the study."""

from torchvision.models import densenet121


def build_model(num_classes):
    return densenet121(weights=None, num_classes=num_classes)
