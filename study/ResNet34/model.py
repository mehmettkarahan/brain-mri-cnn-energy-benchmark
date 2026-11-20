"""The ResNet34 architecture used in the study."""

from torchvision.models import resnet34


def build_model(num_classes):
    return resnet34(weights=None, num_classes=num_classes)
