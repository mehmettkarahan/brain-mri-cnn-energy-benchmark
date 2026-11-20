"""The ResNet18 architecture used in the study."""

from torchvision.models import resnet18


def build_model(num_classes):
    return resnet18(weights=None, num_classes=num_classes)
