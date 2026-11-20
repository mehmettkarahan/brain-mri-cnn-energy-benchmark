"""The ResNet50 architecture used in the study."""

from torchvision.models import resnet50


def build_model(num_classes):
    return resnet50(weights=None, num_classes=num_classes)
