"""The AlexNet architecture used in the study."""

from torchvision.models import alexnet


def build_model(num_classes):
    return alexnet(weights=None, num_classes=num_classes)
