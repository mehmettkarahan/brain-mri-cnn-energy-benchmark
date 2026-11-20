"""The VGG16 architecture used in the study."""

from torchvision.models import vgg16


def build_model(num_classes):
    return vgg16(weights=None, num_classes=num_classes)
