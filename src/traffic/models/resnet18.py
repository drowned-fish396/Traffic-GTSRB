from traffic.gtsrb import NUM_CLASSES, IMAGE_SIZE, IMAGE_CHANNELS
import torch.nn as nn
import torchvision

from traffic.models.factory import Param, register_model


def resnet18(stem="cifar", num_classes=NUM_CLASSES):
    """ResNet18 trained from scratch. stem='cifar': 3x3 stride-1 first conv, no max pool; 'orig': the standard 7x7 stem."""
    assert stem in ("cifar", "orig"), stem
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    if stem == "cifar":
        m.conv1 = nn.Conv2d(IMAGE_CHANNELS, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    return m


register_model("resnet18", "ResNet18", params=[
    Param("stem", str, choices=("cifar", "orig"), required=True, help="first-layer variant"),
])(resnet18)
