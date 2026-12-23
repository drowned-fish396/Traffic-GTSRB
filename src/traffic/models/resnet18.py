import paddle.nn as nn
from paddle.vision import models

from traffic.gtsrb import IMAGE_CHANNELS, NUM_CLASSES
from traffic.models.factory import Param, register_model


def resnet18(stem="cifar", num_classes=NUM_CLASSES):
    """ResNet18 trained from scratch. stem='cifar': 3x3 stride-1 first conv, no max pool; 'orig': the standard 7x7 stem."""
    assert stem in ("cifar", "orig"), stem
    m = models.resnet18(pretrained=False, num_classes=num_classes)
    if stem == "cifar":
        m.conv1 = nn.Conv2D(IMAGE_CHANNELS, 64, 3, 1, 1, bias_attr=False)
        m.maxpool = nn.Identity()
    return m


register_model("resnet18", "ResNet18", params=[
    Param("stem", str, choices=("cifar", "orig"), required=True, help="first-layer variant"),
])(resnet18)
