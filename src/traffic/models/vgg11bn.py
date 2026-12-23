import paddle.nn as nn
from paddle.vision import models

from traffic.gtsrb import NUM_CLASSES
from traffic.models.factory import register_model


def vgg11bn(num_classes=NUM_CLASSES):
    """VGG11-BN convolutional part (8 conv3x3 + BN + ReLU, 5 max pools) with a small head, trained from scratch.

    The 32x32 input is reduced to 512x1x1, so the adaptive pooling and the 25088-4096-4096-1000 head
    of the original are dropped: head = flatten(512) -> FC 256 -> ReLU -> Dropout 0.5 -> FC num_classes.
    """
    features = models.vgg11(pretrained=False, batch_norm=True, num_classes=0).features
    return nn.Sequential(features, nn.Flatten(), nn.Linear(512, 256), nn.ReLU(),
                         nn.Dropout(0.5), nn.Linear(256, num_classes))


register_model("vgg11bn", "VGG11-BN")(vgg11bn)
