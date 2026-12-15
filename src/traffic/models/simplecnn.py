import torch.nn as nn

from traffic.gtsrb import IMAGE_CHANNELS, IMAGE_SIZE, NUM_CLASSES
from traffic.models.activations import ACTIVATIONS
from traffic.models.factory import Param, register_model

BASE_CHANNELS = [32, 64, 128, 256]


class SimpleCNN(nn.Module):
    """blocks x [Conv3x3 -> BN -> act -> MaxPool2] -> flatten -> FC(256) -> act -> Dropout -> FC(43)."""

    def __init__(self, width_mult=1.0, blocks=3, activation="relu", num_classes=NUM_CLASSES, hidden=256, in_size=IMAGE_SIZE):
        super().__init__()
        assert 1 <= blocks <= len(BASE_CHANNELS) and activation in ACTIVATIONS
        make_act = ACTIVATIONS.get(activation)
        channels = [max(1, int(round(c * width_mult))) for c in BASE_CHANNELS[:blocks]]
        layers, c_in = [], IMAGE_CHANNELS
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), make_act(), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        side = in_size // 2 ** blocks
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * side * side, hidden),
            make_act(),
            nn.Dropout(0.5),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


register_model("simplecnn", "SimpleCNN", params=[
    Param("width_mult", float, 1.0, help="channel multiplier applied to [32, 64, 128, 256]"),
    Param("blocks", int, 3, choices=(1, 2, 3, 4), help="number of conv blocks"),
    Param("activation", str, "relu", choices=tuple(ACTIVATIONS.names()), help="activation function"),
])(SimpleCNN)
