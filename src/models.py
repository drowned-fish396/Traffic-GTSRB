"""Model zoo. build_model(name, **cfg) is the single entry point used by train/evaluate."""
import torch.nn as nn
import torchvision

ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leakyrelu": lambda: nn.LeakyReLU(0.01, inplace=True),
    "gelu": lambda: nn.GELU(),
}
BASE_CHANNELS = [32, 64, 128, 256]


class SimpleCNN(nn.Module):
    """blocks x [Conv3x3 -> BN -> act -> MaxPool2] -> flatten -> FC(256) -> act -> Dropout -> FC(43)."""

    def __init__(self, width_mult=1.0, blocks=3, activation="relu", num_classes=43, hidden=256, in_size=32):
        super().__init__()
        assert 1 <= blocks <= len(BASE_CHANNELS) and activation in ACTIVATIONS
        channels = [max(1, int(round(c * width_mult))) for c in BASE_CHANNELS[:blocks]]
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), ACTIVATIONS[activation](), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        side = in_size // 2 ** blocks
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in * side * side, hidden),
            ACTIVATIONS[activation](),
            nn.Dropout(0.5),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def resnet18(stem="cifar", num_classes=43):
    """ResNet18 trained from scratch. stem='cifar': 3x3 stride-1 first conv, no max pool; 'orig': the standard 7x7 stem."""
    assert stem in ("cifar", "orig"), stem
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    if stem == "cifar":
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    return m


def vgg11bn(num_classes=43):
    """VGG11-BN convolutional part (8 conv3x3 + BN + ReLU, 5 max pools) with a small head, trained from scratch.

    The 32x32 input is reduced to 512x1x1, so the adaptive pooling and the 25088-4096-4096-1000 head
    of the original are dropped: head = flatten(512) -> FC 256 -> ReLU -> Dropout 0.5 -> FC num_classes.
    """
    features = torchvision.models.vgg11_bn(weights=None).features
    return nn.Sequential(features, nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True),
                         nn.Dropout(0.5), nn.Linear(256, num_classes))


MODELS = {"simplecnn": SimpleCNN, "resnet18": resnet18, "vgg11bn": vgg11bn}


def build_model(name, **cfg):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, available: {sorted(MODELS)}")
    return MODELS[name](**cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
