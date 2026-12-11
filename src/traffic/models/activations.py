"""Activation registry. Add an activation by registering a zero-argument factory."""
import torch.nn as nn

from traffic.registry import Registry

ACTIVATIONS = Registry("activation")
ACTIVATIONS.register("relu")(lambda: nn.ReLU(inplace=True))
ACTIVATIONS.register("leakyrelu")(lambda: nn.LeakyReLU(0.01, inplace=True))
ACTIVATIONS.register("gelu")(lambda: nn.GELU())
