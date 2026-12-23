"""Activation registry. Add an activation by registering a zero-argument factory."""
import paddle.nn as nn

from traffic.registry import Registry

ACTIVATIONS = Registry("activation")
ACTIVATIONS.register("relu")(lambda: nn.ReLU())
ACTIVATIONS.register("leakyrelu")(lambda: nn.LeakyReLU(0.01))
ACTIVATIONS.register("gelu")(lambda: nn.GELU())
