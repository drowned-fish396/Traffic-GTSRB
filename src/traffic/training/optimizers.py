"""Optimizer registry. Add an optimizer by registering `fn(params, lr, protocol) -> (optimizer, weight_decay)`.

Weight decay (and SGD momentum) come from the frozen protocol, keyed by optimizer name.
"""
import paddle

from traffic.registry import Registry

OPTIMIZERS = Registry("optimizer")


@OPTIMIZERS.register("adam")
def adam(params, lr, proto):
    wd = proto["weight_decay"]["adam"]
    return paddle.optimizer.Adam(parameters=params, learning_rate=lr, weight_decay=wd), wd


@OPTIMIZERS.register("adamw")
def adamw(params, lr, proto):
    wd = proto["weight_decay"]["adamw"]
    return paddle.optimizer.AdamW(parameters=params, learning_rate=lr, weight_decay=wd), wd


@OPTIMIZERS.register("sgd")
def sgd(params, lr, proto):
    wd = proto["weight_decay"]
    return paddle.optimizer.Momentum(
        parameters=params, learning_rate=lr, momentum=wd["sgd_momentum"], weight_decay=wd["sgd"]
    ), wd["sgd"]


def make_optimizer(name, params, lr, proto):
    return OPTIMIZERS.get(name)(params, lr, proto)
