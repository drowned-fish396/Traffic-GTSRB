"""Optimizer registry. Add an optimizer by registering `fn(params, lr, protocol) -> (optimizer, weight_decay)`.

Weight decay (and SGD momentum) come from the frozen protocol, keyed by optimizer name.
"""
import torch

from traffic.registry import Registry

OPTIMIZERS = Registry("optimizer")


@OPTIMIZERS.register("adam")
def adam(params, lr, proto):
    wd = proto["weight_decay"]["adam"]
    return torch.optim.Adam(params, lr=lr, weight_decay=wd), wd


@OPTIMIZERS.register("adamw")
def adamw(params, lr, proto):
    wd = proto["weight_decay"]["adamw"]
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd), wd


@OPTIMIZERS.register("sgd")
def sgd(params, lr, proto):
    wd = proto["weight_decay"]
    return torch.optim.SGD(params, lr=lr, momentum=wd["sgd_momentum"], weight_decay=wd["sgd"]), wd["sgd"]


def make_optimizer(name, params, lr, proto):
    return OPTIMIZERS.get(name)(params, lr, proto)
