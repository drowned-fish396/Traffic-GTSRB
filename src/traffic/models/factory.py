"""Model registry: every network declares its name, display name and hyperparameters next to its code.

    @register_model("mynet", display_name="MyNet", params=[Param("width", float, 1.0)])
    def mynet(width=1.0, num_classes=43): ...

Adding a network is one new file in traffic/models/; nothing else needs to change.
"""
from dataclasses import dataclass, field
from math import prod

from traffic.registry import Registry

MODELS = Registry("model")


@dataclass(frozen=True)
class Param:
    """A hyperparameter of a network (not of training). `required` means the caller must always pass it."""
    name: str
    type: type
    default: object = None
    choices: tuple = ()
    required: bool = False
    help: str = ""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    factory: object
    params: tuple = field(default_factory=tuple)

    def check(self, cfg):
        known = {p.name: p for p in self.params}
        unknown = sorted(set(cfg) - set(known))
        if unknown:
            raise ValueError(f"{self.name}: unknown hyperparameters {unknown}, declared: {sorted(known)}")
        for key, value in cfg.items():
            expected = known[key].type
            if type(value) is not expected and not (expected is float and type(value) is int):
                raise ValueError(f"{self.name}: {key} must be {expected.__name__}")
            choices = known[key].choices
            if choices and value not in choices:
                raise ValueError(f"{self.name}: {key}={value!r} not in {list(choices)}")


def register_model(name, display_name, params=()):
    def decorator(factory):
        MODELS.register(name)(ModelSpec(name, display_name, factory, tuple(params)))
        return factory
    return decorator


def get_spec(name):
    return MODELS.get(name)


def model_names():
    return MODELS.names()


def build_model(name, **cfg):
    spec = get_spec(name)
    spec.check(cfg)
    return spec.factory(**cfg)


def count_params(model):
    return sum(prod(p.shape) for p in model.parameters() if not p.stop_gradient)
