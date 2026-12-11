"""Registry of per-model README generators (docs/model/<name>/README.md).

A generator is registered with the model's name and the files that must exist before it can run
(for example experiments/<model>/selection.json for models trained with several seeds).
"""
from dataclasses import dataclass

from traffic.registry import Registry

MODEL_DOCS = Registry("model document")


@dataclass(frozen=True)
class ModelDoc:
    render: object
    requires: tuple = ()


def model_doc(name, requires=()):
    def decorator(fn):
        MODEL_DOCS.register(name)(ModelDoc(fn, tuple(requires)))
        return fn
    return decorator
