
import paddle
import pytest
from paddle import nn

from traffic.models import build_model, get_spec, model_names, register_model
from traffic.models.factory import MODELS, Param

DELIVERED = ("simplecnn", "resnet18", "vgg11bn")


def test_delivered_models_are_registered():
    assert set(DELIVERED) <= set(model_names())


def test_forward_shape():
    out = build_model("simplecnn")(paddle.zeros([2, 3, 32, 32]))
    assert tuple(out.shape) == (2, 43)


def test_unknown_model_lists_available():
    with pytest.raises(ValueError, match="simplecnn"):
        build_model("nope")


def test_unknown_or_invalid_hyperparameter_rejected():
    with pytest.raises(ValueError, match="unknown hyperparameters"):
        build_model("simplecnn", depth=3)
    with pytest.raises(ValueError, match="not in"):
        build_model("resnet18", stem="huge")


def test_new_network_needs_only_a_registration():
    @register_model("tiny", "Tiny", params=[Param("width", int, 4)])
    def tiny(width=4, num_classes=43):
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, width), nn.Linear(width, num_classes))

    try:
        assert get_spec("tiny").params[0].name == "width"
        assert tuple(build_model("tiny", width=8)(paddle.zeros([1, 3, 32, 32])).shape) == (1, 43)
    finally:
        MODELS.unregister("tiny")


def test_duplicate_registration_rejected():
    with pytest.raises(ValueError, match="already registered"):
        register_model("simplecnn", "Again")(lambda: None)
