import json

import paddle
import pytest

from traffic import ROOT
from traffic.models import build_model, count_params

DELIVERED = tuple(json.loads((ROOT / "models/manifest.json").read_text())["models"])


@pytest.mark.parametrize("name", DELIVERED)
def test_param_count_matches_delivered_metadata(name):
    meta = json.loads((ROOT / "models" / f"{name}.json").read_text())
    assert count_params(build_model(name, **meta["constructor_args"])) == meta["params"]


@pytest.mark.parametrize("name", DELIVERED)
def test_state_dict_keys_match_delivered_weights(name):
    meta = json.loads((ROOT / "models" / f"{name}.json").read_text())
    path = ROOT / "models" / f"{name}.pdparams"
    if not path.exists():
        pytest.skip("PaddlePaddle checkpoint has not been published")
    model = build_model(name, **meta["constructor_args"])
    state = paddle.load(str(path))
    assert state.keys() == model.state_dict().keys()
    model.set_state_dict(state)
