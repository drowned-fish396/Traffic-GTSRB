import paddle
import pytest

from traffic.config import CACHE_DIR
from traffic.data.dataset import load_split, load_test_unguarded

pytestmark = [pytest.mark.data, pytest.mark.skipif(not (CACHE_DIR / "gtsrb32.npz").exists(), reason="data cache not built")]


def test_split_sizes():
    sizes = {s: len(load_split(s, "cpu")[1]) for s in ("train", "val")}
    assert sizes == {"train": 31380, "val": 7829}
    assert len(load_test_unguarded("cpu")[1]) == 12630


def test_tensor_layout():
    x, y = load_split("val", "cpu")
    assert x.dtype == paddle.uint8 and tuple(x.shape[1:]) == (3, 32, 32)
    assert len(x) == len(y)


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        load_split("dev", "cpu")
