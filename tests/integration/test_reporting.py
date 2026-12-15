import pytest

from traffic.config import CACHE_DIR, ROOT
from traffic.reporting import dataset_doc
from traffic.reporting.results import collect, rows, table


@pytest.mark.parametrize(
    "model,configs,runs,tests", [("simplecnn", 12, 14, 3), ("resnet18", 7, 21, 21), ("vgg11bn", 6, 18, 18)]
)
def test_historical_coverage(model, configs, runs, tests):
    summary, details = rows(model, collect(model))
    assert (len(summary), len(details)) == (configs, runs)
    assert sum(r["test_count"] for r in summary) == tests
    assert "Precision" in table(summary, "val")
    assert all(t is None for group in collect(model, True).values() for _, t in group)


@pytest.mark.data
@pytest.mark.skipif(not (CACHE_DIR / "gtsrb32.npz").exists(), reason="data cache not built")
def test_dataset_doc_matches_committed():
    assert dataset_doc.render() == (ROOT / "docs" / "dataset.md").read_text()
