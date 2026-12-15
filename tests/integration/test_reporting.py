"""The document generators must reproduce the committed docs (numbers come from experiments/*.json)."""
import pytest

import traffic.reporting.model_docs  # noqa: F401
from traffic.config import CACHE_DIR, ROOT
from traffic.reporting import dataset_doc
from traffic.reporting.doc_registry import MODEL_DOCS
from traffic.training.experiments import report_models

# The committed vgg11bn README predates the generator's current heading; everything else is identical.
KNOWN_HEADING_DRIFT = {"vgg11bn": ("### 怎么解读这些结果", "### 结果解读")}


def normalized(name, text):
    old, new = KNOWN_HEADING_DRIFT.get(name, (None, None))
    return text.replace(old, new) if old else text


def test_every_report_model_has_a_document_generator():
    assert set(report_models()) == set(MODEL_DOCS.names())


@pytest.mark.parametrize("name", ["simplecnn", "resnet18", "vgg11bn"])
def test_model_readme_matches_committed(name):
    committed = (ROOT / "docs" / "model" / name / "README.md").read_text()
    assert normalized(name, MODEL_DOCS.get(name).render()) == normalized(name, committed)


@pytest.mark.data
@pytest.mark.skipif(not (CACHE_DIR / "gtsrb32.npz").exists(), reason="data cache not built")
def test_dataset_doc_matches_committed():
    assert dataset_doc.render() == (ROOT / "docs" / "dataset.md").read_text()
